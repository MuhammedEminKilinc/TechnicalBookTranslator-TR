"""Taranmış PDF desteği: bölge tespiti (DocLayout-YOLO) + OCR (RapidOCR) → DocumentIR.

Akış (sayfa başına):
  1. PyMuPDFBackend sayfayı analiz eder; `SCANNED` (ya da metin katmanı görünmez `MIXED`)
     sayfa OCR hattına yönlendirilir (`--ocr auto|always|off`).
  2. Bölge tespiti: `figure`, `table`, `isolate_formula` bölgeleri `figure_regions`'a girer ve
     pikselleri korunur. Metin bölgeleri (`title`, `plain text`, `*_caption`, `abandon` …)
     OCR'a gider.
  3. OCR satırları → TextLine/TextSpan; font boyutu satır kutusundan, mürekkep rengi koyu
     piksellerden tahmin edilir; düşük güvenli / sembol ağırlıklı satırlar (satır içi formül)
     ayrı FORMULA bloğu olur ve korunur.
  4. Okuma sırası XY-cut, sütun numarası XY-cut yapraklarından.

GPU: bölge dedektörü varsayılan olarak ayrı süreçte çalışır (`IsolatedDetector`); tüm sayfalar
bitince süreç kapanır ve VRAM'in tamamı LLM'e kalır. OCR (ONNX) varsayılan olarak CPU'dadır.
"""

from __future__ import annotations

import importlib.util
import itertools
import logging
import multiprocessing
import re
import statistics
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
import pymupdf

from techbook_tr.config import OcrSettings
from techbook_tr.languages import is_cjk_char, is_cjk_lang, join_sep, join_texts
from techbook_tr.progress import EventKind, Stage, activity, emit
from techbook_tr.schemas import BBox, DocumentIR, PageLayout
from techbook_tr.schemas.translation import text_word_count
from techbook_tr.schemas.document import (
    NON_TRANSLATABLE_KINDS,
    BlockKind,
    FontInfo,
    LayoutBlock,
    PageKind,
    RegionTag,
    SkipReason,
    TextLine,
    TextSpan,
)

from .base import DetectedRegion, LayoutBackend, RegionDetector
from .pymupdf_backend import PyMuPDFBackend
from .xycut import xy_cut

log = logging.getLogger(__name__)

DETECTOR_NAME = "ocr"

#: Pikselleri korunan (çevrilmeyen) bölge etiketleri
PROTECTED_LABELS = frozenset({"figure", "table", "isolate_formula", "formula", "equation",
                              "picture", "image", "chart"})
#: Metin bölgesi etiketi → blok türü (DocStructBench + yaygın eş adlar)
TEXT_LABELS: dict[str, BlockKind] = {
    "title": BlockKind.HEADING,
    "section_header": BlockKind.HEADING,
    "plain_text": BlockKind.PARAGRAPH,
    "text": BlockKind.PARAGRAPH,
    "list": BlockKind.PARAGRAPH,
    "figure_caption": BlockKind.CAPTION,
    "table_caption": BlockKind.CAPTION,
    "formula_caption": BlockKind.CAPTION,
    "caption": BlockKind.CAPTION,
    "table_footnote": BlockKind.FOOTNOTE,
    "footnote": BlockKind.FOOTNOTE,
    "abandon": BlockKind.RUNNING_HEADER,
    "page_header": BlockKind.RUNNING_HEADER,
    "page_footer": BlockKind.RUNNING_HEADER,
}

#: Dedektör etiketi → `RegionTag.label` (medya çevirisi şekil/tablo/formülü ayırt eder)
FIGURE_LABELS = frozenset({"figure", "picture", "image", "chart"})
FORMULA_LABELS = frozenset({"isolate_formula", "formula", "equation"})


def region_tag(r: DetectedRegion) -> RegionTag | None:
    if r.label in FIGURE_LABELS:
        return RegionTag(bbox=r.bbox, label="figure")
    if r.label == "table":
        return RegionTag(bbox=r.bbox, label="table")
    if r.label in FORMULA_LABELS:
        return RegionTag(bbox=r.bbox, label="formula")
    return None


_LETTER = re.compile(r"[^\W\d_]")
#: Taban çizgisi ↔ en üst mürekkep (büyük/uzun harf) yüksekliği, em cinsinden (serif ≈ 0,68-0,72)
ASCENDER_EM = 0.70
#: CJK kare karakterlerde ascender ≈ tam em: Latin değeri puntoyu %30 şişirirdi
CJK_ASCENDER_EM = 0.90
#: Çok satırlı gövdede puntonun satır aralığına oranı üst sınırı: kitap gövdesi ≥ 1,2 aralıklıdır.
#: Basımda kullanılan Noto Serif, Times'a göre ~%9 daha geniş durur; mürekkepten ölçülen punto
#: (ör. ölçüm 10,9 pt, gerçek 10 pt / aralık 12 pt) bu sınırla şişmeden aralıktan çıkarılır.
BODY_PITCH_MAX_RATIO = 1.2
#: CJK satır aralığı ≈ 1,5 em (Latin ≈ 1,2 em): punto en çok aralık/1,1, çökme eşiği aralık/2,2
CJK_PITCH_MAX_RATIO = 1.1
CJK_PITCH_MIN_RATIO = 2.2
CJK_LEADING = 1.5
#: Kaynak dil Latin alfabeli: çok dilli OCR modelinin gürültüden ürettiği CJK karakterleri atılır
_CJK = re.compile(r"[\u2e80-\u9fff\uac00-\ud7af\uf900-\ufaff\uff00-\uffef]")
_MATH_SIGN = re.compile(r"[=+×÷∫∑√±<>≤≥/−]")
_WORD = re.compile(r"[^\W\d_]{3,}|[\u4e00-\u9fff\u3040-\u30ff]{2,}")
#: CJK'da iki karakter bir kelimedir ("前言", "焼鈍", "潤滑")
_CJK_WORD = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff]{2,}")
#: Dikey (90° döndürülmüş) satır: kutu yüksekliği genişliğinin bu katından fazla
VERTICAL_ASPECT = 2.5
#: Bu uzunluğa kadar tek başına blok: şema etiketi (R, C1, Vin) → çevrilmez
SHORT_LABEL_LEN = 3


def norm_label(label: str) -> str:
    return re.sub(r"[\s\-]+", "_", label.strip().lower())


# --------------------------------------------------------------------------- OCR motoru


@dataclass(frozen=True)
class RawOcrLine:
    """OCR motorunun bir sonucu: görüntü (kırpık) pikselinde eksen hizalı kutu."""

    box: tuple[float, float, float, float]
    text: str
    score: float
    #: Birleştirilmiş satırdaki ham OCR parçalarının (x0, x1) aralıkları (çizgisiz tablo sezgiseli)
    cells: tuple[tuple[float, float], ...] = field(default=(), compare=False)


@runtime_checkable
class OcrEngine(Protocol):
    def recognize(self, image: np.ndarray, *, offset_px: tuple[int, int] = (0, 0)
                  ) -> list[RawOcrLine]:
        """`image`: RGB uint8 kırpık. `offset_px`: kırpığın sayfa görüntüsündeki sol-üst köşesi
        (gerçek motorlar yok sayar; sahte test motoru bilinen satırları eşlemek için kullanır)."""
        ...

    def release(self) -> None: ...


def _poly_to_box(poly: Any) -> tuple[float, float, float, float]:
    pts = np.asarray(poly, dtype=float).reshape(-1, 2)
    return (float(pts[:, 0].min()), float(pts[:, 1].min()),
            float(pts[:, 0].max()), float(pts[:, 1].max()))


def normalize_rapidocr(result: Any) -> list[RawOcrLine]:
    """rapidocr-onnxruntime 1.x (`(liste, süre)`) ve rapidocr 3.x (`RapidOCROutput`) sonuçları."""
    out: list[RawOcrLine] = []
    if result is None:
        return out
    if isinstance(result, tuple):  # 1.x: ([[poly, text, score], ...] | None, elapse)
        items = result[0] or []
        for poly, text, score in items:
            out.append(RawOcrLine(_poly_to_box(poly), str(text), float(score)))
        return out
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return out
    for poly, text, score in zip(boxes, result.txts or (), result.scores or (), strict=False):
        out.append(RawOcrLine(_poly_to_box(poly), str(text), float(score)))
    return out


class RapidOcrEngine:
    """RapidOCR (ONNX). Varsayılan CPU: VRAM'e dokunmaz. `pip install -e ".[ocr]"`."""

    #: Kaynak dil → PP-OCRv6 çok dilli tanıma modeli (aynı rec_small.onnx; ek indirme yok)
    LANG_REC = {"en": "EN", "zh": "CH", "ja": "JAPAN", "de": "GERMAN"}

    def __init__(self, use_gpu: bool = False, use_cls: bool = False,
                 source_lang: str = "en") -> None:
        self.use_gpu = use_gpu
        self.use_cls = use_cls
        self.source_lang = source_lang
        self._engine: Any = None

    def _load(self) -> Any:  # pragma: no cover - opsiyonel bağımlılık
        """Önce rapidocr 3.x (PP-OCRv6), yoksa rapidocr-onnxruntime 1.x.

        Karşılaştırma: 1.x modeli taranmış serif metinde "is" → "1S" okuyabilir (güven 0,6-0,8); 3.x
        aynı metni 0,96-0,99 güvenle doğru okur. `Global.use_cls=False` dik taramada birebir aynı
        satır/karakter çıktısıyla ~2,9× hız artışı sağlar.
        """
        if self._engine is None:
            try:
                from rapidocr import LangRec, RapidOCR  # type: ignore[import-not-found,unused-ignore]

                params: dict[str, Any] = {
                    "Rec.lang_type": getattr(LangRec, self.LANG_REC.get(self.source_lang, "EN"), LangRec.EN),
                    "Global.use_cls": self.use_cls,
                }
                if self.use_gpu:
                    params |= {"EngineConfig.onnxruntime.use_cuda": True}
                self._engine = RapidOCR(params=params)
            except ImportError:
                try:
                    from rapidocr_onnxruntime import (  # type: ignore[import-not-found,no-redef,unused-ignore]
                        RapidOCR,
                    )
                except ImportError as e:
                    raise RuntimeError('OCR kurulu değil: pip install -e ".[ocr]"') from e
                kw: dict[str, Any] = {"use_angle_cls": self.use_cls}
                if self.use_gpu:
                    kw |= {"det_use_cuda": True, "rec_use_cuda": True}
                self._engine = RapidOCR(**kw)  # type: ignore[arg-type,unused-ignore]
        return self._engine

    def recognize(self, image: np.ndarray, *, offset_px: tuple[int, int] = (0, 0)
                  ) -> list[RawOcrLine]:  # pragma: no cover - model gerektirir
        return normalize_rapidocr(self._load()(image))

    def release(self) -> None:
        self._engine = None


# --------------------------------------------------------------------------- GPU yalıtımı

_CHILD_DETECTOR: RegionDetector | None = None


def _child_init(detector: RegionDetector) -> None:  # pragma: no cover - alt süreçte çalışır
    global _CHILD_DETECTOR
    _CHILD_DETECTOR = detector


def _child_detect(png: bytes, size: tuple[float, float]) -> list[DetectedRegion]:  # pragma: no cover
    assert _CHILD_DETECTOR is not None
    return _CHILD_DETECTOR.detect(png, size)


class IsolatedDetector:
    """Dedektörü ayrı (spawn) süreçte çalıştırır.

    `release()` süreci kapatır: model, CUDA önbelleği ve CUDA bağlamı birlikte gider; LLM
    (qwen3:8b) ardından 8 GB'ın tamamını kullanabilir. Dedektör nesnesi pickle'lanabilir olmalı.
    """

    def __init__(self, detector: RegionDetector) -> None:
        self.detector = detector
        self._pool: ProcessPoolExecutor | None = None

    def detect(self, page_png: bytes, page_size: tuple[float, float]) -> list[DetectedRegion]:
        if self._pool is None:
            self._pool = ProcessPoolExecutor(
                max_workers=1, mp_context=multiprocessing.get_context("spawn"),
                initializer=_child_init, initargs=(self.detector,))
        return self._pool.submit(_child_detect, page_png, page_size).result()

    def release(self) -> None:
        pool = self._pool
        self._pool = None
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)

    def __del__(self) -> None:
        try:
            self.release()
        except Exception:  # noqa: BLE001
            pass


def default_detector(settings: OcrSettings, device: str = "auto") -> RegionDetector | None:
    """Kuruluysa DocLayout-YOLO (gerekirse ayrı süreçte); değilse None (tam sayfa OCR)."""
    if importlib.util.find_spec("doclayout_yolo") is None:
        log.warning('DocLayout-YOLO kurulu değil (pip install -e ".[layout]"); taranmış sayfalar '
                    "bölge tespiti olmadan, tam sayfa OCR ile işlenecek")
        return None
    from .doclayout_backend import DocLayoutYoloDetector

    det: RegionDetector = DocLayoutYoloDetector(device=device)
    return IsolatedDetector(det) if settings.isolate_gpu else det


# --------------------------------------------------------------------------- yardımcılar


def page_rgb(page: pymupdf.Page, dpi: int) -> np.ndarray:
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.stride)
    return arr[:, : pix.width * 3].reshape(pix.height, pix.width, 3)


def invisible_text_ratio(page: pymupdf.Page) -> float:
    """Metin katmanındaki görünmez (render mode 3, tipik OCR katmanı) karakter oranı."""
    total = invisible = 0
    for span in page.get_texttrace():  # type: ignore[no-untyped-call]
        n = len(span.get("chars", ()))
        total += n
        if span.get("type") == 3:
            invisible += n
    return invisible / total if total else 0.0


#: Arka plan bu parlaklığın altındaysa koyu zemin: yazı rengi en parlak piksellerden alınır
DARK_BG_LUM = 128
#: Koyu zeminde mürekkep olarak alınan en parlak piksel oranı
LIGHT_INK_FRACTION = 0.12


def _luminance(px: np.ndarray) -> np.ndarray:
    return px @ np.array([299, 587, 114]) // 1000


def background_luminance(img: np.ndarray) -> float:
    """Kutunun kenar şeridinin (zemin) medyan parlaklığı; çok küçük kutuda tüm kutunun medyanı."""
    h, w = img.shape[:2]
    t = max(1, min(h, w) // 8)
    if h > 2 * t and w > 2 * t:
        ring = np.concatenate([img[:t].reshape(-1, 3), img[-t:].reshape(-1, 3),
                               img[t:-t, :t].reshape(-1, 3), img[t:-t, -t:].reshape(-1, 3)])
    else:
        ring = img.reshape(-1, 3)
    return float(np.median(_luminance(ring.astype(np.int32))))


def ink_color(img: np.ndarray) -> int:
    """Kutudaki mürekkebin medyan rengi, sRGB int.

    Açık zeminde (kâğıt) en koyu pikseller, koyu zeminde (koyu kapak) en parlak %12 pikseller
    mürekkep sayılır: koyu zeytin yeşili kapakta krem/sarı yazı rengi korunur.
    """
    if img.size == 0:
        return 0
    px = img.reshape(-1, 3).astype(np.int32)
    lum = _luminance(px)
    if background_luminance(img) < DARK_BG_LUM:
        thr = max(float(np.percentile(lum, 100 * (1 - LIGHT_INK_FRACTION))),
                  float(np.percentile(lum, 50)) + 40)
        light = px[lum >= thr]
        if len(light) < 4:
            return 0xFFFFFF
        r, g, b = (int(v) for v in np.median(light, axis=0))
        return (r << 16) | (g << 8) | b
    thr = min(140, int(np.percentile(lum, 8)) + 25)
    dark = px[lum <= thr]
    if len(dark) < 4:
        return 0
    r, g, b = (int(v) for v in np.median(dark, axis=0))
    # siyaha yakın gri tonlar düz siyah: tarama gürültüsü metni grileştirmesin
    if max(r, g, b) - min(r, g, b) < 40 and max(r, g, b) < 110:
        return 0
    return (r << 16) | (g << 8) | b


@dataclass(frozen=True)
class InkMetrics:
    """Satır kırpığındaki mürekkep ölçüleri (kırpık pikselinde)."""

    x0: int
    top: int
    baseline: int
    bottom: int
    x1: int


def measure_ink(img: np.ndarray) -> InkMetrics | None:
    """Mürekkebin üst/alt sınırı ve taban çizgisi.

    Taban çizgisi: satır yoğunluğu en yüksek satırın %30'unu aşan en alt piksel satırı
    (alt uzantılar seyrek olduğundan altında kalır). OCR kutusunun dolgu payından bağımsızdır.
    """
    if img.size == 0:
        return None
    lum = img.reshape(-1, 3).astype(np.int32) @ np.array([299, 587, 114]) // 1000
    lum = lum.reshape(img.shape[:2])
    paper = np.percentile(lum, 90)
    ink = lum < paper - max(40.0, 0.35 * paper)
    rows = ink.sum(axis=1)
    # OCR kutusu komşu satırın uzantılarını da içerebilir: en çok mürekkepli kesintisiz satır
    # bandı ana satırdır; i noktası gibi yakın küçük bantlar ona katılır.
    runs: list[list[int]] = []
    for y in np.nonzero(rows)[0]:
        if runs and y == runs[-1][1]:
            runs[-1][1] = y + 1
        else:
            runs.append([int(y), int(y) + 1])
    if not runs:
        return None
    main = max(range(len(runs)), key=lambda i: rows[runs[i][0]:runs[i][1]].sum())
    top, bottom = runs[main]
    tol = max(1, int(0.12 * (bottom - top)))
    for r0, r1 in reversed(runs[:main]):
        if top - r1 > tol:
            break
        top = r0
    for r0, r1 in runs[main + 1:]:
        if r0 - bottom > tol:
            break
        bottom = r1
    band = ink[top:bottom]
    xs = np.nonzero(band.sum(axis=0))[0]
    if bottom - top < 2 or len(xs) < 2:
        return None
    sub = rows[top:bottom]
    dense = np.nonzero(sub >= 0.3 * sub.max())[0]
    return InkMetrics(x0=int(xs[0]), top=top, baseline=top + int(dense[-1]) + 1,
                      bottom=bottom, x1=int(xs[-1]) + 1)


def gutter_split(img: np.ndarray, w: float, h: float) -> list[BBox]:
    """Bölge dedektörü yokken sayfayı dikey beyaz oluktan (sütun aralığı) bölgelere ayırır.

    Sayfanın orta bandında (%30-%70 genişlik), gövde yüksekliğinin ≥ %60'ında mürekkepsiz ve en
    az %1,5 sayfa genişliğinde bir oluk aranır; bulunursa oluğun üstündeki tam genişlik kısım
    (bölüm başlığı) ayrı bölge, altı iki sütun olur.
    """
    page_box = BBox(x0=0, y0=0, x1=w, y1=h)
    lum = img.reshape(-1, 3).astype(np.int32) @ np.array([299, 587, 114]) // 1000
    ink = lum.reshape(img.shape[:2]) < 128
    ih, iw = ink.shape
    sx, sy = w / iw, h / ih
    rows_with_ink = np.nonzero(ink.any(axis=1))[0]
    if len(rows_with_ink) < 10:
        return [page_box]
    best: tuple[int, int, int] | None = None  # (genişlik, x0, x1)
    min_w = max(2, int(0.015 * iw))
    # oluk, aşağıdan yukarı en uzun mürekkepsiz dikey bant: her x için alttan kesintisiz boşluk
    body = ink[rows_with_ink[0]: rows_with_ink[-1] + 1]
    height = body.shape[0]
    free_from_bottom = np.zeros(iw, dtype=int)
    for x in range(int(0.3 * iw), int(0.7 * iw)):
        col = body[:, x]
        hits = np.nonzero(col)[0]
        free_from_bottom[x] = height - (hits[-1] + 1) if len(hits) else height
    ok = free_from_bottom >= 0.6 * height
    x = 0
    while x < iw:
        if ok[x]:
            x0 = x
            while x < iw and ok[x]:
                x += 1
            if x - x0 >= min_w and (best is None or x - x0 > best[0]):
                best = (x - x0, x0, x)
        x += 1
    if best is None:
        return [page_box]
    _, gx0, gx1 = best
    top_free = int(min(free_from_bottom[gx0:gx1]))
    below = body[height - top_free:]
    both = below[:, :gx0].any(axis=1) & below[:, gx1:].any(axis=1)
    if both.sum() < 0.5 * below.any(axis=1).sum():
        return [page_box]  # oluğun iki yanında birlikte metin yok: tek sütun (kısa son satır)
    split_y = (rows_with_ink[0] + height - top_free) * sy
    gx0_pt, gx1_pt = gx0 * sx, gx1 * sx
    out = []
    if split_y > 2:
        out.append(BBox(x0=0, y0=0, x1=w, y1=split_y))
    out.append(BBox(x0=0, y0=split_y, x1=gx0_pt, y1=h))
    out.append(BBox(x0=gx1_pt, y0=split_y, x1=w, y1=h))
    return out


def _join_row_texts(row: Sequence[RawOcrLine]) -> str:
    """Satır parçalarını soldan sağa birleştirir; iki yanı CJK olan yakın parçalar bitişir.

    Satır yüksekliğinden geniş boşluk (sütun/hücre ayrımı) CJK'da da boşlukla ayrılır.
    """
    parts = [r for r in row if r.text.strip()]
    if not parts:
        return ""
    height = statistics.median(r.box[3] - r.box[1] for r in parts)
    out = parts[0].text.strip()
    for prev, cur in itertools.pairwise(parts):
        t = cur.text.strip()
        wide = cur.box[0] - prev.box[2] >= height
        out += (" " if wide else join_sep(out, t)) + t
    return out


def merge_rows(lines: Sequence[RawOcrLine]) -> list[RawOcrLine]:
    """Aynı satıra düşen parçaları (dikey örtüşme ≥ %50, yatay boşluk < 2 satır yüksekliği)
    soldan sağa birleştirir; sütun oluğuyla ayrılan parçalar ayrı satır kalır."""
    rows: list[list[RawOcrLine]] = []
    for ln in sorted(lines, key=lambda r: (r.box[0], r.box[1])):
        x0, y0, x1, y1 = ln.box
        if y1 - y0 > VERTICAL_ASPECT * max(x1 - x0, 1e-6):  # dikey satır: yataylarla birleşmez
            rows.append([ln])
            continue
        for row in rows:
            if len(row) == 1 and row[0].box[3] - row[0].box[1] > VERTICAL_ASPECT * max(
                    row[0].box[2] - row[0].box[0], 1e-6):
                continue
            ry0 = statistics.median(r.box[1] for r in row)
            ry1 = statistics.median(r.box[3] for r in row)
            ov = min(y1, ry1) - max(y0, ry0)
            gap = x0 - max(r.box[2] for r in row)
            if ov >= 0.5 * min(y1 - y0, ry1 - ry0) and gap < 2.0 * (ry1 - ry0):
                row.append(ln)
                break
        else:
            rows.append([ln])
    out = []
    for row in rows:
        row.sort(key=lambda r: r.box[0])
        text = _join_row_texts(row)
        if not text:
            continue
        box = (min(r.box[0] for r in row), min(r.box[1] for r in row),
               max(r.box[2] for r in row), max(r.box[3] for r in row))
        score = min(r.score for r in row)
        cells = tuple((r.box[0], r.box[2]) for r in row if r.text.strip())
        out.append(RawOcrLine(box, text, score, cells))
    return sorted(out, key=lambda r: r.box[1])


def is_mathy(text: str, score: float, min_score: float) -> bool:
    """Satır içi formül / sembol satırı: düşük güven veya harf oranı çok düşük."""
    if score < min_score:
        return True
    chars = [c for c in text if not c.isspace()]
    if len(chars) < 3:
        return False
    letters = sum(1 for c in chars if _LETTER.match(c))
    if letters / len(chars) < 0.35:
        # "1.33." gibi harfsiz/işaretsiz parça cümle devamıdır, formül değil
        return letters > 0 or _MATH_SIGN.search(text) is not None
    # düzyazı satırında en az bir gerçek kelime (≥3 harf) olur; "dV/dt = -V/RC" olmaz
    return _MATH_SIGN.search(text) is not None and _WORD.search(text) is None


# --------------------------------------------------------------------------- sayfa analizi


@dataclass
class _Draft:
    kind: BlockKind
    bbox: BBox
    lines: list[TextLine]
    confidence: float
    region: BBox | None = None
    skip: SkipReason | None = None  # VERTICAL_TEXT vb.: çevrilmez, pikseller korunur
    toc: bool = False  # içindekiler satırı: boyutu diğer satırlarla eşitlenir
    #: Şekle sarılan (L-şekilli) paragrafın satır bantları; boşsa blok kutusu tek banttır
    line_bands: list[BBox] = field(default_factory=list)

#: Çizgisiz tablo: en az bu kadar ardışık seyrek/çok hücreli satır
TABLE_MIN_ROWS = 3
#: Ortalama karakter genişliği (em); satır kutusu tahminî metin genişliğinin bu katından
#: genişse satırda sütun boşlukları vardır
_CHAR_EM = 0.5
_CJK_CHAR_EM = 1.0
TABLE_SPARSE_RATIO = 1.6


class OcrItem(tuple):  # type: ignore[type-arg]
    """(kutu, metin, güven) üçlüsü + birleştirilmiş satırın ham parça aralıkları (pt)."""

    cells: tuple[tuple[float, float], ...] = ()


def ocr_item(box: BBox, text: str, score: float,
             cells: Sequence[tuple[float, float]] = ()) -> OcrItem:
    it = OcrItem((box, text, score))
    it.cells = tuple(cells)
    return it


def is_vertical_box(box: BBox, text: str) -> bool:
    """90° dönük metin satırı (yatay tablonun kenar dipnotu gibi): ince-uzun kutu.

    Tek karakterlik kutular ("l", "1") uzun olabilir; en az 3 karakter ya da 30 pt yükseklik.
    """
    if box.width <= 0:
        return True
    return box.height > VERTICAL_ASPECT * box.width and (len(text.strip()) >= 3 or box.height >= 30)


def _row_is_tabular(box: BBox, text: str, cells: Sequence[tuple[float, float]],
                    line_height_ratio: float = 1.25) -> bool:
    """Satır tablo satırı gibi mi: geniş sütun boşluklu (seyrek) ya da çok hücreli."""
    tokens = text.split()
    if len(tokens) < 2 and len(cells) < 2:
        return False
    size = max(1.0, box.height / line_height_ratio)
    gaps = [b[0] - a[1] for a, b in itertools.pairwise(sorted(cells))]
    if sum(1 for g in gaps if g >= 1.5 * size) >= 1 and len(cells) >= 2:
        return True
    # CJK kare karakter ≈ 1 em, Latin ≈ 0,5 em
    est = sum(_CJK_CHAR_EM if is_cjk_char(c) else _CHAR_EM for c in text) * size
    return box.width >= TABLE_SPARSE_RATIO * est


def _visual_rows(items: Sequence[tuple[BBox, str, float]]) -> list[list[tuple[BBox, str, float]]]:
    """Aynı yatay şeride düşen OCR satırlarını (sütun boşluğuyla ayrı kalmış parçalar) gruplar."""
    rows: list[list[tuple[BBox, str, float]]] = []
    for it in sorted(items, key=lambda t: (t[0].y0 + t[0].y1) / 2):
        b = it[0]
        if rows:
            u = _union([r[0] for r in rows[-1]])
            ov = min(b.y1, u.y1) - max(b.y0, u.y0)
            if ov >= 0.5 * min(b.height, u.height):
                rows[-1].append(it)
                continue
        rows.append([it])
    return [sorted(r, key=lambda t: t[0].x0) for r in rows]


def _row_parts(row: Sequence[tuple[BBox, str, float]]) -> tuple[BBox, str, list[tuple[float, float]]]:
    box = _union([r[0] for r in row])
    text = join_texts([r[1].strip() for r in row])
    cells: list[tuple[float, float]] = []
    for r in row:
        cells += list(getattr(r, "cells", ()) or ()) or [(r[0].x0, r[0].x1)]
    return box, text, cells


#: İçindekiler satırı sonundaki sayfa numarası (arap ya da roma)
_TOC_PAGE_RE = re.compile(r"^(?P<title>.*?[^\W\d_].*?)[\s.·…_-]+(?P<page>\d{1,4}|[ivxlc]{1,6})$", re.IGNORECASE)
_TOC_NUMBER_RE = re.compile(r"^(?:chapter\s+)?(?:\d+(?:\.\d+)*|[A-Z])\.?\s+", re.IGNORECASE)
#: CJK bölüm numarası: 第1章, 第一章, 第１章, 第3節
_TOC_CJK_NUMBER_RE = re.compile(r"^第\s*(?:[0-9０-９]+|[一二三四五六七八九十百]+)\s*[章节節部篇]\s*")
_TOC_LEADER_RE = re.compile(r"[.·…_]{3,}")
TOC_MIN_TITLE_WORDS = 2


def is_toc_row(text: str) -> bool:
    """İçindekiler satırı: [bölüm no?] + doğal dil başlık + sağda sayfa numarası.

    Başlık en az 2 harfli sözcük içerir ve sayı/birim belirteci taşımaz (bu yüzden
    "Copper 8.96 12" gibi veri satırları tablo kalır).
    """
    m = _TOC_PAGE_RE.match(text.strip())
    if not m:
        return False
    raw_title = m.group("title").strip()
    title = _TOC_NUMBER_RE.sub("", raw_title)
    cjk_numbered = _TOC_CJK_NUMBER_RE.match(title) is not None
    title = _TOC_CJK_NUMBER_RE.sub("", title)
    if any(ch.isdigit() for ch in title):
        return False
    cjk_letters = sum(len(r) for r in _CJK_WORD.findall(title))
    if cjk_letters:
        # CJK başlık: ≥3 harf, bölüm numarası ya da nokta dizisi; iki harfli "压力 25" veri satırıdır
        return cjk_letters >= 3 or cjk_numbered or _TOC_LEADER_RE.search(text) is not None
    words = [w for w in re.findall(r"[^\W\d_]{2,}", title)]
    return len(words) >= TOC_MIN_TITLE_WORDS


#: Satır numaralı program listesi (BASIC): "100 '******", "140 V = 12", "370 IF A THEN 410"
_CODE_LINE_RE = re.compile(r"^\d{2,5}\s+\S")
CODE_MIN_LINES = 3


def code_line_flags(texts: Sequence[str]) -> list[bool]:
    """Satır numaralı kod listesi satırları: ≥ `CODE_MIN_LINES` ardışık, numaraları artan satır."""
    flags = [False] * len(texts)
    n = len(texts)
    i = 0
    while i < n:
        if not _CODE_LINE_RE.match(texts[i].strip()):
            i += 1
            continue
        j, last = i, -1
        while j < n and _CODE_LINE_RE.match(texts[j].strip()):
            num = int(texts[j].split()[0])
            if num <= last:
                break
            last = num
            j += 1
        if j - i >= CODE_MIN_LINES:
            flags[i:j] = [True] * (j - i)
        i = max(j, i + 1)
    return flags


def tabular_runs(items: Sequence[tuple[BBox, str, float]], line_height_ratio: float = 1.25
                 ) -> list[tuple[bool, list[tuple[BBox, str, float]]]]:
    """Satırları ardışık (tablo mu, satırlar) gruplarına ayırır.

    Çizgisiz küçük tablo (ör. "Multiple Prefix Symbol / 10¹² tera T"): en az `TABLE_MIN_ROWS`
    ardışık görsel satırın her biri sütun boşluklu ya da çok hücreli ve sol kenarları hizalı.
    Düz metin satırı tahminî genişliğini doldurur, tablo satırı doldurmaz.
    """
    rows = _visual_rows(items)
    parts = [_row_parts(r) for r in rows]
    flags = [_row_is_tabular(b, t, c, line_height_ratio) and not is_toc_row(t)
             for b, t, c in parts]
    runs: list[tuple[bool, list[int]]] = []
    for n, f in enumerate(flags):
        if runs and runs[-1][0] == f:
            runs[-1][1].append(n)
        else:
            runs.append((f, [n]))
    out: list[tuple[bool, list[tuple[BBox, str, float]]]] = []
    for f, idx in runs:
        if f and len(idx) >= TABLE_MIN_ROWS:
            size = statistics.median(parts[n][0].height for n in idx)
            x0s = [parts[n][0].x0 for n in idx]
            f = max(x0s) - min(x0s) <= 2.0 * size  # sol kenarı hizalı satırlar
        else:
            f = False
        flat = [it for n in idx for it in rows[n]]
        if out and out[-1][0] == f:
            out[-1][1].extend(flat)
        else:
            out.append((f, flat))
    return out


#: Tabloya komşu blok satırı en fazla bu kadar kelime içerirse tablonun parçası sayılır
TABLE_ROW_MAX_TOKENS = 4


def absorb_table_neighbors(drafts: list[_Draft]) -> int:
    """Bölge dedektörü tabloyu parçalara böldüğünde (başlık satırı + üst satırlar TABLE, alt
    satırlar paragraf) tabloya bitişik, aynı sütun aralığında, yalnızca kısa satırlardan oluşan
    paragrafları da TABLE yapar (ör. çizgisiz "Multiple Prefix Symbol" birim öneki tablosu).

    Döndürür: tabloya katılan blok sayısı.
    """
    changed = 0
    grow = True
    while grow:
        grow = False
        tables = [d for d in drafts if d.kind is BlockKind.TABLE]
        for d in drafts:
            if d.kind not in BODY_KINDS or d.skip is not None or not d.lines:
                continue
            if any(text_word_count(ln.text) > TABLE_ROW_MAX_TOKENS for ln in d.lines):
                continue
            row_h = statistics.median(ln.bbox.height for ln in d.lines)
            for t in tables:
                x_ov = min(d.bbox.x1, t.bbox.x1) - max(d.bbox.x0, t.bbox.x0)
                gap = max(t.bbox.y0 - d.bbox.y1, d.bbox.y0 - t.bbox.y1)
                if x_ov >= 0.5 * min(d.bbox.width, t.bbox.width) and gap <= 2.0 * row_h:
                    d.kind = BlockKind.TABLE
                    changed += 1
                    grow = True
                    break
    return changed


#: Üst paragraf bitmeden devam eden alt paragraf: dikey boşluk en fazla satır yüksekliğinin bu katı
WRAP_MAX_GAP = 0.8
_WRAP_SENTENCE_END = "。！？．.!?）』】」”:：;；"


def merge_wrapped_paragraphs(drafts: list[_Draft]) -> int:
    """Bölge dedektörü şeklin üstündeki tam genişlik satırlarla şeklin yanındaki dar sütunu iki
    ayrı paragraf verdiğinde (L-şekilli sarma) bunları tek paragrafta birleştirir.

    Koşullar: ikisi de gövde paragrafı, aynı punto (satır yüksekliği), üstteki cümle sonu
    noktalamasıyla bitmiyor, alttaki hemen altında (< 0.8 × satır yüksekliği) ve aynı sütunda
    (sol ya da sağ kenar hizalı). Birleşik blok, satır bantlarıyla şeklin yanında dar kalır.
    Döndürür: birleştirilen çift sayısı.
    """
    merged = 0
    changed = True
    while changed:
        changed = False
        cand = [d for d in drafts if d.kind is BlockKind.PARAGRAPH and d.skip is None
                and d.lines and not d.toc]
        for a in sorted(cand, key=lambda d: d.bbox.y0):
            ha = statistics.median(ln.bbox.height for ln in a.lines)
            tail = a.lines[-1].text.rstrip()
            if not tail or tail.endswith(tuple(_WRAP_SENTENCE_END)):
                continue
            best: _Draft | None = None
            for b in cand:
                if b is a or b.bbox.y0 < a.bbox.y0:
                    continue
                hb = statistics.median(ln.bbox.height for ln in b.lines)
                if abs(ha - hb) > 0.25 * max(ha, hb):
                    continue
                gap = b.bbox.y0 - a.lines[-1].bbox.y1
                if not -0.5 * ha <= gap < WRAP_MAX_GAP * ha:
                    continue
                ov = min(a.bbox.x1, b.bbox.x1) - max(a.bbox.x0, b.bbox.x0)
                if ov < 0.3 * min(a.bbox.width, b.bbox.width):
                    continue
                aligned = abs(b.bbox.x0 - a.bbox.x0) <= 3 * ha or abs(b.bbox.x1 - a.bbox.x1) <= 3 * ha
                if aligned and (best is None or b.bbox.y0 < best.bbox.y0):
                    best = b
            if best is None:
                continue
            a.line_bands = [*(a.line_bands or [a.bbox]), *(best.line_bands or [best.bbox])]
            a.lines = [*a.lines, *best.lines]
            a.bbox = a.bbox.union(best.bbox)
            a.confidence = min(a.confidence, best.confidence)
            drafts.remove(best)
            merged += 1
            changed = True
            break
    return merged


def _with_size(d: _Draft, size: float) -> None:
    d.lines = [ln.model_copy(update={"spans": [sp.model_copy(update={
        "font": sp.font.model_copy(update={"size": size})}) for sp in ln.spans]})
        for ln in d.lines]


def _draft_size(d: _Draft) -> float:
    return d.lines[0].spans[0].font.size


def _line_pitch(d: _Draft) -> float | None:
    """Aynı görsel satırdaki hafif eğik parçaları kümeleyip gerçek satır aralığını hesaplar."""
    bases = sorted(ln.spans[0].origin[1] for ln in d.lines if ln.spans)
    if len(bases) < 2:
        return None
    cur_sz = _draft_size(d)
    row_tol = max(1.0, 0.5 * cur_sz)
    rows: list[float] = [bases[0]]
    for b in bases[1:]:
        if b - rows[-1] <= row_tol:
            rows[-1] = (rows[-1] + b) / 2.0
        else:
            rows.append(b)
    gaps = [b - a for a, b in itertools.pairwise(rows) if b - a > max(1.0, 0.7 * cur_sz)]
    return statistics.median(gaps) if gaps else None


#: Gövde font boyutu medyana bu oranın üstünden yakınsa (ya da büyükse) medyana çekilir
BODY_SNAP_MIN = 0.85
#: Tek satırlı gövde bloğu medyanın bu oranından küçükse ölçüm hatasıdır: medyana çekilir
BODY_FLOOR = 0.6


def normalize_body_sizes(drafts: Sequence[_Draft], cjk: bool = False) -> float | None:
    """OCR gövde bloklarının font boyutunu sayfanın medyan gövde boyutuna normalize eder.

    - Tek tek ölçüm şişmesin: medyanın %85'inden büyük her gövde bloğu medyana çekilir
      (küçük punto dipnot/küçük yazı kendi boyutunda kalır).
    - Çok satırlı blokta font satır aralığıyla tutarlı olur: aralık/1.6 ≤ boyut ≤ aralık/1.1.
    - Tek satırlı blokta medyanın %60'ından küçük ölçüm medyana çekilir.
    - `cjk`: CJK satır aralığı geniştir (≈ 1,5 em); aralık Latin gibi 1,2 em varsayılırsa punto
      ~%30 şişer ve Türkçe metin sığmaz.
    Döndürür: medyan gövde boyutu (yoksa None).
    """
    max_ratio = CJK_PITCH_MAX_RATIO if cjk else BODY_PITCH_MAX_RATIO
    min_ratio = CJK_PITCH_MIN_RATIO if cjk else 1.6
    leading = CJK_LEADING if cjk else 1.2
    toc = [d for d in drafts if d.toc and d.lines and d.skip is None]
    if len(toc) >= 3:  # içindekiler satırları tek punto: ölçüm sapması satır satır değişmesin
        toc_size = round(statistics.median(_draft_size(d) for d in toc), 1)
        for d in toc:
            _with_size(d, toc_size)
    for d in drafts:
        if d.skip is not None or d.kind in (BlockKind.FORMULA, BlockKind.TABLE, BlockKind.CODE) \
                or not d.lines:
            continue
        pitch = _line_pitch(d)
        if pitch is not None and _draft_size(d) > pitch / max_ratio:
            _with_size(d, max(4.0, round(pitch / max_ratio, 1)))
        elif pitch is not None and _draft_size(d) < pitch / min_ratio:
            # ölçüm çökmesi (ör. gövde 10 pt iken 5.2 pt okunması): satır aralığı ≈ 1.2 em
            _with_size(d, max(4.0, round(pitch / leading, 1)))
    # medyanın %60'ının altında tek satır ölçümü: tüm çevrilebilir metin türlerinde ölçüm hatası
    floor_kinds = BODY_KINDS | {BlockKind.CAPTION, BlockKind.FOOTNOTE}
    body = [d for d in drafts if d.kind in BODY_KINDS and d.skip is None and d.lines]
    sizes: list[float] = []
    for d in body:
        sizes += [_draft_size(d)] * len(d.lines)
    if len(sizes) < 3:
        return None
    med = round(statistics.median(sizes), 1)
    for d in body:
        if _draft_size(d) >= BODY_SNAP_MIN * med:
            _with_size(d, med)
    # Başlık gövdeden küçük olmaz (serif kitapta kalın başlık ≥ gövde puntosu)
    for d in drafts:
        if d.kind is BlockKind.HEADING and d.skip is None and d.lines and _draft_size(d) < med:
            _with_size(d, med)
    for d in drafts:
        if d.kind in floor_kinds and d.skip is None and d.lines and _draft_size(d) < BODY_FLOOR * med:
            pitch = _line_pitch(d)
            # satır aralığı da çökmüşse (üst/alt simge satırları ayrı okunmuş) güvenilmez
            ok_pitch = pitch is not None and pitch >= BODY_FLOOR * med * leading
            _with_size(d, round(min(med, pitch / leading), 1) if ok_pitch and pitch else med)
    return med


BODY_KINDS = frozenset({BlockKind.PARAGRAPH, BlockKind.LIST_ITEM})



class OcrPageAnalyzer:
    """Tek taranmış sayfa → PageLayout (`detector="ocr"`)."""

    def __init__(self, engine: OcrEngine, detector: RegionDetector | None = None,
                 settings: OcrSettings | None = None, source_lang: str = "en") -> None:
        self.engine = engine
        self.detector = detector
        self.s = settings or OcrSettings()
        self.source_lang = source_lang
        #: CJK kare karakterde ascender ≈ em; Latin'de 0,70
        self.asc_em = CJK_ASCENDER_EM if is_cjk_lang(source_lang) else ASCENDER_EM

    def _clean(self, text: str) -> str:
        """İngilizce kaynakta model sızıntısı CJK karakterler silinir; zh/ja'da asla silinmez."""
        return (_CJK.sub("", text) if self.source_lang == "en" else text).strip()

    # --- bölgeler

    def detect_regions(self, page: pymupdf.Page) -> list[DetectedRegion]:
        w, h = page.rect.width, page.rect.height
        if self.detector is None:
            return [DetectedRegion("plain_text", b, 1.0)
                    for b in gutter_split(page_rgb(page, 72), w, h)]
        dpi = max(36, round(self.s.layout_long_side / max(w, h) * 72.0))
        png = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False).tobytes("png")  # type: ignore[no-untyped-call]
        page_box = BBox(x0=0, y0=0, x1=w, y1=h)
        out = []
        for r in self.detector.detect(png, (w, h)):
            box = r.bbox.intersection(page_box)
            if box is None or r.score < self.s.min_region_score:
                continue
            out.append(DetectedRegion(norm_label(r.label), box, r.score))
        return out

    # --- OCR

    def _ocr_region(self, img: np.ndarray, region: BBox, k: float) -> list[tuple[BBox, str, float]]:
        hpx, wpx = img.shape[:2]
        pad = 4 * k  # kenardaki harfler kırpılmasın
        x0, y0 = max(0, int(region.x0 * k - pad)), max(0, int(region.y0 * k - pad))
        x1, y1 = min(wpx, int(region.x1 * k + pad) + 1), min(hpx, int(region.y1 * k + pad) + 1)
        if x1 - x0 < 4 or y1 - y0 < 4:
            return []
        crop = np.ascontiguousarray(img[y0:y1, x0:x1])
        raw = self.engine.recognize(crop, offset_px=(x0, y0))
        out = []
        raw = [RawOcrLine(r.box, self._clean(r.text), r.score) for r in raw]
        for ln in merge_rows([r for r in raw if r.text]):
            bx0, by0, bx1, by1 = ln.box
            box = BBox(x0=(bx0 + x0) / k, y0=(by0 + y0) / k, x1=(bx1 + x0) / k, y1=(by1 + y0) / k)
            cx, cy = box.center
            if not (region.x0 <= cx <= region.x1 and region.y0 <= cy <= region.y1):
                continue  # kırpık payından giren komşu bölge satırı
            out.append(ocr_item(box, ln.text, ln.score,
                                [((c0 + x0) / k, (c1 + x0) / k) for c0, c1 in ln.cells]))
        return out

    @staticmethod
    def _crop(img: np.ndarray, box: BBox, k: float) -> np.ndarray:
        return img[max(0, int(box.y0 * k)): int(np.ceil(box.y1 * k)),
                   max(0, int(box.x0 * k)): int(np.ceil(box.x1 * k))]

    def _measure(self, box: BBox, img: np.ndarray, k: float) -> tuple[BBox, float, float | None]:
        """Mürekkebe sıkılaştırılmış kutu, taban çizgisi (pt) ve ascender yüksekliği (pt)."""
        m = measure_ink(self._crop(img, box, k))
        x0, y0 = max(0, int(box.x0 * k)) / k, max(0, int(box.y0 * k)) / k
        if m is None:
            return box, box.y1 - 0.2 * box.height, None
        tight = BBox(x0=x0 + m.x0 / k, y0=y0 + m.top / k, x1=x0 + m.x1 / k, y1=y0 + m.bottom / k)
        asc = (m.baseline - m.top) / k
        return tight, y0 + m.baseline / k, asc if asc > 0 else None

    def _text_line(self, box: BBox, baseline: float, text: str, kind: BlockKind,
                   img: np.ndarray, k: float, size: float) -> TextLine:
        font = FontInfo(
            name="OCR-Serif-Bold" if kind is BlockKind.HEADING else "OCR-Serif",
            size=size, is_bold=kind is BlockKind.HEADING, is_serif=True,
            color=ink_color(self._crop(img, box, k)))
        span = TextSpan(text=text, bbox=box, font=font, origin=(box.x0, baseline))
        return TextLine(bbox=box, spans=[span])

    def _ocr_single_pass(
        self,
        img: np.ndarray,
        text_regions: Sequence[DetectedRegion],
        protected: Sequence[BBox],
        k: float,
    ) -> tuple[list[list[tuple[BBox, str, float]]], list[tuple[BBox, str, float]]]:
        """Tek tam-sayfa OCR geçişi: korunan bölgeler beyazla maskelenir, satırlar bölgelere dağıtılır."""
        masked = img.copy()
        hpx, wpx = masked.shape[:2]
        for b in protected:
            masked[max(0, int(b.y0 * k)): min(hpx, int(np.ceil(b.y1 * k))),
                   max(0, int(b.x0 * k)): min(wpx, int(np.ceil(b.x1 * k)))] = 255
        # Korunan kutu kenarına değen gerçek metin/altyazı bölgelerinin piksellerini geri yükle
        for r in text_regions:
            b = r.bbox
            ry0, ry1 = max(0, int(b.y0 * k)), min(hpx, int(np.ceil(b.y1 * k)))
            rx0, rx1 = max(0, int(b.x0 * k)), min(wpx, int(np.ceil(b.x1 * k)))
            masked[ry0:ry1, rx0:rx1] = img[ry0:ry1, rx0:rx1]

        raw = self.engine.recognize(masked, offset_px=(0, 0))
        cleaned = [RawOcrLine(r.box, self._clean(r.text), r.score) for r in raw]
        cleaned = [r for r in cleaned if r.text]

        buckets: list[list[RawOcrLine]] = [[] for _ in text_regions]
        orphans: list[RawOcrLine] = []
        for r in cleaned:
            bx0, by0, bx1, by1 = r.box
            cx, cy = (bx0 + bx1) / (2.0 * k), (by0 + by1) / (2.0 * k)
            placed = False
            for idx, reg in enumerate(text_regions):
                rb = reg.bbox
                if rb.x0 <= cx <= rb.x1 and rb.y0 <= cy <= rb.y1:
                    buckets[idx].append(r)
                    placed = True
                    break
            if not placed and not any(
                pb.x0 <= cx <= pb.x1 and pb.y0 <= cy <= pb.y1 for pb in protected
            ):
                orphans.append(r)

        def to_items(raw_lines: list[RawOcrLine]) -> list[tuple[BBox, str, float]]:
            out = []
            for ln in merge_rows(raw_lines):
                bx0, by0, bx1, by1 = ln.box
                box = BBox(x0=bx0 / k, y0=by0 / k, x1=bx1 / k, y1=by1 / k)
                out.append(ocr_item(box, ln.text, ln.score,
                                    [(c0 / k, c1 / k) for c0, c1 in ln.cells]))
            return out

        return [to_items(b) for b in buckets], to_items(orphans)

    def _has_orphan_ink(self, img: np.ndarray, k: float, regions: Sequence[BBox]) -> bool:
        masked = img.copy()
        h, w = masked.shape[:2]
        for b in regions:
            e = b.expand(2.0)
            masked[max(0, int(e.y0 * k)): min(h, int(np.ceil(e.y1 * k))),
                   max(0, int(e.x0 * k)): min(w, int(np.ceil(e.x1 * k)))] = 255
        lum = masked.reshape(-1, 3).astype(np.int32) @ np.array([299, 587, 114]) // 1000
        return int((lum < 110).sum()) >= self.s.orphan_min_ink_px

    def analyze_page(self, page: pymupdf.Page) -> PageLayout:
        w, h = page.rect.width, page.rect.height
        regions = self.detect_regions(page)
        prot_regions = dedupe_regions([r for r in regions if r.label in PROTECTED_LABELS])
        protected = [r.bbox for r in prot_regions]
        text_regions = [r for r in regions if r.label not in PROTECTED_LABELS]
        # Şekil içindeki metin bölgeleri (devre etiketleri) şeklin parçasıdır: dokunulmaz
        text_regions = [r for r in text_regions
                        if not any(_inside_ratio(r.bbox, p) > 0.6 for p in protected)]
        text_regions = dedupe_regions(text_regions)
        regions = [*prot_regions, *text_regions]

        img = page_rgb(page, self.s.dpi)
        k = self.s.dpi / 72.0
        drafts: list[_Draft] = []
        taken: list[BBox] = []  # örtüşen bölgelerden aynı satır iki kez okunmasın
        if self.s.single_pass_ocr:
            per_region, orphan_items = self._ocr_single_pass(img, text_regions, protected, k)
            for r, raw_ocr in zip(text_regions, per_region, strict=True):
                kind = TEXT_LABELS.get(r.label, BlockKind.PARAGRAPH)
                ocr = [o for o in raw_ocr if not any(_overlap_ratio(o[0], t) > 0.5 for t in taken)]
                taken += [o[0] for o in ocr]
                if not ocr:
                    continue
                groups = (_split_paragraphs(ocr) if self.detector is None else [ocr])
                for g in groups:
                    drafts += self._drafts_for(g, kind, r.bbox if self.detector else None, img, k)
            if orphan_items and (self.detector is None or self._has_orphan_ink(
                img, k, [r.bbox for r in regions]
            )):
                rem = [o for o in orphan_items
                       if not any(_overlap_ratio(o[0], t) > 0.5 for t in taken)]
                orphan_out: list[_Draft] = []
                for g in _split_paragraphs(rem):
                    orphan_out += self._drafts_for(g, BlockKind.PARAGRAPH, None, img, k)
                if orphan_out:
                    log.info("bölge dışı metin: %d blok OCR ile eklendi", len(orphan_out))
                    drafts += orphan_out
        else:
            for r in text_regions:
                kind = TEXT_LABELS.get(r.label, BlockKind.PARAGRAPH)
                ocr = [o for o in self._ocr_region(img, r.bbox, k)
                       if not any(_overlap_ratio(o[0], t) > 0.5 for t in taken)]
                taken += [o[0] for o in ocr]
                if not ocr:
                    continue
                groups = (_split_paragraphs(ocr) if self.detector is None else [ocr])
                for g in groups:
                    drafts += self._drafts_for(g, kind, r.bbox if self.detector else None, img, k)
            if self.detector is not None:
                drafts += self._orphan_drafts(img, k, [r.bbox for r in regions], taken)

        absorb_table_neighbors(drafts)
        merge_wrapped_paragraphs(drafts)
        # Satır içi formüller, çizgisiz tablolar ve dikey metin de korunur (pikseller kalır)
        for d in drafts:
            if d.kind in (BlockKind.FORMULA, BlockKind.TABLE, BlockKind.CODE) \
                    or d.skip is SkipReason.VERTICAL_TEXT:
                protected.append(d.bbox)
        normalize_body_sizes(drafts, cjk=is_cjk_lang(self.source_lang))

        order, column = xy_cut([d.bbox for d in drafts], min_gap_x=0.015 * w)
        blocks = []
        for n, i in enumerate(order):
            blocks.append(self._block(drafts[i], page.number, n, column[i]))
        return PageLayout(index=page.number, width=w, height=h, rotation=page.rotation,
                          kind=PageKind.SCANNED, columns=max(column, default=0) + 1,
                          blocks=blocks, figure_regions=protected,
                          region_tags=[t for r in regions if (t := region_tag(r)) is not None])

    def _orphan_drafts(self, img: np.ndarray, k: float, regions: Sequence[BBox],
                       taken: Sequence[BBox]) -> list[_Draft]:
        """Hiçbir bölgeye düşmeyen mürekkep (dedektörün kaçırdığı/eşik altı kutu) için OCR.

        Tüm bölgeler beyaza boyanır; kalan mürekkep yeterliyse sayfa bir kez OCR'lanır ve
        satırlar paragraf gruplarına ayrılır. Kısa gürültü şema etiketi/NO_LETTERS olarak
        çevrilmez; sembol satırları korunan FORMULA olur.
        """
        masked = img.copy()
        h, w = masked.shape[:2]
        for b in regions:
            e = b.expand(2.0)
            masked[max(0, int(e.y0 * k)): min(h, int(np.ceil(e.y1 * k))),
                   max(0, int(e.x0 * k)): min(w, int(np.ceil(e.x1 * k)))] = 255
        lum = masked.reshape(-1, 3).astype(np.int32) @ np.array([299, 587, 114]) // 1000
        if int((lum < 110).sum()) < self.s.orphan_min_ink_px:
            return []
        raw = self.engine.recognize(masked, offset_px=(0, 0))
        raw = [RawOcrLine(r.box, self._clean(r.text), r.score) for r in raw]
        lines = []
        for ln in merge_rows([r for r in raw if r.text]):
            bx0, by0, bx1, by1 = ln.box
            box = BBox(x0=bx0 / k, y0=by0 / k, x1=bx1 / k, y1=by1 / k)
            if any(_overlap_ratio(box, t) > 0.5 for t in taken):
                continue
            lines.append(ocr_item(box, ln.text, ln.score, [(c0 / k, c1 / k) for c0, c1 in ln.cells]))
        out: list[_Draft] = []
        for g in _split_paragraphs(lines):
            out += self._drafts_for(g, BlockKind.PARAGRAPH, None, img, k)
        if out:
            log.info("bölge dışı metin: %d blok OCR ile eklendi", len(out))
        return out

    def _drafts_for(self, ocr: list[tuple[BBox, str, float]], kind: BlockKind,
                    region: BBox | None, img: np.ndarray, k: float) -> list[_Draft]:
        """Dikey satırları ve çizgisiz tablo satırlarını ayırır, kalan satırları bloklar."""
        out: list[_Draft] = []
        horiz = []
        for item in ocr:
            if is_vertical_box(item[0], item[1]):
                out.append(self._vertical_draft(item, img, k))
            else:
                horiz.append(item)
        if kind in (BlockKind.PARAGRAPH, BlockKind.LIST_ITEM):
            horiz.sort(key=lambda t: (t[0].y0 + t[0].y1) / 2)
            code = code_line_flags([t[1] for t in horiz])
            groups: list[tuple[str, list[tuple[BBox, str, float]]]] = []
            for item, is_code in zip(horiz, code, strict=True):
                tag = "code" if is_code else "text"
                if groups and groups[-1][0] == tag:
                    groups[-1][1].append(item)
                else:
                    groups.append((tag, [item]))
            for tag, g in groups:
                if tag == "code":
                    out.append(self._code_draft(g, img, k))
                else:
                    out += self._text_runs(g, kind, region, img, k)
            return out
        if horiz:
            out += self._text_drafts(horiz, kind, region, img, k)
        return out

    def _text_runs(self, items: list[tuple[BBox, str, float]], kind: BlockKind,
                   region: BBox | None, img: np.ndarray, k: float) -> list[_Draft]:
        out: list[_Draft] = []
        for is_table, run in tabular_runs(items, self.s.line_height_ratio):
            out += self._table_or_text(is_table, run, kind, region, img, k)
        return out

    def _table_or_text(self, is_table: bool, items: list[tuple[BBox, str, float]],
                       kind: BlockKind, region: BBox | None, img: np.ndarray, k: float
                       ) -> list[_Draft]:
        if is_table:
            return [self._table_draft(items, img, k)]
        if not items:
            return []
        # İçindekiler satırları birbirine yapıştırılmaz: her satır (başlık + sağdaki sayfa
        # numarası parçaları birleştirilerek) kendi bloğu olur
        out: list[_Draft] = []
        batch: list[tuple[BBox, str, float]] = []
        for row in _visual_rows(items):
            box, text, _cells = _row_parts(row)
            if is_toc_row(text):
                if batch:
                    out += self._text_drafts(batch, kind, region, img, k)
                    batch = []
                merged = (box, text, min(r[2] for r in row))
                for d in self._text_drafts([merged], kind, None, img, k):
                    d.toc = True
                    out.append(d)
            else:
                batch += row
        if batch:
            out += self._text_drafts(batch, kind, region, img, k)
        return out

    def _code_draft(self, items: list[tuple[BBox, str, float]], img: np.ndarray, k: float
                    ) -> _Draft:
        """Satır numaralı program listesi: tek CODE bloğu, çevrilmez, pikseller korunur."""
        size = max(4.0, round(statistics.median(b.height for b, _, _ in items)
                              / self.s.line_height_ratio, 1))
        lines = [self._text_line(b, b.y1 - 0.2 * b.height, t, BlockKind.CODE, img, k, size)
                 for b, t, _ in items]
        return _Draft(BlockKind.CODE, _union([b for b, _, _ in items]), lines,
                      min(sc for _, _, sc in items))

    def _vertical_draft(self, item: tuple[BBox, str, float], img: np.ndarray, k: float) -> _Draft:
        """90° dönük satır: çevrilmez (vektörel PDF'teki dikey metin kuralı), pikseller kalır."""
        box, text, score = item
        size = max(4.0, round(box.width / self.s.line_height_ratio, 1))
        ln = self._text_line(box, box.y1, text, BlockKind.PARAGRAPH, img, k, size)
        ln = ln.model_copy(update={"direction": (0.0, -1.0)})
        return _Draft(BlockKind.PARAGRAPH, box, [ln], score, None, SkipReason.VERTICAL_TEXT)

    def _table_draft(self, items: list[tuple[BBox, str, float]], img: np.ndarray, k: float
                     ) -> _Draft:
        """Çizgisiz tablo: tek TABLE bloğu, çevrilmez, orijinal pikseller korunur."""
        size = max(4.0, round(statistics.median(b.height for b, _, _ in items)
                              / self.s.line_height_ratio, 1))
        lines = [self._text_line(b, b.y1 - 0.2 * b.height, t, BlockKind.TABLE, img, k, size)
                 for b, t, _ in items]
        return _Draft(BlockKind.TABLE, _union([b for b, _, _ in items]), lines,
                      min(sc for _, _, sc in items))

    def _text_drafts(self, ocr: list[tuple[BBox, str, float]], kind: BlockKind,
                     region: BBox | None, img: np.ndarray, k: float) -> list[_Draft]:
        measured = [self._measure(b, img, k) for b, _, _ in ocr]
        ascs = [a for _, _, a in measured if a is not None]
        if ascs:  # ascender (büyük harf/uzun harf) yüksekliği ≈ 0,7 em
            size = statistics.median(ascs) / self.asc_em
        else:
            size = statistics.median(b.height for b, _, _ in ocr) / self.s.line_height_ratio
        size = max(4.0, round(size, 1))
        ocr = [(tb, t, sc) for (tb, _, _), (_, t, sc) in zip(measured, ocr, strict=True)]
        base_of = {id(item): bl for item, (_, bl, _) in zip(ocr, measured, strict=True)}
        # ardışık normal satırlar bir blok; formül satırı kendi bloğu
        runs: list[tuple[bool, list[tuple[BBox, str, float]]]] = []
        for item in ocr:
            mathy = is_mathy(item[1], item[2], self.s.min_line_score)
            if runs and runs[-1][0] == mathy and not mathy:
                runs[-1][1].append(item)
            else:
                runs.append((mathy, [item]))
        out = []
        for mathy, items in runs:
            bk = BlockKind.FORMULA if mathy else kind
            lines = [self._text_line(it[0], base_of[id(it)], it[1], bk, img, k, size)
                     for it in items]
            bbox = _union([b for b, _, _ in items])
            if not mathy and region is not None and len(items) > 1:
                # paragraf yeniden dizilirken bölgenin tam genişliğini kullanabilir
                bbox = BBox(x0=min(bbox.x0, region.x0), y0=bbox.y0,
                            x1=max(bbox.x1, region.x1), y1=bbox.y1)
            out.append(_Draft(bk, bbox, lines, min(s for _, _, s in items), region))
        return out

    @staticmethod
    def _block(d: _Draft, page_index: int, order: int, column: int) -> LayoutBlock:
        text = join_texts([ln.text for ln in d.lines])
        kind = d.kind
        if kind is BlockKind.RUNNING_HEADER and not _LETTER.search(text):
            kind = BlockKind.PAGE_NUMBER
        translatable = kind not in NON_TRANSLATABLE_KINDS and d.skip is None
        skip: SkipReason | None = d.skip if d.skip is not None else (
            None if translatable else SkipReason.KIND)
        if translatable and not _LETTER.search(text):
            translatable, skip = False, SkipReason.NO_LETTERS
        elif translatable and len(text.strip()) <= SHORT_LABEL_LEN and not _CJK_WORD.search(text):
            kind, translatable, skip = BlockKind.DIAGRAM_LABEL, False, SkipReason.DIAGRAM_LABEL
        if not translatable:
            lines = [ln.model_copy(update={"spans": [s.model_copy(update={
                "translatable": False, "skip_reason": skip}) for s in ln.spans]})
                for ln in d.lines]
        else:
            lines = d.lines
        return LayoutBlock(
            id=f"p{page_index:04d}-b{order + 1:04d}", page_index=page_index, kind=kind,
            bbox=d.bbox, lines=lines, reading_order=order, column=column,
            line_bands=d.line_bands if translatable else [],
            translatable=translatable, skip_reason=skip, detector=DETECTOR_NAME,
            confidence=max(0.0, min(1.0, d.confidence)))


def _union(boxes: Sequence[BBox]) -> BBox:
    u = boxes[0]
    for b in boxes[1:]:
        u = u.union(b)
    return u


def _inside_ratio(a: BBox, b: BBox) -> float:
    inter = a.intersection(b)
    return inter.area / a.area if inter is not None and a.area > 0 else 0.0


def _overlap_ratio(a: BBox, b: BBox) -> float:
    """Kesişimin küçük kutuya oranı."""
    inter = a.intersection(b)
    small = min(a.area, b.area)
    return inter.area / small if inter is not None and small > 0 else 0.0


def dedupe_regions(regions: Sequence[DetectedRegion], thr: float = 0.7) -> list[DetectedRegion]:
    """Aynı metni iki etiketle (ör. caption + plain text) bulan örtüşen bölgeleri tekilleştirir.

    Skoru yüksek olan önce alınır; küçük kutusunun ≥ %70'i alınmış bir bölgeyle örtüşen
    bölge atılır. Tamamen içeren büyük bölge (paragraf ⊃ satır) de aynı kuralla tekilleşir.
    """
    kept: list[DetectedRegion] = []
    for r in sorted(regions, key=lambda r: -r.score):
        if any(_overlap_ratio(r.bbox, k.bbox) >= thr for k in kept):
            continue
        kept.append(r)
    return kept


def _split_paragraphs(ocr: list[tuple[BBox, str, float]]) -> list[list[tuple[BBox, str, float]]]:
    """Bölge tespiti yokken tam sayfa OCR satırlarını blok gruplarına ayırır.

    Aynı sütunda (yatay örtüşme) ve dikey boşluğu satır yüksekliğinin %80'inden az olan satırlar
    aynı paragraftır.
    """
    groups: list[list[tuple[BBox, str, float]]] = []
    for item in sorted(ocr, key=lambda t: (t[0].y0, t[0].x0)):
        b = item[0]
        for g in groups:
            last = g[-1][0]
            gap = b.y0 - last.y1
            overlap = min(b.x1, last.x1) - max(b.x0, last.x0)
            if -0.5 * b.height < gap < 0.8 * b.height and overlap > 0.3 * min(b.width, last.width):
                g.append(item)
                break
        else:
            groups.append([item])
    return groups


# --------------------------------------------------------------------------- backend


class OcrBackend:
    """PyMuPDF analizi + taranmış sayfalar için OCR hattı (LayoutBackend)."""

    name = "ocr"

    def __init__(self, base: PyMuPDFBackend | None = None, *, settings: OcrSettings | None = None,
                 detector: RegionDetector | None = None, engine: OcrEngine | None = None,
                 release_gpu_after_layout: bool = True, device: str = "auto",
                 auto_detector: bool = True, source_lang: str = "en") -> None:
        self.base = base or PyMuPDFBackend()
        self.s = settings or OcrSettings()
        self.mode = self.s.mode
        self.detector = detector
        self.engine = engine
        self.release_gpu = release_gpu_after_layout
        self.device = device
        self.auto_detector = auto_detector
        self.source_lang = source_lang
        self.ocr_pages: list[int] = []

    def needs_ocr(self, page: pymupdf.Page, layout: PageLayout) -> bool:
        if self.mode == "off":
            return False
        if self.mode == "always":
            return True
        if layout.kind is PageKind.SCANNED:
            return True
        # görünmez (render mode 3) OCR katmanlı sayfa: MIXED da VECTOR da taranmıştır
        return layout.kind in (PageKind.MIXED, PageKind.VECTOR) and invisible_text_ratio(page) > 0.5

    def _analyzer(self) -> OcrPageAnalyzer:
        if self.engine is None:
            self.engine = RapidOcrEngine(use_gpu=self.s.ocr_on_gpu, use_cls=self.s.use_cls,
                                         source_lang=self.source_lang)
        if self.detector is None and self.auto_detector:
            self.detector = default_detector(self.s, self.device)
            self.auto_detector = False
        return OcrPageAnalyzer(self.engine, self.detector, self.s, self.source_lang)

    def analyze(self, pdf_path: Path, pages: Sequence[int] | None = None) -> DocumentIR:
        ir = self.base.analyze(pdf_path, pages)
        if self.mode == "off":
            return ir
        new_pages: list[PageLayout] = []
        self.ocr_pages = []
        analyzer: OcrPageAnalyzer | None = None
        with pymupdf.open(pdf_path) as doc:  # type: ignore[no-untyped-call]
            try:
                todo = {layout.index for layout in ir.pages
                        if self.needs_ocr(doc[layout.index], layout)}
                if todo:
                    emit(Stage.ANALYZE, EventKind.INFO,
                         f"{len(todo)} taranmış sayfa OCR'a gidiyor", ocr_pages=len(todo))
                for layout in ir.pages:
                    page = doc[layout.index]
                    if layout.index in todo:
                        if analyzer is None:
                            activity(Stage.ANALYZE, "OCR ve bölge dedektörü yükleniyor …")
                            analyzer = self._analyzer()
                        activity(Stage.ANALYZE, f"Sayfa {layout.index + 1} — OCR & bölge analizi "
                                 "sürüyor", page=layout.index + 1)
                        new_layout = analyzer.analyze_page(page)
                        new_pages.append(new_layout)
                        self.ocr_pages.append(layout.index)
                        emit(Stage.ANALYZE, EventKind.PROGRESS,
                             f"Sayfa {layout.index + 1} — OCR & bölge analizi "
                             f"({len(new_layout.blocks)} blok)",
                             done=len(self.ocr_pages), total=len(todo), phase="ocr",
                             page=layout.index + 1, blocks=len(new_layout.blocks))
                    else:
                        new_pages.append(layout)
            finally:
                if analyzer is not None and self.release_gpu:
                    self.release()
        if self.ocr_pages:
            log.info("OCR: %d sayfa (%s)", len(self.ocr_pages), self.ocr_pages)
        return DocumentIR.model_validate({**ir.model_dump(), "pages": [
            p.model_dump() for p in new_pages]})

    def release(self) -> None:
        """Layout/OCR bitti: dedektör (ve süreci) ile OCR oturumu bırakılır → VRAM boş."""
        try:
            if self.detector is not None:
                self.detector.release()
        finally:
            if self.engine is not None:
                self.engine.release()


def build_backend(settings: Any, source_lang: str = "en") -> LayoutBackend:
    """Ayarlardan ingestion backend'i: OCR kapalıysa saf PyMuPDF."""
    base = PyMuPDFBackend(
        min_font_pt=settings.layout.min_font_size_pt,
        short_label_max_len=settings.layout.short_label_max_len,
        figure_label_max_len=settings.layout.figure_label_max_len,
        translate_tables=settings.layout.translate_tables,
    )
    if settings.ocr.mode == "off":
        return base
    return OcrBackend(base, settings=settings.ocr,
                      release_gpu_after_layout=settings.layout.release_gpu_after_layout,
                      device=settings.layout.device, source_lang=source_lang)


__all__ = ["DETECTOR_NAME", "IsolatedDetector", "OcrBackend", "OcrEngine", "OcrPageAnalyzer",
           "RapidOcrEngine", "RawOcrLine", "build_backend", "default_detector", "ink_color",
           "invisible_text_ratio", "is_mathy", "merge_rows", "normalize_rapidocr", "page_rgb"]
