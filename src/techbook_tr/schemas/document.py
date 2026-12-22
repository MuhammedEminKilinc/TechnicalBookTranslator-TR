"""Belge ara temsili (DocumentIR): tüm katmanların ortak veri sözleşmesi."""

from __future__ import annotations

from collections.abc import Iterator
from enum import StrEnum
from typing import Literal

from pydantic import Field, model_validator

from ..languages import join_sep
from .geometry import BBox, Strict
from .glossary import DomainProfile

HORIZONTAL: tuple[float, float] = (1.0, 0.0)


class BlockKind(StrEnum):
    PARAGRAPH = "paragraph"
    HEADING = "heading"
    LIST_ITEM = "list_item"
    CAPTION = "caption"
    FOOTNOTE = "footnote"
    RUNNING_HEADER = "running_header"
    PAGE_NUMBER = "page_number"
    CODE = "code"
    FORMULA = "formula"  # sembolik formül: çevrilmez
    VERBAL_EQUATION = "verbal_equation"  # "Torque = Force × Radius": kelimeler çevrilir
    DIAGRAM_LABEL = "diagram_label"  # şema/resim etiketi: A1, R1, GPIO12, Ø12, ±0.05
    DRAWING_CALLOUT = "drawing_callout"  # "SECTION A-A", "DETAIL B": kelime çevrilir, harf korunur
    COPYRIGHT = "copyright"
    TABLE = "table"
    TABLE_CELL = "table_cell"  # tablonun çevrilebilir başlık/açıklama hücresi (Faz 2 Adım 5)
    FIGURE = "figure"
    INDEX_ENTRY = "index_entry"  # dizin girdisi: "Brushholder, 5f"
    IMAGE_LABEL = "image_label"  # gömülü raster şekil içindeki açıklama (Faz 2 Adım 6)


#: Bu türlerdeki bloklar varsayılan olarak çevrilmez.
NON_TRANSLATABLE_KINDS: frozenset[BlockKind] = frozenset(
    {
        BlockKind.PAGE_NUMBER,
        BlockKind.CODE,
        BlockKind.FORMULA,
        BlockKind.DIAGRAM_LABEL,
        BlockKind.COPYRIGHT,
        BlockKind.TABLE,  # Faz 1: tablolar dokunulmadan kalır
        BlockKind.FIGURE,
    }
)


class SkipReason(StrEnum):
    """Bir blok/span'in neden çeviriye gitmediği; QA ve inceleme için açıkça kaydedilir."""

    KIND = "kind"  # BlockKind gereği
    DIAGRAM_LABEL = "diagram_label"  # alan profilinin tanıdığı kısa şema/resim etiketi
    TINY_FONT = "tiny_font"  # 5 pt altı (telif satırları)
    VERTICAL_TEXT = "vertical_text"  # dir != (1, 0)
    NO_LETTERS = "no_letters"  # yalnızca rakam / sembol
    COPYRIGHT_NOTICE = "copyright_notice"  # "© ACME 2014"
    SECTION_LETTER = "section_letter"  # dizin bölüm harfi "C"
    MANUAL = "manual"  # insan inceleyici kararı


class SpanRole(StrEnum):
    """Aynı blokta karışık gelen öğeleri span düzeyinde ayırmak için."""

    BODY = "body"
    RUNNING_HEADER = "running_header"  # ör. beyaz ünite başlığı
    PAGE_NUMBER = "page_number"  # ör. aynı şeritteki siyah sayfa numarası
    CAPTION_LABEL = "caption_label"  # "FIGURE 1-7" (kalın kısım)
    MATH_SYMBOL = "math_symbol"  # sözel formül içindeki =, ×
    INLINE_CODE = "inline_code"  # paragraf içindeki monospace span
    DIAGRAM_LABEL = "diagram_label"
    COPYRIGHT = "copyright"


class FontInfo(Strict):
    name: str  # ham ad, ör. "ABCDEF+Helvetica-Bold"
    size: float = Field(gt=0)
    is_bold: bool = False
    is_italic: bool = False
    is_serif: bool = False
    is_monospace: bool = False
    is_math: bool = False  # MathematicalPi, Symbol, CMSY ...
    color: int = 0  # sRGB int (0xRRGGBB)
    ascender: float | None = None
    descender: float | None = None

    @property
    def base_name(self) -> str:
        """Subset önekini ("ABCDEF+") atar."""
        prefix, sep, rest = self.name.partition("+")
        if sep and len(prefix) == 6 and prefix.isupper() and prefix.isalpha():
            return rest
        return self.name

    @property
    def style_family(self) -> Literal["serif", "sans", "mono", "math"]:
        if self.is_math:
            return "math"
        if self.is_monospace:
            return "mono"
        return "serif" if self.is_serif else "sans"


class TextSpan(Strict):
    text: str  # normalize edilmiş metin ("U N I T 1" → "UNIT 1", "∆" → "Δ")
    raw_text: str | None = None  # normalize edildiyse PDF'teki ham metin
    bbox: BBox
    font: FontInfo
    origin: tuple[float, float]  # baseline başlangıcı
    role: SpanRole = SpanRole.BODY
    translatable: bool = True
    skip_reason: SkipReason | None = None


class TextLine(Strict):
    bbox: BBox
    spans: list[TextSpan]
    direction: tuple[float, float] = HORIZONTAL

    @property
    def is_horizontal(self) -> bool:
        dx, dy = self.direction
        return abs(dx - 1.0) < 1e-3 and abs(dy) < 1e-3

    @property
    def text(self) -> str:
        return "".join(s.text for s in self.spans)


class RenderPlan(Strict):
    """reconstruction/fit çıktısı: blok metninin nasıl basıldığı."""

    font_file: str
    font_size: float = Field(gt=0)
    line_height: float = Field(gt=0)  # font boyutunun katı
    scale_applied: float = Field(default=1.0, gt=0, le=1.0)
    h_scale: float = Field(default=1.0, gt=0, le=1.0)  # yatay ölçek (dar basım)
    overflow_pt: float = Field(default=0.0, ge=0)
    expanded_bbox: BBox | None = None
    #: Basılan satırların gerçek kapladığı alan (QA: metin bölgesi maskesi)
    used_bbox: BBox | None = None


class TableCellInfo(Strict):
    """Tablo hücresi bloğunun tablo içindeki yeri; çizgiler ve dolgular asla değişmez."""

    table_id: str  # "p0003-t01": aynı tablonun hücreleri aynı pakette çevrilir
    row: int = Field(ge=0)
    col: int = Field(ge=0)
    is_header: bool = False
    cell_bbox: BBox  # hücrenin (çizgiler dâhil) dış kutusu
    align: Literal["left", "center", "right"] = "left"


class ImageLabelInfo(Strict):
    """Raster görsel içindeki bir açıklamanın görseldeki yeri (piksel koordinatı).

    İki kaynak: gömülü görsel nesnesi (`xref > 0`) ya da taranmış sayfadan kırpılan bölge
    (`region` dolu, `xref == 0`): şekil ya da tablo kırpığı `region_dpi` çözünürlüğünde
    okunur, `rotate` kadar `np.rot90` dönüşüyle yazı yatay duruma getirilir.
    """

    xref: int = Field(default=0, ge=0)  # PDF görsel nesnesi (taranmış sayfa kırpığında 0)
    image_size: tuple[int, int]  # (genişlik, yükseklik) px; kırpıkta döndürülmüş çerçevenin boyutu
    #: Açıklamanın satır kutuları (x0, y0, x1, y1), görsel pikselinde; üst üste/yatay hizalı
    line_boxes: list[tuple[float, float, float, float]]
    ink: int = 0  # özgün metin rengi, sRGB int
    align: Literal["left", "center", "right"] = "left"
    #: Taranmış sayfa kırpığı: sayfa koordinatındaki (px hizalı) bölge; None → gömülü görsel
    region: BBox | None = None
    region_dpi: int = Field(default=0, ge=0)
    #: Kırpığa uygulanan `np.rot90` dönüş sayısı (0, 1 = 90° sola, 3 = 90° sağa)
    rotate: Literal[0, 1, 3] = 0
    source: Literal["image", "figure", "table"] = "image"

    @model_validator(mode="after")
    def _origin(self) -> ImageLabelInfo:
        if self.xref == 0 and (self.region is None or self.region_dpi <= 0):
            raise ValueError("görsel etiketi xref ya da region+region_dpi gerektirir")
        return self

    @property
    def region_key(self) -> str:
        """Aynı kaynaktan (görsel nesnesi ya da kırpık) gelen etiketlerin ortak kimliği."""
        if self.region is None:
            return f"img{self.xref}"
        r = self.region
        # Dört köşe (0,1 pt), çözünürlük, dönüş ve kaynak türü: çakışan kırpıklar karışmaz
        return (f"reg-{self.source}-{round(r.x0 * 10)}x{round(r.y0 * 10)}x{round(r.x1 * 10)}"
                f"x{round(r.y1 * 10)}d{self.region_dpi}r{self.rotate}")

    @property
    def is_figure(self) -> bool:
        """Şekil/görsel etiketi mi (tablo kırpığı değil)."""
        return self.source != "table"


class LayoutBlock(Strict):
    id: str = Field(pattern=r"^p\d{4}-b\d{4}$")  # "p0012-b0007"
    page_index: int = Field(ge=0)
    kind: BlockKind
    bbox: BBox
    lines: list[TextLine] = []
    #: Sarmalamalı paragraflar için her satırın kullanılabilir yatay bandı.
    #: Boşsa tüm `bbox` tek bant kabul edilir.
    line_bands: list[BBox] = []
    reading_order: int = Field(ge=0)
    column: int | None = None
    translatable: bool = True
    skip_reason: SkipReason | None = None
    detector: str = "pymupdf"
    confidence: float = Field(default=1.0, ge=0, le=1)
    #: Çok satırlı yapıların doğrusal metni (kesirli denklem: "Slip = (Ns − N) / (Ns) × 100").
    #: Doluysa source_text bunu döndürür.
    linear_text: str | None = None
    # Çeviri sonrası doldurulur
    translated_text: str | None = None
    render_plan: RenderPlan | None = None
    #: Yalnızca `BlockKind.TABLE_CELL` bloklarında dolu
    table_cell: TableCellInfo | None = None
    #: Yalnızca `BlockKind.IMAGE_LABEL` bloklarında dolu
    image_label: ImageLabelInfo | None = None

    @model_validator(mode="after")
    def _consistency(self) -> LayoutBlock:
        if (self.kind is BlockKind.IMAGE_LABEL) != (self.image_label is not None):
            raise ValueError("image_label yalnızca IMAGE_LABEL bloklarında bulunur (ve zorunludur)")
        if (self.kind is BlockKind.TABLE_CELL) != (self.table_cell is not None):
            raise ValueError("table_cell yalnızca TABLE_CELL bloklarında bulunur (ve zorunludur)")
        if not self.id.startswith(f"p{self.page_index:04d}-"):
            raise ValueError(f"blok id'si sayfa ile uyuşmuyor: {self.id} / {self.page_index}")
        if self.kind in NON_TRANSLATABLE_KINDS and self.translatable:
            raise ValueError(f"{self.kind} türündeki blok çevrilebilir işaretlenemez")
        if not self.translatable and self.skip_reason is None:
            raise ValueError("çevrilmeyen blok için skip_reason zorunlu")
        for band in self.line_bands:
            if not self.bbox.contains(band, tol=1.0):
                raise ValueError(f"line_band blok bbox'ının dışında: {band}")
        return self

    @property
    def source_text(self) -> str:
        """Çevrilebilir span'lerin satır sonlarında boşlukla birleştirilmiş metni."""
        if self.linear_text is not None:
            return self.linear_text
        parts: list[str] = []
        for line in self.lines:
            t = "".join(s.text for s in line.spans if s.translatable).strip()
            if t:
                parts.append(t)
        # Dizinde satır sonu tiresi bileşik kelimenin parçasıdır ('induction-' + 'run motor')
        return _join_lines(parts, keep_hyphen=self.kind is BlockKind.INDEX_ENTRY)

    @property
    def dominant_font(self) -> FontInfo | None:
        weights: dict[str, tuple[float, FontInfo]] = {}
        for line in self.lines:
            for s in line.spans:
                key = f"{s.font.name}@{s.font.size:.1f}"
                prev = weights.get(key, (0.0, s.font))[0]
                weights[key] = (prev + len(s.text), s.font)
        if not weights:
            return None
        return max(weights.values(), key=lambda w: w[0])[1]

    @property
    def bands(self) -> list[BBox]:
        return self.line_bands or [self.bbox]


def _join_lines(parts: list[str], keep_hyphen: bool = False) -> str:
    out = ""
    for p in parts:
        if not out:
            out = p
        elif out.endswith("-") and len(out) > 1 and out[-2].isalpha() and keep_hyphen:
            out = out + p
        elif out.endswith("-") and len(out) > 1 and out[-2].isalpha():
            out = out[:-1] + p  # satır sonu tirelemesi
        elif out.endswith(("–", "-")) and len(out) > 1 and out[-2].isdigit() and p[:1].isdigit():
            out = out + p  # sayı aralığı: "332–" + "333" → "332–333"
        else:
            out = f"{out}{join_sep(out, p)}{p}"
    return out


class PageKind(StrEnum):
    VECTOR = "vector"
    SCANNED = "scanned"
    MIXED = "mixed"


class RegionTag(Strict):
    """Bölge dedektörünün bulduğu şekil/tablo/formül kutusu (taranmış sayfa)."""

    bbox: BBox
    label: Literal["figure", "table", "formula"]
    #: Vektör sayfada bozuk kodlamalı (U+FFFD / kontrol baytı) satır kutuları: yalnızca bunlar OCR'dan alınır
    garbled: list[BBox] = []


class PageLayout(Strict):
    index: int = Field(ge=0)
    width: float = Field(gt=0)
    height: float = Field(gt=0)
    rotation: int = 0
    kind: PageKind = PageKind.VECTOR
    columns: int = Field(default=1, ge=1)
    blocks: list[LayoutBlock] = []
    figure_regions: list[BBox] = []  # vektör/raster şekil alanları: asla silinmez
    #: Taranmış sayfada dedektörün şekil/tablo/formül ayrımı (`figure_regions` türsüzdür)
    region_tags: list[RegionTag] = []
    #: Satır içi dikey çizgi çizimleri (|ε| mutlak değer çubukları): metne "|" olarak eklenir,
    #: çevrilen blokta çizim silinir (yoksa yeniden akan metnin üstünde kalır)
    inline_bars: list[BBox] = []
    #: Ince düz çizgiler, çerçeve kenarları ve ok uçları: yeni metnin geçmemesi gereken vektör engeller
    ink_lines: list[BBox] = []

    @model_validator(mode="after")
    def _blocks_on_page(self) -> PageLayout:
        ids = [b.id for b in self.blocks]
        if len(ids) != len(set(ids)):
            raise ValueError(f"sayfa {self.index}: tekrarlanan blok id'si")
        for b in self.blocks:
            if b.page_index != self.index:
                raise ValueError(f"blok {b.id} başka sayfaya ait")
        return self


class DocumentIR(Strict):
    schema_version: Literal["1.1"] = "1.1"
    source_path: str
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    page_count: int = Field(ge=0)
    source_lang: str = "en"
    target_lang: str = "tr"
    pages: list[PageLayout]
    domain: DomainProfile | None = None

    @model_validator(mode="after")
    def _pages(self) -> DocumentIR:
        if len(self.pages) > self.page_count:
            raise ValueError("pages, page_count'tan fazla olamaz")
        return self

    def iter_blocks_in_reading_order(self) -> Iterator[LayoutBlock]:
        for page in sorted(self.pages, key=lambda p: p.index):
            yield from sorted(page.blocks, key=lambda b: b.reading_order)

    def block(self, block_id: str) -> LayoutBlock:
        page_index = int(block_id[1:5])
        for page in self.pages:
            if page.index == page_index:
                for b in page.blocks:
                    if b.id == block_id:
                        return b
        raise KeyError(block_id)
