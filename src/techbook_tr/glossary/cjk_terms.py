"""Çince/Japonca kaynak için otomatik terim madenciliği (0 LLM maliyeti).

CJK metin boşlukla ayrılmadığından kelime bölmek yerine şu yol izlenir:
  1. Metin, işlev karakterleri/edatlarla (的 了 在 是 和 与 为 之 / の は が を に で と た て す る …),
     ASCII harf/rakam ve noktalama ile parçalara bölünür; geriye CJK teknik tamlamalar kalır.
  2. Başlık, altyazı, tablo başlığı ve dizin girdilerindeki 2–8 harflik parçalar güçlü adaydır.
  3. Gövdede 2–6 harflik alt dizeler sayılır; sıklığı yeterli olan ve her geçişi daha uzun bir
     adayın içinde kalmayan (azami) tamlamalar aday olur.
Adaylar `TermCandidate` olarak `extract_candidates` ile aynı biçimde döner (boşluksuz kaynak).
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from ..languages import is_cjk_lang
from ..schemas import BlockKind, DocumentIR

_HAN = "一-鿿"
_KATA = "ァ-ヿー"
_HIRA = "ぁ-ゟ"

#: Çince: terimin parçası olması olası olmayan işlev sözcükleri (çok karakterli önce)
ZH_STOP_WORDS = (
    "以及", "或者", "可以", "进行", "通过", "因此", "但是", "如果", "所以", "使用", "其中", "这个",
    "这种", "一个", "我们", "它们", "以下", "如下", "采用", "需要", "具有", "利用", "同时", "由于",
    "对于", "为了", "因为", "没有", "已经", "能够", "一般", "主要", "可能", "以上", "之间", "之后",
    "之前", "所示", "其他", "如图", "图中", "根据", "按照", "此外", "然后", "首先", "其次", "例如",
    "比如", "即可", "就是", "还是", "而且", "并且", "不是", "包括", "称为", "叫做", "所有", "任何",
)
#: Çince tek karakterli işlev sözcükleri (terim içinde de geçebilenler dışarıda bırakılır)
ZH_STOP_CHARS = "的了是和与及或将把也都就很而且但如其所之为在从以这那该个"
#: Japonca: çok karakterli edat/çekim kalıpları (hiragana)
JA_STOP_WORDS = (
    "している", "されている", "してください", "ください", "によって", "における", "について",
    "として", "による", "により", "できる", "できます", "されます", "されて", "される", "された",
    "します", "しました", "して", "から", "まで", "より", "など", "および", "または", "また",
    "ため", "こと", "され", "もの", "です", "ます", "ました", "ません", "ある", "いる", "ない", "なる",
    "する", "れる", "られる",
)
JA_STOP_CHARS = "のはがをにでとたてするもへやか"

#: Terim olmayan genel CJK sözcükler (tek başına aday olamaz)
GENERIC_CJK = frozenset({
    "我们", "它们", "他们", "这样", "那样", "什么", "怎么", "时候", "问题", "情况", "方法", "方式",
    "内容", "部分", "过程", "结果", "作用", "目的", "原因", "提高", "降低", "增加", "减少", "变化",
    "说明", "图示", "如下", "以下", "所示", "表示", "要求", "条件", "特点", "特性", "进行", "第一",
    "第二", "第三", "各种", "不同", "相同", "一些", "一般", "主要", "重要", "必要", "必须", "可能",
    "場合", "場所", "状態", "方法", "内容", "部分", "結果", "問題", "目的", "原因", "説明", "以下",
    "以上", "必要", "重要", "場面", "ところ", "ほど", "ここ", "それ", "これ", "あれ", "どの",
})

_RUN_RE = re.compile(rf"[{_HAN}{_KATA}{_HIRA}々〆〇]+")
_HAS_CONTENT = re.compile(rf"[{_HAN}{_KATA}]")
_HIRA_RE = re.compile(rf"[{_HIRA}]")
_HIRA_TAIL = re.compile(rf"[{_HIRA}]+$")
_KATA_ONLY = re.compile(rf"^[{_KATA}]+$")

#: Gövdede aranan blok türleri; HEADING/CAPTION/TABLE_CELL/INDEX_ENTRY güçlü kaynaktır
_BODY = (BlockKind.PARAGRAPH, BlockKind.LIST_ITEM, BlockKind.FOOTNOTE, BlockKind.VERBAL_EQUATION,
         BlockKind.DRAWING_CALLOUT, BlockKind.IMAGE_LABEL)
_STRONG = {BlockKind.HEADING: "heading", BlockKind.CAPTION: "caption",
           BlockKind.TABLE_CELL: "table", BlockKind.INDEX_ENTRY: "index"}


@dataclass
class CjkConfig:
    min_len: int = 2
    max_len: int = 7
    max_katakana_len: int = 9
    max_strong_len: int = 8
    min_freq_short: int = 3  # 2 harflik gövde adayı
    min_freq_long: int = 2  # ≥ 3 harflik gövde adayı
    covered_ratio: float = 0.8  # daha uzun adayın içinde kalma oranı
    max_candidates: int = 400


@dataclass
class _Cand:
    freq: int = 0
    sources: set[str] = field(default_factory=set)
    first: tuple[int, str] | None = None


def split_cjk_chunks(text: str, lang: str) -> list[str]:
    """Metni işlev karakterleri/edatlarla ve CJK dışı karakterlerle bölüp teknik parçaları verir."""
    stop_words = ZH_STOP_WORDS if lang == "zh" else JA_STOP_WORDS
    stop_chars = ZH_STOP_CHARS if lang == "zh" else JA_STOP_CHARS
    out: list[str] = []
    for run in _RUN_RE.findall(text):
        for w in sorted(stop_words, key=len, reverse=True):
            run = run.replace(w, "|")
        run = re.sub(f"[{re.escape(stop_chars)}]", "|", run)
        out.extend(p for p in run.split("|") if p)
    return out


def _valid(term: str, lang: str, cfg: CjkConfig, *, strong: bool = False) -> bool:
    if term in GENERIC_CJK or not _HAS_CONTENT.match(term[0]):
        return False
    n = len(term)
    limit = cfg.max_strong_len if strong else cfg.max_len
    if _KATA_ONLY.match(term):
        limit = max(limit, cfg.max_katakana_len)
    if not cfg.min_len <= n <= limit:
        return False
    if lang == "ja":
        tail = _HIRA_TAIL.search(term)
        if (tail and len(tail.group(0)) > 2) or len(_HIRA_RE.findall(term)) > 2:
            return False
        if all(_HIRA_RE.match(ch) or ch == "ー" for ch in term):
            return False
    return True


def _ngrams(chunk: str, lang: str, cfg: CjkConfig) -> list[str]:
    out: list[str] = []
    n_chunk = len(chunk)
    top = max(cfg.max_len, cfg.max_katakana_len if _KATA_ONLY.match(chunk) else cfg.max_len)
    for n in range(cfg.min_len, min(n_chunk, top) + 1):
        for i in range(n_chunk - n + 1):
            g = chunk[i:i + n]
            # Hiragana ile biten alt dize (okurigana: 押出し) yalnızca parça sonunda ya da ardından
            # Han/katakana (bileşik: 押出し|加工) geliyorsa anlamlıdır
            if _HIRA_RE.match(g[-1]) and i + n != n_chunk and _HIRA_RE.match(chunk[i + n]):
                continue
            if _valid(g, lang, cfg):
                out.append(g)
    return out


def extract_cjk_candidates(ir: DocumentIR, lang: str | None = None, cfg: CjkConfig | None = None
                           ) -> list[object]:
    """`DocumentIR` → CJK terim adayları (`TermCandidate` listesi, puana göre azalan)."""
    from .extractor import SOURCE_WEIGHT, TermCandidate, TermSource

    cfg = cfg or CjkConfig()
    lang = lang or ir.source_lang
    assert is_cjk_lang(lang)
    freq: Counter[str] = Counter()
    info: dict[str, _Cand] = defaultdict(_Cand)
    for order, b in enumerate(ir.iter_blocks_in_reading_order()):
        text = b.source_text
        if not text.strip():
            continue
        strong = _STRONG.get(b.kind)
        if strong is None and b.kind not in _BODY:
            continue
        for chunk in split_cjk_chunks(text, lang):
            if strong is not None and _valid(chunk, lang, cfg, strong=True):
                c = info[chunk]
                c.sources.add(strong)
                if c.first is None:
                    c.first = (order, b.id)
            for g in _ngrams(chunk, lang, cfg):
                freq[g] += 1
                c = info[g]
                if c.first is None:
                    c.first = (order, b.id)
    # Azami tamlama: aynı sıklıkla daha uzun bir adayın içinde geçen alt dizeyi at
    # Sağa/sola genişleyen adayların toplam sıklığı: 間鍛造 → 冷間鍛造 + 温間鍛造 + 熱間鍛造
    by_prefix: dict[str, int] = defaultdict(int)
    by_suffix: dict[str, int] = defaultdict(int)
    for g, f in freq.items():
        by_prefix[g[:-1]] += f
        by_suffix[g[1:]] += f
    out = []
    for g, c in info.items():
        f = freq.get(g, 0)
        covered = max(by_prefix.get(g, 0), by_suffix.get(g, 0)) >= cfg.covered_ratio * max(f, 1) and f > 0
        need = cfg.min_freq_short if len(g) == 2 else cfg.min_freq_long
        if c.sources:
            if covered and f > 0 and not c.sources & {"index", "heading", "table"}:
                continue
        elif f < need or covered:
            continue
        srcs = sorted(TermSource(s) for s in c.sources) or [TermSource.BODY]
        score = f + sum(SOURCE_WEIGHT[s] for s in srcs) + 0.5 * (len(g) - 2) * (1 if len(g) <= 6 else 0.5)
        out.append(TermCandidate(
            source=g, frequency=f, sources=srcs, variants=[g],
            first_seen_block=c.first[1] if c.first else None, case_sensitive=False,
            score=round(score, 2)))
    out.sort(key=lambda t: (-t.score, t.source))
    return out[: cfg.max_candidates]  # type: ignore[return-value]
