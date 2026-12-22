"""LayoutBlock → TranslationUnit maskeleme ve çeviri sonrası geri koyma.

Maskeli metin:
- Korunan parçalar `<KIND_NNN>` yer tutucularıyla değişir (NNN birim içinde 001'den başlar).
- Bloğun baskın stilinden farklı kalın/italik span'ler `<b>`/`<i>` ile işaretlenir; böylece
  çeviride vurgu taşınır, reconstruction aynı stili basar.
- Span rolleri önce gelir: satır içi kod → CODE/CMD, altyazı etiketi ('FIGURE 1-7') → REF,
  sözel denklem sembolü → SYM. Kalan düz metinde `patterns.find_all` çalışır.
"""

from __future__ import annotations

import re

from collections.abc import Iterable
from dataclasses import dataclass

from techbook_tr.domains import RuleSet, get_ruleset
from techbook_tr.languages import CJK_LETTER_RE, is_cjk_char
from techbook_tr.schemas import (
    BlockKind,
    DocumentIR,
    FontInfo,
    LayoutBlock,
    Placeholder,
    PlaceholderKind,
    SpanRole,
    TranslationUnit,
)
from techbook_tr.schemas.translation import PLACEHOLDER_RE, STYLE_TAG_RE, style_tags_balanced

from .patterns import Match, classify_code_span, find_all

#: REF yer tutucusu geri konurken İngilizce etiketin Türkçesi (büyük harf biçimi korunur)
REF_LABELS_TR: dict[str, str] = {
    "Figure": "Şekil", "Figures": "Şekil", "Fig.": "Şekil", "Table": "Tablo", "Tables": "Tablo",
    "Listing": "Liste", "Equation": "Denklem", "Eq.": "Denklem", "Example": "Örnek",
    "Section": "Bölüm", "Chapter": "Bölüm", "Unit": "Ünite", "Appendix": "Ek",
    "Abbildung": "Şekil", "Abbildungen": "Şekil", "Abb.": "Şekil", "Bild": "Şekil",
    "Tabelle": "Tablo", "Tabellen": "Tablo", "Gleichung": "Denklem", "Formel": "Formül",
    "Beispiel": "Örnek", "Abschnitt": "Bölüm", "Kapitel": "Bölüm", "Anhang": "Ek",
}


def _tr_upper(s: str) -> str:
    return s.replace("i", "İ").replace("ı", "I").upper()


tr_upper = _tr_upper

#: Büyük harfe çevrilirken dokunulmayan parçalar: yer tutucular, stil ve paket etiketleri
_KEEP_CASE_RE = re.compile(r"<(?:MATH|SYM|CODE|URL|CMD|REF|UNIT|TERM)_\d{3,}>|</?[bi]>|\[/?b\d{3}\]")
#: Kaynak metinde düz yazı olarak geçen, sentetik yer tutucu/paket etiketi biçimli parçalar
_LITERAL_PH_RE = re.compile(r"<(?:MATH|SYM|CODE|URL|CMD|REF|UNIT|TERM)_\d{3,}>|\[/?b\d{3}\]")
_LITERAL_STYLE_RE = re.compile(r"</?[bi]>")


def is_all_caps(masked: str, min_letters: int = 3) -> bool:
    """Yer tutucular/etiketler dışındaki harflerin tamamı büyük mü ('TORQUE OF <UNIT_001>').

    CJK harfinde büyük/küçük ayrımı yoktur: CJK içeren metin ('耐熱合金、MMC材料') kısaltma yüzünden
    tamamen büyük harf sayılmaz.
    """
    if CJK_LETTER_RE.search(_KEEP_CASE_RE.sub(" ", masked)):
        return False
    cased = [c for c in _KEEP_CASE_RE.sub(" ", masked) if c.isupper() or c.islower()]
    return len(cased) >= min_letters and all(c.isupper() for c in cased)


def upper_outside_tokens(masked: str) -> str:
    """Türkçe büyük harf (i→İ, ı→I); yer tutucu ve etiketler olduğu gibi kalır."""
    out, pos = [], 0
    for m in _KEEP_CASE_RE.finditer(masked):
        out += [_tr_upper(masked[pos:m.start()]), m.group(0)]
        pos = m.end()
    out.append(_tr_upper(masked[pos:]))
    return "".join(out)


#: Çince/Japonca referans etiketi → Türkçe
CJK_REF_LABELS_TR: dict[str, str] = {
    "图": "Şekil", "圖": "Şekil", "図": "Şekil", "表": "Tablo", "式": "Denklem",
}
_CJK_NUM = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_FW_TO_ASCII = str.maketrans("０１２３４５６７８９．：－", "0123456789.:-")
_CJK_REF_PARSE = re.compile(r"^(?P<lab>[图圖表図式])\s*(?P<num>.+)$", re.DOTALL)
_CJK_SEC_PARSE = re.compile(r"^第\s*(?P<num>[\d０-９]+|[一二三四五六七八九十百]+)\s*(?P<unit>[章节節])$")


def _cjk_numeral(text: str) -> str:
    """'一'→1, '十'→10, '十二'→12, '二十三'→23 (yoksa metni olduğu gibi döndürür)."""
    if not text or any(c not in "一二三四五六七八九十百" for c in text):
        return text
    total, cur = 0, 0
    for c in text:
        if c == "百":
            total += (cur or 1) * 100
            cur = 0
        elif c == "十":
            total += (cur or 1) * 10
            cur = 0
        else:
            cur = _CJK_NUM[c]
    return str(total + cur)


def translate_cjk_ref(original: str) -> str | None:
    """'图 2-3' → 'Şekil 2-3', '表１' → 'Tablo 1', '図４' → 'Şekil 4', '第3章' → 'Bölüm 3',
    '式(1-2)' → 'Denklem (1-2)'. CJK referansı değilse None."""
    text = original.strip().translate(_FW_TO_ASCII)
    if m := _CJK_SEC_PARSE.match(text):
        label = "Bölüm" if m.group("unit") == "章" else "Kısım"
        return f"{label} {_cjk_numeral(m.group('num'))}"
    m = _CJK_REF_PARSE.match(text)
    if not m:
        return None
    num = re.sub(r"\s+", "", m.group("num").replace("（", "(").replace("）", ")"))
    return f"{CJK_REF_LABELS_TR[m.group('lab')]} {num}"


def translate_ref(original: str, labels: dict[str, str] = REF_LABELS_TR) -> str:
    """'FIGURE 1-7' → 'ŞEKİL 1-7', 'Table 3' → 'Tablo 3', '图2.1' → 'Şekil 2.1'.

    Bilinmeyen etiket olduğu gibi kalır.
    """
    if original[:1] in "图圖表図式第" and (cjk := translate_cjk_ref(original)) is not None:
        return cjk
    parts = re.split(r"\s+", original.strip(), maxsplit=1)
    if len(parts) < 2:
        return original
    word, rest = parts
    lookup = {k.upper(): v for k, v in labels.items()}
    tr = labels.get(word) or labels.get(word.capitalize())
    if tr is None and word.isupper():
        base = lookup.get(word)
        tr = _tr_upper(base) if base else None
    elif tr is not None and word.isupper():
        tr = _tr_upper(tr)
    return f"{tr} {rest}" if tr else original


@dataclass
class _Char:
    ch: str
    bold: bool = False
    italic: bool = False
    font: FontInfo | None = None
    forced: PlaceholderKind | None = None  # span rolünden gelen koruma
    group: int = -1  # aynı span'den gelen zorunlu koruma grubu


def _block_chars(block: LayoutBlock) -> list[_Char]:
    """Bloğun çevrilebilir metnini karakter + stil dizisi olarak kurar (satırlar birleştirilerek).

    Birleştirme kuralları `LayoutBlock.source_text` ile aynıdır (tire kırma, sayı aralığı).
    """
    dom = block.dominant_font
    lines: list[list[_Char]] = []
    group = 0
    for ln in block.lines:
        chars: list[_Char] = []
        for sp in ln.spans:
            if not sp.translatable and sp.role not in (SpanRole.MATH_SYMBOL, SpanRole.INLINE_CODE):
                continue
            bold = sp.font.is_bold and not (dom is not None and dom.is_bold)
            italic = sp.font.is_italic and not (dom is not None and dom.is_italic)
            forced: PlaceholderKind | None = None
            if sp.role is SpanRole.INLINE_CODE:
                forced = classify_code_span(sp.text)
            elif sp.role is SpanRole.CAPTION_LABEL:
                forced = PlaceholderKind.REF
            elif sp.role is SpanRole.MATH_SYMBOL:
                forced = PlaceholderKind.SYM if len(sp.text.strip()) <= 2 else PlaceholderKind.MATH
            group += 1
            for ch in sp.text:
                chars.append(_Char(ch, bold, italic, sp.font, forced, group if forced else -1))
        # Satır başı/sonu boşlukları
        while chars and chars[0].ch.isspace():
            chars.pop(0)
        while chars and chars[-1].ch.isspace():
            chars.pop()
        if chars:
            lines.append(chars)
    out: list[_Char] = []
    keep_hyphen = block.kind is BlockKind.INDEX_ENTRY
    for chars in lines:
        if not out:
            out = chars
            continue
        prev = "".join(c.ch for c in out[-2:])
        nxt = chars[0].ch
        if len(prev) == 2 and prev[1] == "-" and prev[0].isalpha() and not keep_hyphen:
            out.pop()  # satır sonu tirelemesi
            out += chars
        elif len(prev) == 2 and prev[1] in "-–" and (prev[0].isalpha() or prev[0].isdigit()) and (
            keep_hyphen or (prev[0].isdigit() and nxt.isdigit())
        ):
            out += chars
        elif is_cjk_char(out[-1].ch) and is_cjk_char(nxt):
            out += chars  # CJK satır sonunda boşluk yok: "材料" + "表面" → "材料表面"
        else:
            fill = out[-1]
            out.append(_Char(" ", fill.bold and chars[0].bold, fill.italic and chars[0].italic, fill.font))
            out += chars
    return out


def _token(kind: PlaceholderKind, n: int) -> str:
    return f"<{kind.value}_{n:03d}>"


def mask_text(text: str, rules: RuleSet | None = None, *, verbal_equation: bool = False,
              unit_id: str = "u") -> TranslationUnit:
    """Stilsiz düz metni maskeler (doğrusal denklem metni, testler, glossary örnekleri)."""
    rules = rules or get_ruleset()
    return _build_unit(unit_id, [unit_id], text, [_Char(c) for c in text], rules, verbal_equation)


#: Kanji/katakana sözcüğün hemen ardından gelen parantez içi hiragana okunuşu: "偏心軸（へんしんじく）"
_KANA_READING_RE = re.compile(r"(?<=[\u4e00-\u9fff\u30a0-\u30ff々])[（(][\u3041-\u309f\u30fc・\s]{2,30}[）)]")


def strip_kana_readings(chars: list[_Char]) -> list[_Char]:
    """Dizin/sözlük sayfalarındaki hiragana okunuşlarını çeviriden önce atar.

    Okunuş çeviri değil telaffuz bilgisidir; 8B model bunu çıktıda bırakıp "yabancı yazı" hatası
    üretiyor. Kaynak metin (`source_text`) olduğu gibi kalır, yalnızca modele giden metin temizlenir.
    """
    plain = "".join(c.ch for c in chars)
    if "（" not in plain and "(" not in plain:
        return chars
    drop = [False] * len(chars)
    hit = False
    for m in _KANA_READING_RE.finditer(plain):
        hit = True
        for k in range(m.start(), m.end()):
            drop[k] = True
    return [c for c, d in zip(chars, drop, strict=True) if not d] if hit else chars


def mask_block(block: LayoutBlock, rules: RuleSet | None = None, *,
               counters: dict[PlaceholderKind, int] | None = None) -> TranslationUnit | None:
    """Çevrilebilir bloğu maskeler; çevrilmeyecek bloklar için None.

    `counters`: verilirse yer tutucu numaraları belge boyunca benzersiz olur (paketteki birimlerin
    `<REF_001>` token'larını birbirine karıştırmaması için); verilmezse birim başına 001'den başlar.
    """
    if not block.translatable:
        return None
    rules = rules or get_ruleset()
    verbal = block.kind is BlockKind.VERBAL_EQUATION
    if block.linear_text is not None:
        chars = [_Char(c) for c in block.linear_text]
    else:
        chars = _block_chars(block)
    chars = strip_kana_readings(chars)
    if not "".join(c.ch for c in chars).strip():
        return None
    unit = _build_unit(block.id, [block.id], block.source_text, chars, rules, verbal,
                       escape_style_tags=True, counters=counters)
    if block.table_cell is not None:  # aynı tablonun hücreleri aynı pakette çevrilir
        unit = unit.model_copy(update={"group_id": block.table_cell.table_id})
    elif block.image_label is not None:  # aynı görselin etiketleri aynı pakette çevrilir
        unit = unit.model_copy(update={"group_id": f"p{block.page_index:04d}-{block.image_label.region_key}"})
    return unit


def is_figure_group(group_id: str | None) -> bool:
    """Grup bir şekil/görsel etiket grubu mu (tablo hücresi/tablo kırpığı değil)."""
    if not group_id:
        return False
    return "-img" in group_id or "-reg-figure-" in group_id or "-reg-image-" in group_id


def _build_unit(uid: str, block_ids: list[str], source: str, chars: list[_Char], rules: RuleSet,
                verbal: bool, *, escape_style_tags: bool = False,
                counters: dict[PlaceholderKind, int] | None = None) -> TranslationUnit:
    plain = "".join(c.ch for c in chars)
    # 1) Span rolünden gelen zorunlu korumalar (bitişik aynı grup tek parça)
    regions: list[Match] = []
    i = 0
    while i < len(chars):
        c = chars[i]
        if c.forced is None:
            i += 1
            continue
        j = i
        while j < len(chars) and chars[j].group == c.group:
            j += 1
        seg = plain[i:j]
        lead = len(seg) - len(seg.lstrip())
        core = seg.strip()
        if core:
            regions.append(Match(i + lead, i + lead + len(core), c.forced, core))
        i = j
    # 1b) Düz metindeki yer tutucu/paket etiketi biçimli parçalar (ve gerçek PDF / dengesiz <b>, <i>)
    for lm in _LITERAL_PH_RE.finditer(plain):
        if all(lm.end() <= r.start or lm.start() >= r.end for r in regions):
            regions.append(Match(lm.start(), lm.end(), PlaceholderKind.CODE, lm.group(0)))
    if escape_style_tags or not style_tags_balanced(plain):
        for lm in _LITERAL_STYLE_RE.finditer(plain):
            if all(lm.end() <= r.start or lm.start() >= r.end for r in regions):
                regions.append(Match(lm.start(), lm.end(), PlaceholderKind.CODE, lm.group(0)))
    # 2) Desen tespiti (zorunlu bölgelerle çakışanlar atılır)
    for m in find_all(plain, rules, verbal_equation=verbal):
        if all(m.end <= r.start or m.start >= r.end for r in regions):
            regions.append(m)
    regions.sort()

    placeholders: list[Placeholder] = []
    if counters is None:
        counters = {}
    out: list[str] = []
    style = (False, False)

    def set_style(new: tuple[bool, bool]) -> None:
        nonlocal style
        if new == style:
            return
        # Her değişimde açık etiketleri kapat (i, b) ve yenilerini aç (b, i): iç içe geçme dengeli
        if style[1]:
            out.append("</i>")
        if style[0]:
            out.append("</b>")
        if new[0]:
            out.append("<b>")
        if new[1]:
            out.append("<i>")
        style = new

    pos = 0
    for r in [*regions, None]:
        end = r.start if r is not None else len(chars)
        for k in range(pos, end):
            c = chars[k]
            if c.ch.isspace() or not c.ch.isalnum():
                # Boşluk/noktalama/madde işareti tek başına stil almaz: yalnızca iki yanındaki
                # harf/rakam aynı stildeyse o stilde kalır ('<b>•</b>', '<i>,</i>' gürültüsü olmaz)
                nxt = next((chars[t] for t in range(k + 1, end) if chars[t].ch.isalnum()), None)
                if nxt is None or (nxt.bold, nxt.italic) != style:
                    set_style((False, False))
            else:
                set_style((c.bold, c.italic))
            out.append(c.ch)
        if r is None:
            break
        first = chars[r.start]
        set_style((first.bold, first.italic) if not first.ch.isspace() else style)
        n = counters.get(r.kind, 0) + 1
        counters[r.kind] = n
        tok = _token(r.kind, n)
        placeholders.append(Placeholder(token=tok, kind=r.kind, original=r.text, span_font=first.font))
        out.append(tok)
        pos = r.end
    set_style((False, False))
    masked = re.sub(r"<(b|i)></\1>", "", "".join(out))
    return TranslationUnit(id=uid, block_ids=block_ids, source_text=source, masked_text=masked,
                           placeholders=placeholders)


def mask_document(ir: DocumentIR, rules: RuleSet | None = None, *,
                  unique_tokens: bool = True) -> list[TranslationUnit]:
    """Belgedeki çevrilebilir blokları maskeler.

    `unique_tokens=True` (varsayılan): token numaraları belge boyunca benzersiz (`<REF_017>`).
    Aynı pakette birden çok birimde `<REF_001>` bulunması 8B modelde token sızıntısına yol açıyordu.
    """
    rules = rules or get_ruleset()
    units = []
    counters: dict[PlaceholderKind, int] | None = {} if unique_tokens else None
    for b in ir.iter_blocks_in_reading_order():
        u = mask_block(b, rules, counters=counters)
        if u is not None:
            units.append(u)
    return units


def unmask(masked_translation: str, placeholders: Iterable[Placeholder], *,
           translate_refs: bool = True, keep_style_tags: bool = True) -> str:
    """Yer tutucuları orijinal metinle değiştirir. REF etiketleri Türkçeye çevrilir.

    Bilinmeyen/eksik yer tutucu `KeyError` fırlatır; önce `IntegrityValidator` çalıştırılmalı.
    """
    table = {p.token: p for p in placeholders}

    def repl(m: re.Match[str]) -> str:
        p = table[m.group(0)]
        if p.kind is PlaceholderKind.REF and translate_refs:
            return translate_ref(p.original)
        return p.original

    # Stil etiketleri yer tutucular açılmadan önce silinir: korunan kodun içindeki <b> kalmalı
    src = masked_translation if keep_style_tags else STYLE_TAG_RE.sub("", masked_translation)
    return PLACEHOLDER_RE.sub(repl, src)


__all__ = ["CJK_REF_LABELS_TR", "REF_LABELS_TR", "is_all_caps", "mask_block", "mask_document", "mask_text", "tr_upper",
           "translate_cjk_ref", "translate_ref", "unmask", "upper_outside_tokens"]
