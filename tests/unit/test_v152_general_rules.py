"""v1.5.2 genel sistem kuralları: Symbol→Yunan, kaynak dil sızıntısı, kısaltma tablosu,
kelime kırma, sayfa sınırı tire tamamlama."""

from __future__ import annotations

import asyncio

from techbook_tr.abbreviations import (
    abbreviation_terms,
    mask_abbreviations,
    standalone_translation,
)
from techbook_tr.ingestion.page_stitch import stitch_page_hyphens
from techbook_tr.ingestion.text_utils import decode_symbol_text
from techbook_tr.reconstruction.fit import HARD_BREAK_MIN_PART, Piece, Word, _hard_break
from techbook_tr.schemas import BBox, BlockKind, FontInfo, LayoutBlock, PageLayout, TextLine, TextSpan
from techbook_tr.schemas.glossary import GlossaryEntry, TermPolicy
from techbook_tr.schemas.translation import TranslationUnit
from techbook_tr.translation.validator import sentence_count, source_leak_words


def _unit(text: str) -> TranslationUnit:
    return TranslationUnit(id="p0001-b0001", block_ids=["p0001-b0001"], source_text=text,
                           masked_text=text, placeholders=[], active_terms=[], section_path=[],
                           char_budget=len(text) * 2)


# --- Symbol → Yunan -------------------------------------------------------------------------


def test_symbol_font_latin_codes_become_greek():
    assert decode_symbol_text("MT-Symbol-Italic", "j") == "φ"
    assert decode_symbol_text("ABCDEF+MT-Symbol-Italic", "a g e s t h m") == "α γ ε σ τ η μ"
    assert decode_symbol_text("MT-Symbol", "D") == "Δ"
    assert decode_symbol_text("MT_Symbol", "Ú") == "∫"


def test_symbol_decoding_leaves_other_fonts_and_operators_alone():
    assert decode_symbol_text("Times-Roman", "j a g") == "j a g"
    assert decode_symbol_text("Symbol", "± = Δ −") == "± = Δ −"


# --- kaynak dil sızıntısı -----------------------------------------------------------------


def test_single_word_label_left_untranslated_is_leak():
    assert source_leak_words(_unit("Druckumformen"), "Druckumformen", [], "de") == ["Druckumformen"]


def test_half_translated_label_is_leak():
    assert "bauchen" in source_leak_words(_unit("Knickbauchen"), "Knick bauchen", [], "de") \
        or source_leak_words(_unit("Knick bauchen"), "Knick bauchen", [], "de")


def test_invented_compound_is_leak():
    out = source_leak_words(_unit("Zugdruckumformen"), "Zugdruckumformyformen", [], "de")
    assert out == ["Zugdruckumformyformen"]


def test_echoed_paragraph_is_leak_but_translation_is_not():
    src = "Erhöhung der Werkstückfestigkeit bei mehreren Verfahren des Kaltumformens"
    assert source_leak_words(_unit(src), src, [], "de")
    tr = "Birçok soğuk şekillendirme yönteminde iş parçası dayanımının artırılması"
    assert source_leak_words(_unit(src), tr, [], "de") == []


def test_english_word_left_in_turkish_for_non_english_source():
    assert source_leak_words(_unit("Eisen"), "a-Iron", [], "de") == ["Iron"]
    assert source_leak_words(_unit("Montagefertige Teile"), "montaj-ready parçalar", [], "de") == ["ready"]
    assert source_leak_words(_unit("Eisen"), "a-Iron", [], "en") == []


def test_keep_terms_and_acronyms_are_not_leaks():
    keep = GlossaryEntry(source="Wolfram", policy=TermPolicy.KEEP)
    assert source_leak_words(_unit("Wolfram"), "Wolfram", [keep], "de") == []
    assert source_leak_words(_unit("VDI 5200"), "VDI 5200", [], "de") == []


def test_english_proper_name_label_is_not_leak():
    assert source_leak_words(_unit("Faraday"), "Faraday", [], "en") == []
    assert source_leak_words(_unit("Faraday"), "Faraday", [], "de") == ["Faraday"]


# --- kısaltma tablosu ---------------------------------------------------------------------


def test_standalone_abbreviation_gets_short_turkish():
    assert standalone_translation("bzw.", "de") == "veya"
    assert standalone_translation("z. B.", "de") == "örneğin"
    assert standalone_translation("d. h.", "de") == "yani"
    assert standalone_translation("e.g.", "en") == "örneğin"
    assert standalone_translation("bzw. ein Wert", "de") is None


def test_abbreviation_dots_are_not_sentence_ends():
    t = "Die Werte z. B. für Stahl bzw. Kupfer gelten ca. 20 mm. Danach beginnt es."
    assert sentence_count(t, "de") == 2
    assert sentence_count(t) > 2
    assert "z B" in mask_abbreviations("z. B.", "de")


def test_abbreviation_terms_are_soft_hints():
    terms = abbreviation_terms("de", "vgl. Bild und ggf. usw.")
    keys = {t.source for t in terms}
    assert {"vgl.", "ggf.", "usw."} <= keys
    assert all(not t.locked for t in terms)


# --- kelime kırma ---------------------------------------------------------------------------


class _Face:
    def width(self, text: str, size: float) -> float:
        return len(text) * size * 0.5


def test_hard_break_keeps_three_letters_each_side_with_hyphen():
    faces = {(False, False): _Face()}
    head, tail = _hard_break(Word([Piece("Zugdruckumformen", False, False)]), faces, 10.0, 40.0)
    h = "".join(p.text for p in head)
    t = "".join(p.text for p in tail)
    assert h.endswith("-") and len(h) - 1 >= HARD_BREAK_MIN_PART and len(t) >= HARD_BREAK_MIN_PART
    assert (h[:-1] + t) == "Zugdruckumformen"


def test_hard_break_refuses_to_split_short_word():
    faces = {(False, False): _Face()}
    head, tail = _hard_break(Word([Piece("cismi", False, False)]), faces, 10.0, 12.0)
    assert not head and not tail


# --- sayfa sınırı tire ----------------------------------------------------------------------


def _page(index: int, text: str, order: int = 0) -> PageLayout:
    box = BBox(x0=50, y0=700 if index == 0 else 50, x1=300, y1=720 if index == 0 else 70)
    font = FontInfo(name="Times-Roman", size=10)
    span = TextSpan(text=text, bbox=box, font=font, origin=(box.x0, box.y1))
    blk = LayoutBlock(id=f"p{index:04d}-b0001", page_index=index, kind=BlockKind.PARAGRAPH,
                      bbox=box, lines=[TextLine(bbox=box, spans=[span])], reading_order=order)
    return PageLayout(index=index, width=600, height=800, blocks=[blk])


def test_page_boundary_hyphen_is_completed():
    a, b = _page(0, "Kurze zylindrische Proben werden ton-"), _page(1, "nenförmig, wenn die Reibung")
    assert stitch_page_hyphens([a, b]) == 1
    assert a.blocks[0].source_text.endswith("tonnenförmig,")
    assert b.blocks[0].source_text == "wenn die Reibung"


def test_page_boundary_connector_and_uppercase_are_left_alone():
    a, b = _page(0, "Zug-"), _page(1, "und Druckumformen")
    assert stitch_page_hyphens([a, b]) == 0
    a, b = _page(0, "Ende des Satzes -"), _page(1, "Neuer Absatz")
    assert stitch_page_hyphens([a, b]) == 0


# --- dile özgü tohum terimler, özel adlar, noktasız kısaltma ---------------------------------


def test_english_seed_terms_do_not_apply_to_german_source():
    from techbook_tr.schemas.glossary import Glossary, TermOrigin
    from techbook_tr.translation import FakeTranslator, TranslationEngine

    en = GlossaryEntry(source="die", target="kalıp", policy=TermPolicy.FIXED,
                       origin=TermOrigin.SEED, locked=True)
    de = GlossaryEntry(source="Fließkurve", target="akma eğrisi", policy=TermPolicy.FIXED,
                       origin=TermOrigin.SEED, locked=True, lang="de")
    from techbook_tr.schemas.glossary import DomainProfile

    g = Glossary(domain=DomainProfile(domain="mechanical"), entries=[en, de])
    eng = TranslationEngine(FakeTranslator(), glossary=g, source_lang="de")
    assert eng.matcher is not None
    found = {e.source for e in eng.matcher.find("Die Kurve, die Fließkurve heißt")}
    assert found == {"Fließkurve"}
    eng_en = TranslationEngine(FakeTranslator(), glossary=g, source_lang="en")
    assert "die" in {e.source for e in eng_en.matcher.find("the die is hot")}  # type: ignore[union-attr]


def test_author_surname_after_initials_is_not_a_leak():
    assert source_leak_words(_unit("(nach H.-G. Müller)."), "(nach H.-G. Müller).", [], "de") == []


def test_abbreviation_without_trailing_dot_still_matches():
    assert standalone_translation("bzw", "de") == "veya"


def test_narrow_label_shrinks_to_floor_instead_of_breaking_word():
    from techbook_tr.reconstruction.fit import Fitter
    from techbook_tr.reconstruction.fonts import FontRegistry

    box = BBox(x0=100, y0=100, x1=120, y1=106.5)
    font = FontInfo(name="Times-Roman", size=6.5)
    span = TextSpan(text="Längen", bbox=box, font=font, origin=(100, 105))
    blk = LayoutBlock(id="p0000-b0001", page_index=0, kind=BlockKind.DRAWING_CALLOUT, bbox=box,
                      lines=[TextLine(bbox=box, spans=[span])], reading_order=0)
    wide = BBox(x0=100, y0=100, x1=130, y1=106.5)
    fr = Fitter(FontRegistry.load()).fit(blk, "Uzunluklar", expansion=wide)
    assert [("".join(p.text for p in ln.pieces)) for ln in fr.layout.lines] == ["Uzunluklar"]


def test_engine_translates_standalone_abbreviation_without_llm_and_checkpoints_it():
    from techbook_tr.translation import FakeTranslator, TranslationEngine

    fake = FakeTranslator()
    eng = TranslationEngine(fake, source_lang="de")
    got: list[str] = []
    out = asyncio.run(eng.translate_units([_unit("bzw")], on_batch=lambda bp: got.extend(
        r.unit_id for r in bp.results)))
    assert out.results[0].translation == "veya" and out.results[0].model == "abbrev"
    assert got == ["p0001-b0001"] and not fake.batch_calls


def test_short_label_that_became_a_sentence_is_rejected_as_runaway():
    from techbook_tr.translation.validator import length_issue

    assert length_issue("Hauptgruppe 2", "– daha iyi malzeme kullanımı; modern şekillendirme "
                        "yöntemleri belirli durumlarda montaj hazır parçaların üretimini sağlar",
                        "de") == "long"
    assert length_issue("Hauptgruppe 2", "Ana grup 2", "de") is None


def test_two_word_german_phrase_left_in_turkish_is_leak():
    src = "Zugversuch an unlegierter Einsatzstahl C10E"
    tr = "C10E, unlegierter Einsatzstahl üzerinde çekme deneyi"
    assert {"unlegierter", "Einsatzstahl"} <= set(source_leak_words(_unit(src), tr, [], "de"))
    ok = "alaşımsız sementasyon çeliği C10E üzerinde çekme deneyi"
    assert source_leak_words(_unit(src), ok, [], "de") == []


def test_german_orthography_in_turkish_output_is_leak():
    assert "Kleinschnitt" in source_leak_words(_unit("x"), "Kleinschnitt yöntemi", [], "de")
    assert source_leak_words(_unit("x"), "şekillendirme yöntemi", [], "de") == []


def test_placeholder_salvage_drops_extras_and_restores_missing():
    from techbook_tr.schemas.translation import Placeholder, PlaceholderKind
    from techbook_tr.translation.engine import salvage_placeholders

    u = TranslationUnit(id="p0001-b0001", block_ids=["p0001-b0001"], source_text="a x b",
                        masked_text="a <MATH_001> b", placeholders=[
                            Placeholder(token="<MATH_001>", kind=PlaceholderKind.MATH,
                                        original="x")])
    assert salvage_placeholders("a <MATH_001> b <MATH_002>", u) == "a <MATH_001> b"
    assert salvage_placeholders("a ve b", u) == "a ve b <MATH_001>"


def test_shorten_pass_accepts_validated_shorter_text_and_marks_it():
    from techbook_tr.reconstruction.shorten import SHORT_MARK, shorten_pass
    from techbook_tr.schemas.translation import TranslationResult, TranslationStatus
    from techbook_tr.translation import FakeTranslator
    from techbook_tr.translation.validator import TranslationValidator

    u = _unit("Das ist ein sehr langer Satz mit vielen Worten")
    long = "Bu, çok sayıda kelime içeren oldukça uzun bir cümledir ve gereksiz uzundur"
    r = TranslationResult(unit_id=u.id, masked_translation=long, translation=long, model="m",
                          attempts=1, status=TranslationStatus.OK, placeholder_ok=True,
                          length_ratio=1.0)
    stored = {u.id: r}
    fake = FakeTranslator(repair_fn=lambda unit, prev, fixes: "Bu uzun bir cümledir")
    n = shorten_pass({u.id: u}, stored, translator=fake, validator=TranslationValidator(),
                     terms_for=lambda unit: [], domains=[], source_lang="de")
    assert n == 1 and stored[u.id].translation == "Bu uzun bir cümledir"
    assert stored[u.id].model.endswith(SHORT_MARK)
    assert "at most" in fake.repair_calls[0].fixes[0]


def _bar_pdf(tmp_path):
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=300, height=200)
    page.insert_text((40, 100), "Fuer kleine Werte von", fontsize=10)
    x0 = 40 + pymupdf.get_text_length("Fuer kleine Werte von ", fontsize=10)
    page.insert_text((x0 + 2, 100), "e", fontsize=10)
    page.draw_line((x0, 91), (x0, 102), width=0.4)
    page.draw_line((x0 + 10, 91), (x0 + 10, 102), width=0.4)
    page.insert_text((x0 + 14, 100), "< 0,2 sind beide Kenngroessen gleich gross und kleiner", fontsize=10)
    out = tmp_path / "bars.pdf"
    doc.save(out)
    return out


def test_inline_absolute_value_bars_become_text_and_are_removed_on_render(tmp_path):
    import pymupdf

    from techbook_tr.ingestion.pymupdf_backend import PyMuPDFBackend
    from techbook_tr.reconstruction.redact import remove_inline_bars

    pdf = _bar_pdf(tmp_path)
    ir = PyMuPDFBackend().analyze(pdf)
    page = ir.pages[0]
    assert len(page.inline_bars) == 2
    blk = next(b for b in page.blocks if "|" in b.source_text)
    assert "|e|" in blk.source_text.replace(" ", "")
    with pymupdf.open(pdf) as d:
        assert remove_inline_bars(d[0], page.inline_bars, [blk]) == 2
        assert not [x for x in d[0].get_drawings() if x["rect"].height > 5]
