from __future__ import annotations

from datetime import datetime, timezone

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from techbook_tr.schemas import (
    BatchIntegrityError,
    BBox,
    BlockKind,
    DocumentIR,
    DomainProfile,
    FontInfo,
    Glossary,
    GlossaryEntry,
    IssueCode,
    LayoutBlock,
    PageLayout,
    PageQA,
    Placeholder,
    PlaceholderKind,
    QAIssue,
    QAReport,
    ReviewDecision,
    ReviewFile,
    ReviewItem,
    ReviewReason,
    Severity,
    SkipReason,
    TermPolicy,
    TextLine,
    TextSpan,
    TranslationBatch,
    TranslationUnit,
    style_tags_balanced,
)

SHA = "a" * 64
FONT = FontInfo(name="ABCDEF+Times-Roman", size=10, is_serif=True)


def span(text: str, x0: float = 0, **kw: object) -> TextSpan:
    return TextSpan(
        text=text,
        bbox=BBox(x0=x0, y0=0, x1=x0 + 5 * len(text), y1=10),
        font=kw.pop("font", FONT),  # type: ignore[arg-type]
        origin=(x0, 8),
        **kw,  # type: ignore[arg-type]
    )


def line(*spans: TextSpan, y: float = 0) -> TextLine:
    b = spans[0].bbox
    for s in spans[1:]:
        b = b.union(s.bbox)
    return TextLine(bbox=BBox(x0=b.x0, y0=y, x1=b.x1, y1=y + 10), spans=list(spans))


def block(**kw: object) -> LayoutBlock:
    base: dict[str, object] = dict(
        id="p0000-b0001",
        page_index=0,
        kind=BlockKind.PARAGRAPH,
        bbox=BBox(x0=0, y0=0, x1=300, y1=100),
        reading_order=0,
    )
    base.update(kw)
    return LayoutBlock(**base)  # type: ignore[arg-type]


# --- BBox -------------------------------------------------------------------------------


class TestBBox:
    def test_rejects_inverted(self) -> None:
        with pytest.raises(ValidationError):
            BBox(x0=10, y0=0, x1=5, y1=10)

    def test_geometry(self) -> None:
        a = BBox(x0=0, y0=0, x1=10, y1=10)
        b = BBox(x0=5, y0=5, x1=15, y1=15)
        assert a.intersects(b)
        assert a.iou(b) == pytest.approx(25 / 175)
        assert a.union(b).as_tuple() == (0, 0, 15, 15)
        assert not a.intersects(BBox(x0=10, y0=0, x1=20, y1=10))  # kenar teması çakışma değil
        assert a.expand(1).contains(a)

    def test_json_roundtrip(self) -> None:
        a = BBox(x0=1.5, y0=2, x1=3, y1=4.25)
        assert BBox.model_validate_json(a.model_dump_json()) == a


# --- Font / span / block ----------------------------------------------------------------


def test_font_base_name_strips_subset_prefix() -> None:
    assert FONT.base_name == "Times-Roman"
    assert FontInfo(name="Helvetica", size=9).base_name == "Helvetica"
    assert FontInfo(name="MathematicalPiLTStd", size=9, is_math=True).style_family == "math"
    assert FontInfo(name="Courier", size=9, is_monospace=True).style_family == "mono"


def test_block_rejects_translatable_code() -> None:
    with pytest.raises(ValidationError, match="çevrilebilir"):
        block(kind=BlockKind.CODE, translatable=True)


def test_non_translatable_needs_reason() -> None:
    with pytest.raises(ValidationError, match="skip_reason"):
        block(translatable=False)
    b = block(kind=BlockKind.DIAGRAM_LABEL, translatable=False, skip_reason=SkipReason.DIAGRAM_LABEL)
    assert not b.translatable


def test_verbal_equation_is_translatable() -> None:
    b = block(kind=BlockKind.VERBAL_EQUATION)
    assert b.translatable


def test_block_id_must_match_page() -> None:
    with pytest.raises(ValidationError, match="sayfa"):
        block(id="p0003-b0001", page_index=0)


def test_line_bands_inside_bbox() -> None:
    bands = [BBox(x0=0, y0=0, x1=300, y1=12), BBox(x0=0, y0=12, x1=180, y1=24)]
    b = block(line_bands=bands)
    assert b.bands == bands
    with pytest.raises(ValidationError, match="line_band"):
        block(line_bands=[BBox(x0=0, y0=0, x1=400, y1=12)])
    assert block().bands == [block().bbox]


def test_source_text_skips_non_translatable_spans_and_dehyphenates() -> None:
    from techbook_tr.schemas import SpanRole

    page_no = span("12", x0=280, role=SpanRole.PAGE_NUMBER, translatable=False,
                   skip_reason=SkipReason.KIND)
    b = block(lines=[line(span("The arma-"), y=0), line(span("ture turns"), page_no, y=12)])
    assert b.source_text == "The armature turns"


def test_dominant_font() -> None:
    bold = FontInfo(name="Times-Bold", size=10, is_bold=True)
    b = block(lines=[line(span("FIGURE 1-7", font=bold), span(" Shunt motor connection.", x0=60))])
    assert b.dominant_font == FONT


# --- Page / document --------------------------------------------------------------------


def test_page_rejects_duplicate_and_foreign_blocks() -> None:
    with pytest.raises(ValidationError, match="tekrarlanan"):
        PageLayout(index=0, width=612, height=792, blocks=[block(), block()])
    with pytest.raises(ValidationError):
        PageLayout(index=1, width=612, height=792, blocks=[block()])


def test_document_reading_order_and_lookup() -> None:
    p0 = PageLayout(
        index=0, width=612, height=792, columns=2,
        blocks=[block(id="p0000-b0002", reading_order=1), block(id="p0000-b0001", reading_order=0)],
    )
    p1 = PageLayout(index=1, width=612, height=792,
                    blocks=[block(id="p0001-b0001", page_index=1, reading_order=0)])
    doc = DocumentIR(source_path="x.pdf", source_sha256=SHA, page_count=2, pages=[p1, p0])
    assert [b.id for b in doc.iter_blocks_in_reading_order()] == [
        "p0000-b0001", "p0000-b0002", "p0001-b0001"]
    assert doc.block("p0001-b0001").page_index == 1
    again = DocumentIR.model_validate_json(doc.model_dump_json())
    assert again == doc


def test_document_rejects_bad_hash() -> None:
    with pytest.raises(ValidationError):
        DocumentIR(source_path="x.pdf", source_sha256="nothex", page_count=0, pages=[])


# --- Glossary ---------------------------------------------------------------------------


def test_seed_glossary_merge_respects_locked_terms() -> None:
    from techbook_tr.schemas import TermOrigin

    dom = DomainProfile(domain="electrical", rule_profiles=["electrical"])
    book = Glossary(domain=dom, entries=[
        GlossaryEntry(source="armature", target="armatür", policy=TermPolicy.FIXED, locked=True),
        GlossaryEntry(source="brush", target="kömür", policy=TermPolicy.FIXED),
    ])
    seed = Glossary(domain=dom, entries=[
        GlossaryEntry(source="armature", target="endüvi", policy=TermPolicy.FIXED),
        GlossaryEntry(source="brush", target="fırça", policy=TermPolicy.FIXED),
        GlossaryEntry(source="commutator", target="komütatör", policy=TermPolicy.FIXED),
    ])
    merged = book.merge_seed(seed)
    assert merged.lookup("armature").target == "armatür"  # type: ignore[union-attr]
    assert merged.lookup("brush").target == "fırça"  # type: ignore[union-attr]
    assert merged.lookup("commutator").origin is TermOrigin.SEED  # type: ignore[union-attr]


def test_glossary_rules() -> None:
    dom = DomainProfile(domain="electrical machines")
    g = Glossary(domain=dom, entries=[
        GlossaryEntry(source="armature", target="endüvi", policy=TermPolicy.GLOSS_FIRST),
        GlossaryEntry(source="NEMA", policy=TermPolicy.KEEP, case_sensitive=True),
    ])
    assert g.lookup("Armature") is not None
    assert g.lookup("nema") is None
    with pytest.raises(ValidationError, match="target zorunlu"):
        GlossaryEntry(source="torque", policy=TermPolicy.FIXED)
    with pytest.raises(ValidationError, match="KEEP"):
        GlossaryEntry(source="NEMA", target="X", policy=TermPolicy.KEEP)
    with pytest.raises(ValidationError, match="tekrarlanan"):
        Glossary(domain=dom, entries=[
            GlossaryEntry(source="Torque", target="tork", policy=TermPolicy.FIXED),
            GlossaryEntry(source="torque", target="moment", policy=TermPolicy.FIXED),
        ])


# --- Placeholders, units, batches -------------------------------------------------------


def ph(token: str, original: str) -> Placeholder:
    return Placeholder(token=token, kind=PlaceholderKind(token[1:].split("_")[0]), original=original)


def test_placeholder_token_validation() -> None:
    assert ph("<SYM_001>", "×").kind is PlaceholderKind.SYM
    with pytest.raises(ValidationError):
        Placeholder(token="<MATH_1>", kind=PlaceholderKind.MATH, original="x")
    with pytest.raises(ValidationError, match="türü"):
        Placeholder(token="<CODE_001>", kind=PlaceholderKind.MATH, original="x")


def unit(uid: str, masked: str, phs: list[Placeholder] | None = None) -> TranslationUnit:
    return TranslationUnit(id=uid, block_ids=["p0000-b0001"], source_text=masked,
                           masked_text=masked, placeholders=phs or [])


def test_unit_placeholder_consistency() -> None:
    u = unit("u1", "Torque <SYM_001> Force <SYM_002> Radius",
             [ph("<SYM_001>", "="), ph("<SYM_002>", "×")])
    assert u.word_count == 5
    with pytest.raises(ValidationError, match="uyuşmuyor"):
        unit("u2", "Torque <SYM_001> Force", [])
    with pytest.raises(ValidationError, match="dengesiz"):
        unit("u3", "<b>FIGURE 1-7</b> Shunt <i>motor")


@pytest.mark.parametrize(("text", "ok"), [
    ("<b>a</b> <i>b</i>", True), ("<b><i>a</i></b>", True),
    ("<b><i>a</b></i>", False), ("</b>", False), ("<i>", False),
])
def test_style_tags_balanced(text: str, ok: bool) -> None:
    assert style_tags_balanced(text) is ok


def test_batch_tagging_roundtrip() -> None:
    b = TranslationBatch(id="batch-1", units=[unit("u1", "First block."), unit("u2", "Second <b>one</b>.")])
    tagged = b.to_tagged_text()
    assert tagged == "[b001]First block.[/b001]\n[b002]Second <b>one</b>.[/b002]"
    resp = "[b001]Birinci blok.[/b001]\n\n[b002] İkinci <b>blok</b>. [/b002]"
    assert b.parse_tagged_response(resp) == {"u1": "Birinci blok.", "u2": "İkinci <b>blok</b>."}
    assert b.word_count == 4


@pytest.mark.parametrize("resp", [
    "[b001]Bir[/b001]",  # eksik
    "[b001]Bir[/b001][b002]İki[/b002][b003]Üç[/b003]",  # fazla
    "[b001]Bir[/b001][b001]Yine[/b001][b002]İki[/b002]",  # tekrar
])
def test_batch_rejects_broken_tags(resp: str) -> None:
    b = TranslationBatch(id="b", units=[unit("u1", "One"), unit("u2", "Two")])
    with pytest.raises(BatchIntegrityError):
        b.parse_tagged_response(resp)


@given(st.lists(
    st.text(alphabet=st.characters(blacklist_characters="[]<>", blacklist_categories=("Cs",)),
            min_size=1, max_size=80).filter(lambda s: s.strip()),
    min_size=1, max_size=20,
))
def test_batch_roundtrip_property(texts: list[str]) -> None:
    """Etiketleme → (çeviri = kimlik) → ayrıştırma her girdi için birimleri korur."""
    units = [unit(f"u{i}", t) for i, t in enumerate(texts)]
    b = TranslationBatch(id="b", units=units)
    parsed = b.parse_tagged_response(b.to_tagged_text())
    assert parsed == {u.id: u.masked_text.strip() for u in units}


# --- Review & QA ------------------------------------------------------------------------


def test_review_item_decisions() -> None:
    base = dict(unit_id="u1", block_ids=["p0000-b0001"], page_index=0,
                reasons=[ReviewReason.LOW_CONFIDENCE], source_text="armature")
    item = ReviewItem(**base, current_translation="endüvi")  # type: ignore[arg-type]
    assert item.final_text() is None
    item.decision = ReviewDecision.ACCEPT
    assert item.final_text() == "endüvi"
    with pytest.raises(ValidationError, match="edited_translation"):
        ReviewItem(**base, decision=ReviewDecision.EDITED)  # type: ignore[arg-type]
    kept = ReviewItem(**base, decision=ReviewDecision.KEEP_SOURCE)  # type: ignore[arg-type]
    assert kept.final_text() == "armature"

    f = ReviewFile(document_sha256=SHA, created_at=datetime.now(timezone.utc), items=[item, kept])
    again = ReviewFile.model_validate_json(f.model_dump_json())
    assert again == f and again.pending == []


def test_qa_report_totals_and_pass() -> None:
    warn = QAIssue(code=IssueCode.MIN_FONT_REACHED, severity=Severity.WARN, page_index=0, message="x")
    err = QAIssue(code=IssueCode.TOFU_GLYPH, severity=Severity.ERROR, page_index=1, message="ğ")
    ok = QAReport(document_sha256=SHA, pages=[PageQA(page_index=0, issues=[warn])])
    assert ok.passed and ok.totals == {IssueCode.MIN_FONT_REACHED: 1}
    bad = QAReport(document_sha256=SHA, pages=[PageQA(page_index=0, issues=[warn]),
                                                PageQA(page_index=1, issues=[err])])
    assert not bad.passed
    with pytest.raises(ValidationError, match="başka sayfanın"):
        QAReport(document_sha256=SHA, pages=[PageQA(page_index=0, issues=[err])])


def test_extra_fields_forbidden() -> None:
    with pytest.raises(ValidationError):
        BBox(x0=0, y0=0, x1=1, y1=1, z=3)  # type: ignore[call-arg]
