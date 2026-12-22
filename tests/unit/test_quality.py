"""v1.4.0 kalite kapısı: skor, hakem, DeepL (sahte aktarım), ikinci kontrol, vitrin hedefleri."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr

from techbook_tr.config import DeepLSettings, QualitySettings, Settings
from techbook_tr.quality import (DeepLClient, FakeJudge, QualityState, run_second_pass,
                                 showcase_targets)
from techbook_tr.quality.deepl import QuotaExceeded, from_xml, to_xml
from techbook_tr.quality.judge import parse_verdicts
from techbook_tr.quality.scoring import score_unit
from techbook_tr.reconstruction import translate_pdf
from techbook_tr.schemas.quality import quality_band
from techbook_tr.schemas.review import ReviewDecision, ReviewFile, ReviewItem, ReviewReason
from techbook_tr.schemas.translation import (Placeholder, PlaceholderKind, TranslationResult,
                                             TranslationStatus, TranslationUnit)
from techbook_tr.translation import FakeTranslator
from techbook_tr.translation.validator import TranslationValidator
from tests.fixtures.sample_book import SampleManifest

SHA = "0" * 64
KEY = "test-anahtar:fx"


def _unit(i: int, text: str = "The motor draws 12.5 amps at rated load.", page: int = 1,
          section: str | None = None) -> TranslationUnit:
    bid = f"p{page:04d}-b{i:04d}"
    return TranslationUnit(id=bid, block_ids=[bid], source_text=text, masked_text=text,
                           section_path=[section] if section else [])


def _res(u: TranslationUnit, text: str, status: TranslationStatus = TranslationStatus.OK
         ) -> TranslationResult:
    return TranslationResult(unit_id=u.id, masked_translation=text, translation=text, model="m",
                             attempts=1, status=status, placeholder_ok=True, length_ratio=1.0)


def _item(u: TranslationUnit, current: str | None, reasons: list[ReviewReason]) -> ReviewItem:
    return ReviewItem(unit_id=u.id, block_ids=u.block_ids, page_index=1, reasons=reasons,
                      source_text=u.source_text, current_translation=current)


# ---------------------------------------------------------------- ölçek ve ağırlıklar


def test_scale_boundaries() -> None:
    assert [quality_band(s) for s in (100, 95, 94.9, 90, 89.9, 80, 79.9)] == [
        "Mükemmel", "Mükemmel", "İyi", "İyi", "Orta", "Orta", "Yetersiz"]


def test_unit_score_weights_and_failed_cap() -> None:
    q, v = QualitySettings(), TranslationValidator()
    u = _unit(1)
    ok = score_unit(u, _res(u, "Motor nominal yükte 12.5 amper çeker."),
                    v.check(u, "Motor nominal yükte 12.5 amper çeker."), q)
    assert ok.total == 100
    bad_text = "Motor nominal yükte amper çeker."  # 12.5 kayıp → bütünlük 40
    bad = score_unit(u, _res(u, bad_text), v.check(u, bad_text), q)
    assert bad.integrity == 40 and bad.total == pytest.approx(100 - 30 * 0.6 / 0.85, abs=0.01)
    failed = score_unit(u, _res(u, "x", TranslationStatus.FAILED), v.check(u, "x"), q)
    assert failed.total <= 40
    judged = score_unit(u, _res(u, "iyi"), None, q, judge=50)
    assert judged.total == pytest.approx((85 * 100 + 15 * 50) / 100, abs=0.01)


# ---------------------------------------------------------------- vitrin hedefleri


def test_showcase_targets_cover_first_pages_and_section_starts() -> None:
    units = [_unit(1, page=p, section="Bölüm A") for p in (0, 1, 2, 3)]
    units += [_unit(3, page=p, section="Bölüm C") for p in (12, 13, 14, 15)]
    units += [_unit(2, page=p, section="Bölüm B") for p in (20, 21, 22, 23)]
    t = showcase_targets(units, list(range(30)), QualitySettings())
    assert all(t[p] == 98 for p in range(0, 11))  # kapak + ilk 10 sayfa
    assert t[12] == 95 and t[13] == 95 and t[14] == 95 and 15 not in t  # bölüm başı 3 sayfa
    assert t[20] == 95 and t[21] == 95 and t[22] == 95 and 23 not in t


# ---------------------------------------------------------------- DeepL


def test_xml_roundtrip_protects_placeholders_and_escapes() -> None:
    masked = "Set <REF_001> to A&B <b>fast</b> when x<5 with <UNIT_002>."
    xml = to_xml(masked)
    assert "<x>REF_001</x>" in xml and "&amp;" in xml and "&lt;5" in xml and "<b>fast</b>" in xml
    assert from_xml(xml) == masked
    assert from_xml("a <x> UNIT_002 </x> b") == "a <UNIT_002> b"


def _mock(count: int = 0, limit: int = 500_000, seen: list[dict] | None = None,
          status: int = 200) -> httpx.MockTransport:
    def handler(req: httpx.Request) -> httpx.Response:
        assert req.headers["Authorization"] == f"DeepL-Auth-Key {KEY}"
        assert req.url.host == "api-free.deepl.com"  # :fx anahtarı → ücretsiz sunucu
        if req.url.path == "/v2/usage":
            return httpx.Response(200, json={"character_count": count, "character_limit": limit})
        body = json.loads(req.content)
        if seen is not None:
            seen.append(body)
        if status != 200:
            return httpx.Response(status, json={})
        return httpx.Response(200, json={"translations": [
            {"text": "TR: " + t} for t in body["text"]]})
    return httpx.MockTransport(handler)


def _client(**kw: object) -> DeepLClient:
    return DeepLClient(DeepLSettings(api_key=SecretStr(KEY)), transport=_mock(**kw),  # type: ignore[arg-type]
                       sleep=lambda _s: None)


def test_deepl_disabled_without_key() -> None:
    c = DeepLClient(DeepLSettings())
    assert not c.enabled and not DeepLSettings().active


def test_deepl_request_shape_and_usage() -> None:
    seen: list[dict] = []
    c = _client(seen=seen)
    out = c.translate_masked(["Check <REF_001> now"], "ja")
    assert out == ["TR: Check <REF_001> now"]
    b = seen[0]
    assert b["target_lang"] == "TR" and b["source_lang"] == "JA"
    assert b["tag_handling"] == "xml" and b["ignore_tags"] == ["x"]
    assert b["text"] == ["Check <x>REF_001</x> now"]
    u = c.usage_report()
    assert u.units_translated == 1 and u.chars_used_run > 0 and u.character_limit == 500_000


def test_deepl_stops_when_quota_below_threshold() -> None:
    c = _client(count=460_000, limit=500_000)  # kalan %8 < %10
    with pytest.raises(QuotaExceeded):
        c.translate_masked(["Hello"])
    assert not c.enabled and "kota" in (c.disabled_reason or "")


def test_deepl_456_disables() -> None:
    c = _client(status=456)
    with pytest.raises(QuotaExceeded):
        c.translate_masked(["Hello"])
    assert not c.enabled


def test_api_key_never_in_settings_repr_or_dump() -> None:
    s = Settings(deepl={"api_key": KEY})
    assert KEY not in repr(s) and KEY not in str(s.deepl)
    assert KEY not in s.model_dump_json()


# ---------------------------------------------------------------- hakem


def test_parse_verdicts() -> None:
    tags = {"b001": "u1", "b002": "u2", "b003": "u3"}
    out = parse_verdicts("[b001] 93 | akıcı\n[b002] 250\n[b003]: 70 - zayıf", tags)
    assert out["u1"].score == 93 and out["u1"].note == "akıcı"
    assert "u2" not in out and out["u3"].score == 70


# ---------------------------------------------------------------- ikinci kontrol


def _setup(n_text: str = "Motor yükte amper çeker."):
    u = _unit(1)
    stored = {u.id: _res(u, n_text, TranslationStatus.FAILED)}
    item = _item(u, n_text, [ReviewReason.LENGTH])
    review = ReviewFile(document_sha256=SHA, created_at="2026-01-01T00:00:00Z", items=[item])
    return u, stored, review


def _run(u, stored, review, tmp_path, *, judge=None, deepl=None):
    return run_second_pass(units={u.id: u}, stored=stored, review=review,
                           validator=TranslationValidator(), terms_for=lambda _u: [],
                           settings=QualitySettings(), judge=judge, deepl=deepl,
                           state=QualityState(tmp_path / "qs.json"))


def test_soft_item_auto_accepted_when_judge_is_high(tmp_path: Path) -> None:
    u, stored, review = _setup()
    r = _run(u, stored, review, tmp_path, judge=FakeJudge(lambda _p: 92))
    it = r.review.items[0]
    assert it.decision is ReviewDecision.AUTO_ACCEPT and it.quality_score == 92
    assert r.auto_accepted == 1 and not r.review.pending


def test_soft_item_stays_pending_when_judge_is_low_or_missing(tmp_path: Path) -> None:
    u, stored, review = _setup()
    low = _run(u, stored, review, tmp_path, judge=FakeJudge(lambda _p: 60))
    assert low.review.pending and low.review.items[0].quality_score == 60
    (tmp_path / "x").mkdir()
    none = _run(u, stored, review, tmp_path / "x", judge=None)
    assert none.review.pending


@pytest.mark.parametrize("reason", [ReviewReason.PLACEHOLDER, ReviewReason.MISSING_NUMBER,
                                    ReviewReason.FOREIGN_SCRIPT])
def test_hard_reason_is_never_judge_accepted(tmp_path: Path, reason: ReviewReason) -> None:
    u, stored, _ = _setup()
    review = ReviewFile(document_sha256=SHA, created_at="2026-01-01T00:00:00Z",
                        items=[_item(u, "Motor çeker.", [reason])])
    r = _run(u, stored, review, tmp_path, judge=FakeJudge(lambda _p: 100))
    assert r.review.pending and r.auto_accepted == 0


def test_deepl_resolves_pending_item_and_is_not_repeated(tmp_path: Path) -> None:
    u, stored, _ = _setup()
    review = ReviewFile(document_sha256=SHA, created_at="2026-01-01T00:00:00Z",
                        items=[_item(u, "x", [ReviewReason.PLACEHOLDER])])
    seen: list[dict] = []
    deepl = _client(seen=seen)
    r = _run(u, stored, review, tmp_path, judge=FakeJudge(lambda _p: 90), deepl=deepl)
    assert r.review.items[0].decision is ReviewDecision.AUTO_ACCEPT
    assert "DeepL" in (r.review.items[0].judge_note or "")
    assert stored[u.id].model == "deepl" and r.stored_changed and r.deepl.units_translated == 1
    # ikinci çalıştırma: aynı birim için DeepL yeniden çağrılmaz
    u2, stored2, review2 = _setup()
    review2 = ReviewFile(document_sha256=SHA, created_at="2026-01-01T00:00:00Z",
                         items=[_item(u2, "x", [ReviewReason.PLACEHOLDER])])
    _run(u2, stored2, review2, tmp_path, judge=FakeJudge(lambda _p: 10), deepl=deepl)
    assert len(seen) == 1


def test_deepl_output_must_pass_validator(tmp_path: Path) -> None:
    u = _unit(1, "Set value to 192 volts.")
    stored = {u.id: _res(u, "x", TranslationStatus.FAILED)}
    review = ReviewFile(document_sha256=SHA, created_at="2026-01-01T00:00:00Z",
                        items=[_item(u, "x", [ReviewReason.MISSING_NUMBER])])

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v2/usage":
            return httpx.Response(200, json={"character_count": 0, "character_limit": 500000})
        return httpx.Response(200, json={"translations": [{"text": "Değer ayarlayın."}]})
    deepl = DeepLClient(DeepLSettings(api_key=SecretStr(KEY)), transport=httpx.MockTransport(handler))
    r = _run(u, stored, review, tmp_path, judge=FakeJudge(lambda _p: 100), deepl=deepl)
    assert r.review.pending and stored[u.id].model == "m"  # 192 kaybı: DeepL çıktısı reddedildi


def test_call_errors_are_not_sent_to_deepl(tmp_path: Path) -> None:
    u = _unit(1)
    stored = {u.id: _res(u, u.source_text, TranslationStatus.FAILED)}
    review = ReviewFile(document_sha256=SHA, created_at="2026-01-01T00:00:00Z",
                        items=[_item(u, None, [ReviewReason.CALL_ERROR])])
    seen: list[dict] = []
    r = _run(u, stored, review, tmp_path, judge=FakeJudge(), deepl=_client(seen=seen))
    assert not seen and r.review.pending


def test_low_judge_unit_outside_review_gets_deepl_only_when_clearly_better(tmp_path: Path) -> None:
    u = _unit(1)
    stored = {u.id: _res(u, "Motor çalışır 12.5 amper kötü çeviri.", TranslationStatus.REPAIRED)}
    review = ReviewFile(document_sha256=SHA, created_at="2026-01-01T00:00:00Z", items=[])
    calls = {"n": 0}

    def judge_fn(p) -> float:
        calls["n"] += 1
        return 50 if "kötü" in p.translation else 95
    r = _run(u, stored, review, tmp_path, judge=FakeJudge(judge_fn), deepl=_client())
    assert stored[u.id].model == "deepl" and r.judge[u.id][0] == 95


# ---------------------------------------------------------------- boru hattı


def test_pipeline_quality_report_and_second_pass(sample_book: SampleManifest, tmp_path: Path) -> None:
    wd = tmp_path / "w"
    bad = FakeTranslator(fn=lambda u: "x", repair_fn=lambda u, p, f: "x")
    settings = Settings(layout={"domains": ["electrical"]}, deepl={"api_key": KEY})
    deepl = _client()
    s = translate_pdf(sample_book.path, None, translator=bad, domains=["electrical"], glossary=None,
                      work_dir=wd, settings=settings, judge=FakeJudge(lambda _p: 95), deepl=deepl)
    assert s.quality is not None and (wd / "quality.json").exists()
    assert s.quality.deepl.units_translated > 0 and s.quality.auto_accepted > 0
    assert s.failed == 0  # DeepL ile çözülenler incelemeden düştü
    assert s.quality.pages and s.qa.quality is not None
    assert "Kalite skoru" in (wd / "qa_report.html").read_text(encoding="utf-8")
    rev = json.loads((wd / "needs_review.json").read_text(encoding="utf-8"))
    assert any(i["decision"] == "auto_accept" for i in rev["items"])


def test_pipeline_below_threshold_is_warned_not_blocked(sample_book: SampleManifest,
                                                        tmp_path: Path) -> None:
    bad = FakeTranslator(fn=lambda u: "x", repair_fn=lambda u, p, f: "x")
    s = translate_pdf(sample_book.path, None, translator=bad, domains=["electrical"], glossary=None,
                      work_dir=tmp_path / "w")
    assert s.out.exists() and s.quality is not None
    assert not s.quality.passed and s.quality.warnings
    assert s.quality.band in ("Yetersiz", "Orta", "İyi")
    assert any("Vitrin" in w or "Belge skoru" in w for w in s.quality.warnings)


def test_pipeline_clean_run_passes_and_showcase_pages_in_qa(sample_book: SampleManifest,
                                                            tmp_path: Path) -> None:
    s = translate_pdf(sample_book.path, None, translator=FakeTranslator(), domains=["electrical"],
                      glossary=None, work_dir=tmp_path / "w")
    assert s.quality is not None and s.quality.score >= 90
    shown = {p.page_index for p in s.qa.pages if p.preview_png}
    assert 0 in shown  # kapak her zaman görsel raporda
    assert any("Kapak" in n for n in s.quality.notes)


def test_quality_can_be_disabled(sample_book: SampleManifest, tmp_path: Path) -> None:
    settings = Settings(layout={"domains": ["electrical"]}, quality={"enabled": False})
    s = translate_pdf(sample_book.path, None, translator=FakeTranslator(), domains=["electrical"],
                      glossary=None, work_dir=tmp_path / "w", settings=settings)
    assert s.quality is None


def test_placeholder_dataclass_import_is_used() -> None:
    assert Placeholder and PlaceholderKind  # içe aktarma bütünlüğü


# ---------------------------------------------------------------- deepl-test ve Almanca (v1.5.0)


def test_deepl_test_command_without_key(monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    from techbook_tr.cli import app

    monkeypatch.delenv("TECHBOOK_DEEPL__API_KEY", raising=False)
    r = CliRunner().invoke(app, ["deepl-test"])
    assert r.exit_code == 1


def test_german_language_support() -> None:
    from techbook_tr.languages import (SOURCE_LANGS, detect_script_lang, is_cjk_lang,
                                       source_lang_name)

    assert "de" in SOURCE_LANGS and source_lang_name("de") == "German" and not is_cjk_lang("de")
    de = ("Der Motor wird mit einer Spannung von 24 V betrieben und die Drehzahl ist nicht "
          "konstant, wenn die Last sich ändert. Das Drehmoment wird durch den Strom bestimmt, "
          "der in die Wicklung fließt, und von der Temperatur beeinflusst.")
    en = ("The motor is operated with a voltage of 24 V and the speed is not constant when the "
          "load changes. The torque is determined by the current that flows in the winding.")
    assert detect_script_lang(de) == "de" and detect_script_lang(en) == "en"
    assert detect_script_lang("") == "en"


def test_german_reference_labels_are_protected_and_translated() -> None:
    from techbook_tr.protection.masker import translate_ref
    from techbook_tr.protection.patterns import REF_RE

    for src, tr in [("Abbildung 3-2", "Şekil 3-2"), ("Tabelle 4", "Tablo 4"),
                    ("ABBILDUNG 3-2", "ŞEKİL 3-2"), ("Abb. 5", "Şekil 5")]:
        assert REF_RE.fullmatch(src), src
        assert translate_ref(src) == tr
    assert REF_RE.search("siehe Anhang B")
    assert DeepLClient  # içe aktarma
    assert from_xml(to_xml("Wert <REF_001>")) == "Wert <REF_001>"


def test_deepl_german_source_code() -> None:
    seen: list[dict] = []
    _client(seen=seen).translate_masked(["Der Motor"], "de")
    assert seen[0]["source_lang"] == "DE"


def test_info_min_font_notes_barely_reduce_page_score() -> None:
    from techbook_tr.quality.scoring import _layout_penalty
    from techbook_tr.schemas.qa import IssueCode, PageQA, QAIssue, QAReport, Severity

    info = [QAIssue(code=IssueCode.MIN_FONT_REACHED, severity=Severity.INFO, page_index=0,
                    block_id=f"b{i}", message="x") for i in range(30)]
    qa = QAReport(document_sha256=SHA, pages=[PageQA(page_index=0, issues=info)])
    assert _layout_penalty(qa, 0, showcase=True) <= 3.0  # bilgi notları sayfa başına en çok 3 puan
    err = [QAIssue(code=IssueCode.OVERLAP, severity=Severity.ERROR, page_index=0, message="x")
           for _ in range(10)]
    qa2 = QAReport(document_sha256=SHA, pages=[PageQA(page_index=0, issues=err)])
    assert _layout_penalty(qa2, 0, showcase=False) == 30  # tavan


def test_judge_drops_low_score_with_positive_note():
    from techbook_tr.quality.judge import parse_verdicts
    tags = {"b001": "u1", "b002": "u2", "b003": "u3", "b004": "u4"}
    text = (
        "[b001]: 40 | Doğru terimler ve akıcı Türkçe teknik metin.\n"
        "[b002]: 40 | Anlam yanlış, terimler eksik.\n"
        "[b003]: 96 | \"üzerinde\" yerine \"üzerinde\" kullanılmalı.\n"
        "[b004]: 90 | Doğru ve akıcı.\n"
    )
    v = parse_verdicts(text, tags)
    assert "u1" not in v            # düşük puan + olumlu not: tutarsız
    assert v["u2"].score == 40      # düşük puan + olumsuz not: korunur
    assert v["u3"].score == 96 and v["u3"].note is None
    assert v["u4"].score == 90
