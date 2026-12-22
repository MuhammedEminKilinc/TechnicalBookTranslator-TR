"""v1.4.0: doğruluk (yanlış translation_failed), güvenilirlik ve kalite kapısı regresyon testleri."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from techbook_tr.glossary import load_seeds
from techbook_tr.protection.integrity import IntegrityValidator, canonical_number
from techbook_tr.reconstruction import translate_pdf
from techbook_tr.schemas import ReviewReason, TranslationUnit
from techbook_tr.schemas.translation import TranslationStatus
from techbook_tr.translation import FakeTranslator
from techbook_tr.translation.engine import review_reasons
from techbook_tr.translation.llm_translator import BatchRequest
from techbook_tr.translation.validator import TranslationValidator
from tests.fixtures.sample_book import SampleManifest

DOMAINS = ["electrical"]


def _u(text: str) -> TranslationUnit:
    return TranslationUnit(id="p0001-b0001", block_ids=["p0001-b0001"], source_text=text,
                           masked_text=text)


# ---------------------------------------------------------------- A2/A3: sayı kapısı


def test_single_digit_written_as_word_is_not_a_failure() -> None:
    v = IntegrityValidator()
    assert v.check(_u("The 2 motors run"), "İki motor çalışır").ok
    assert v.check(_u("第2版 3倍の強度"), "İkinci baskı üç kat dayanım").ok
    assert v.check(_u("1番目の軸"), "İlk eksen").ok


def test_month_in_japanese_date_may_be_a_word() -> None:
    rep = IntegrityValidator().check(_u("2020年5月 初版発行"), "Mayıs 2020 ilk baskı")
    assert rep.ok and rep.missing_numbers == []


def test_single_digit_without_word_is_warning_multi_digit_is_hard() -> None:
    v = IntegrityValidator()
    soft = v.check(_u("Step 7 is done"), "Adım tamamlandı")
    assert soft.ok and soft.soft_missing_numbers == ["7"] and soft.warnings
    hard = v.check(_u("Set it to 192 volts"), "Voltaj ayarlayın")
    assert not hard.ok and hard.missing_numbers == ["192"]
    dec = v.check(_u("Gap is 1.5 mm"), "Aralık 15 mm")  # ondalık kayması
    assert not dec.ok and dec.missing_numbers == ["1.5"]


def test_decimal_shift_is_detected_but_locale_is_not() -> None:
    assert canonical_number("0.05") == canonical_number("0,05") == "0.05"
    assert canonical_number("1.200") == canonical_number("1,200") == "1200"
    assert canonical_number("31.4") != canonical_number("3.14")
    assert canonical_number("12.50") == "12.5"


# ---------------------------------------------------------------- A1: gerekçe kodları


def test_review_reasons_name_the_failing_gate() -> None:
    val = TranslationValidator()
    r_num = val.check(_u("Set it to 192 volts"), "Voltaj ayarlayın")
    assert ReviewReason.MISSING_NUMBER in review_reasons(r_num)
    u_ph = TranslationUnit(
        id="p0001-b0002", block_ids=["p0001-b0002"], source_text="See Figure 1-7", masked_text="See <REF_001>",
        placeholders=[{"token": "<REF_001>", "kind": "REF", "original": "Figure 1-7"}])
    r_ph = val.check(u_ph, "Bakın <REF_009>")
    assert ReviewReason.PLACEHOLDER in review_reasons(r_ph)
    r_foreign = TranslationValidator(source_lang="ja").check(_u("エキセン軸"), "Eksantrik えきせん")
    assert ReviewReason.FOREIGN_SCRIPT in review_reasons(r_foreign)


# ---------------------------------------------------------------- B8: çağrı hataları kalıcı değil


class _Boom(FakeTranslator):
    async def translate_batch(self, req: BatchRequest) -> Any:
        raise ConnectionError("ollama kapalı")


def test_call_errors_are_retried_on_resume(sample_book: SampleManifest, tmp_path: Path) -> None:
    wd = tmp_path / "w"
    s1 = translate_pdf(sample_book.path, None, translator=_Boom(), domains=DOMAINS,
                       glossary=load_seeds(DOMAINS), work_dir=wd)
    assert s1.failed == s1.units and s1.translated == 0
    from techbook_tr.reconstruction.checkpoint import TranslatedFile

    tf = TranslatedFile.model_validate_json((wd / "translated.json").read_text(encoding="utf-8"))
    assert not any(r.status is TranslationStatus.FAILED and r.model == "-" for r in tf.results)
    s2 = translate_pdf(sample_book.path, None, translator=FakeTranslator(), domains=DOMAINS,
                       glossary=load_seeds(DOMAINS), work_dir=wd, resume=True)
    assert s2.llm_units == s2.units  # çağrı hatalı birimlerin hepsi yeniden denendi
    assert s2.translated > 0 and s2.failed < s1.failed


# ---------------------------------------------------------------- A4/A5: okunuş ve token numaraları


def test_kana_readings_are_removed_before_translation() -> None:
    from techbook_tr.protection.masker import _Char, strip_kana_readings

    src = "エキセン軸（えきせんじく）は偏心軸(へんしんじく)と同じ。"
    out = "".join(c.ch for c in strip_kana_readings([_Char(c) for c in src]))
    assert out == "エキセン軸は偏心軸と同じ。"
    keep = "表（注）を参照"  # hiragana olmayan parantez dokunulmaz
    assert "".join(c.ch for c in strip_kana_readings([_Char(c) for c in keep])) == keep


def _ref_unit(uid: str, token: str, original: str) -> TranslationUnit:
    return TranslationUnit(
        id=uid, block_ids=[uid], source_text=f"See {original}", masked_text=f"See {token}",
        placeholders=[{"token": token, "kind": "REF", "original": original}])


def test_dedup_clones_work_with_document_unique_tokens() -> None:
    import asyncio

    from techbook_tr.translation import TranslationEngine

    a = _ref_unit("p0001-b0001", "<REF_007>", "Figure 1-7")
    b = _ref_unit("p0002-b0001", "<REF_031>", "Figure 2-3")
    fake = FakeTranslator()
    eng = TranslationEngine(fake, glossary=None, domains=DOMAINS)
    out = asyncio.run(eng.translate_units([a, b]))
    assert sum(len(c.batch.units) for c in fake.batch_calls) == 1  # ikincisi devralındı
    by = out.by_unit()
    assert by[a.id].status is TranslationStatus.OK and by[b.id].status is TranslationStatus.OK
    assert "<REF_031>" in by[b.id].masked_translation and "<REF_007>" not in by[b.id].masked_translation
    assert "2-3" in by[b.id].translation and "1-7" not in by[b.id].translation


# ---------------------------------------------------------------- A6/A7: terim ve CJK eşik


def test_term_pattern_accepts_vowel_drop_and_acronym_suffixes() -> None:
    from techbook_tr.schemas import GlossaryEntry, TermPolicy
    from techbook_tr.translation.validator import target_pattern, term_violations

    assert target_pattern("ağız").search("ağzı geniş")
    assert target_pattern("şekil").search("şekli değişir")
    assert target_pattern("hacim").search("hacmi arttı")
    keep = GlossaryEntry(source="IGBT", target=None, policy=TermPolicy.KEEP)
    for ok in ("IGBT'ler çalışır", "IGBTler çalışır", "bir IGBT kullanın", "IGBT'nin"):
        assert term_violations(ok, [keep]) == [], ok
    assert term_violations("transistörler çalışır", [keep]) == [keep]


def test_cjk_label_lists_are_not_short_just_for_fewer_sentences() -> None:
    from techbook_tr.translation.validator import length_issue

    src = "偏心軸：回転軸からずれた軸。カム：回転運動を直線運動に。リンク：棒状の部品。"
    dst = "Eksantrik mil: dönme ekseninden kayık mil; kam: dönmeyi doğrusal harekete çeviren parça; bağlantı: çubuk parça."
    assert length_issue(src, dst, "ja") is None


# ---------------------------------------------------------------- B11: checkpoint parmak izi


def test_stale_checkpoint_entry_is_retranslated(sample_book: SampleManifest, tmp_path: Path) -> None:
    import json

    wd = tmp_path / "w"
    translate_pdf(sample_book.path, None, translator=FakeTranslator(), domains=DOMAINS,
                  glossary=load_seeds(DOMAINS), work_dir=wd)
    path = wd / "translated.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    ok = [r for r in data["results"] if r["status"] in ("ok", "repaired") and r["src_hash"]]
    assert ok
    ok[0]["src_hash"] = "0" * 16  # başka bir metne ait gibi
    path.write_text(json.dumps(data), encoding="utf-8")
    s2 = translate_pdf(sample_book.path, None, translator=FakeTranslator(), domains=DOMAINS,
                       glossary=load_seeds(DOMAINS), work_dir=wd, resume=True)
    assert s2.llm_units == 1


def test_retry_failed_retranslates_validation_failures(sample_book: SampleManifest,
                                                       tmp_path: Path) -> None:
    wd = tmp_path / "w"
    bad = FakeTranslator(fn=lambda u: "x", repair_fn=lambda u, p, f: "x")  # kapıları kıran çıktı
    s1 = translate_pdf(sample_book.path, None, translator=bad, domains=DOMAINS,
                       glossary=None, work_dir=wd)
    assert s1.failed > 0
    s2 = translate_pdf(sample_book.path, None, translator=FakeTranslator(), domains=DOMAINS,
                       glossary=None, work_dir=wd, resume=True)
    assert s2.llm_units == 0  # doğrulama başarısızlıkları normal resume'da tekrar denenmez
    s3 = translate_pdf(sample_book.path, None, translator=FakeTranslator(), domains=DOMAINS,
                       glossary=None, work_dir=wd, resume=True, retry_failed=True)
    assert s3.llm_units == s1.failed and s3.failed < s1.failed


# ---------------------------------------------------------------- B14/B15/B20: dosya güvenliği, kesik çıktı, Ollama denetimi


def test_atomic_write_and_quarantine(tmp_path: Path) -> None:
    from techbook_tr.fsutil import atomic_write_text, quarantine

    p = tmp_path / "a" / "x.json"
    atomic_write_text(p, "{}")
    atomic_write_text(p, '{"a": 1}')
    assert p.read_text(encoding="utf-8") == '{"a": 1}'
    assert not list(p.parent.glob("*.tmp"))
    bak = quarantine(p)
    assert bak is not None and bak.exists() and not p.exists()


def test_corrupt_review_file_is_quarantined_not_overwritten(sample_book: SampleManifest,
                                                            tmp_path: Path) -> None:
    wd = tmp_path / "w"
    bad = FakeTranslator(fn=lambda u: "x", repair_fn=lambda u, p, f: "x")
    translate_pdf(sample_book.path, None, translator=bad, domains=DOMAINS, glossary=None, work_dir=wd)
    (wd / "needs_review.json").write_text("{bozuk", encoding="utf-8")
    translate_pdf(sample_book.path, None, translator=FakeTranslator(), domains=DOMAINS,
                  glossary=None, work_dir=wd, resume=True)
    assert list(wd.glob("needs_review.json.bozuk-*.bak"))


def test_truncated_reply_raises_and_engine_splits() -> None:
    import asyncio
    from types import SimpleNamespace

    from techbook_tr.config import LLMProfile
    from techbook_tr.translation.router import ModelRouter, TruncatedOutputError

    async def fake(**kw: Any) -> Any:
        msg = SimpleNamespace(content="[b001]yarım")
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="length")])

    r = ModelRouter(LLMProfile(kind="local", fast_model="m", strong_model="m"), acompletion=fake)
    try:
        asyncio.run(r.complete([{"role": "user", "content": "x"}]))
    except TruncatedOutputError:
        pass
    else:
        raise AssertionError("kesik yanıt hata vermeliydi")


def test_ollama_health_check_messages() -> None:
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    import pytest

    from techbook_tr.config import LLMProfile
    from techbook_tr.translation.health import check_ollama

    class H(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            body = json.dumps({"models": [{"name": "qwen3:8b"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a: Any) -> None:
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}"
    try:
        ok = LLMProfile(kind="local", fast_model="ollama_chat/qwen3:8b",
                        strong_model="ollama_chat/qwen3:8b", api_base=base)
        check_ollama(ok)
        miss = ok.model_copy(update={"strong_model": "ollama_chat/yok:1b"})
        with pytest.raises(RuntimeError, match="model kurulu değil"):
            check_ollama(miss)
    finally:
        srv.shutdown()
    dead = LLMProfile(kind="local", fast_model="ollama_chat/qwen3:8b",
                      strong_model="ollama_chat/qwen3:8b", api_base="http://127.0.0.1:9")
    with pytest.raises(RuntimeError, match="ulaşılamıyor"):
        check_ollama(dead, timeout=0.5)
    check_ollama(LLMProfile(kind="api", fast_model="a/b", strong_model="a/b"))  # api: denetim yok


def test_echo_translation_is_flagged() -> None:
    from techbook_tr.translation.validator import length_issue

    src = "Die wahre Spannung wird Fließspannung genannt"
    assert length_issue(src, src.upper()) == "same"
    assert length_issue(src, "<i>Die wahre Spannung</i> wird Fließspannung genannt") == "same"
    assert length_issue(src, "Gerçek gerilime akış gerilimi denir") is None
    assert length_issue("Ohm Law", "Ohm Law") is None  # kısa özel ad kalıbı
