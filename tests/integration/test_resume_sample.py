"""Checkpoint'li akış ve --resume (FakeTranslator, 0 LLM): yalnızca eksik/bayat adımlar çalışır."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pymupdf
import pytest
from typer.testing import CliRunner

from techbook_tr.cli import app
from techbook_tr.glossary import load_seeds
from techbook_tr.glossary.io import load_glossary, save_glossary
from techbook_tr.reconstruction import TranslateSummary, translate_pdf
from techbook_tr.schemas import TranslationUnit
from techbook_tr.schemas.glossary import Glossary
from techbook_tr.schemas.review import ReviewDecision, ReviewFile
from techbook_tr.translation import FakeTranslator
from tests.fixtures.sample_book import SampleManifest

DOMAINS = ["electrical", "electronics", "mechanical", "programming"]
_DIGIT = re.compile(r"\d")


def fake_for(g: Glossary, broken: set[str] | None = None) -> FakeTranslator:
    """`broken` birimlerinde yanıt boş döner (onarım da başarısız) → needs_review."""
    broken = broken if broken is not None else set()

    def fn(u: TranslationUnit) -> str:
        targets = [e.target or e.source for s in u.active_terms if (e := g.lookup(s))]
        text = f"ÇEVİRİ: {u.masked_text}" + (f" ({', '.join(targets)})" if targets else "")
        return "" if u.id in broken else text  # boş yanıt: yer tutucu kurtarma da çaresiz

    return FakeTranslator(fn=fn, repair_fn=lambda u, prev, fixes: fn(u))


def run(src: Path, wd: Path, translator: FakeTranslator, *, resume: bool,
        g: Glossary | None = None) -> TranslateSummary:
    return translate_pdf(src, None, translator=translator, domains=DOMAINS,
                         glossary=g or load_seeds(DOMAINS), work_dir=wd, resume=resume)


@pytest.fixture(scope="module")
def first(sample_book: SampleManifest, tmp_path_factory: pytest.TempPathFactory
          ) -> tuple[Path, TranslateSummary, str]:
    wd = tmp_path_factory.mktemp("resume") / "work"
    g = load_seeds(DOMAINS)
    from techbook_tr.domains.rules import get_ruleset
    from techbook_tr.ingestion import PyMuPDFBackend
    from techbook_tr.protection import mask_document

    units = mask_document(PyMuPDFBackend().analyze(sample_book.path), get_ruleset(tuple(DOMAINS)))
    victim = next(u.id for u in units if _DIGIT.search(u.masked_text))
    s = run(sample_book.path, wd, fake_for(g, {victim}), resume=False, g=g)
    return wd, s, victim


def fresh_copy(first: tuple[Path, TranslateSummary, str], tmp_path: Path) -> Path:
    wd = tmp_path / "work"
    shutil.copytree(first[0], wd)
    return wd


def test_first_run_writes_all_checkpoints(first: tuple[Path, TranslateSummary, str]) -> None:
    wd, s, victim = first
    for name in ("ingested.json", "glossary.json", "translated.json", "needs_review.json",
                 "output.pdf", "render_qa.json", "qa_report.json", "qa_report.html", "state.json"):
        assert (wd / name).exists(), name
    assert s.out == wd / "output.pdf" and s.llm_units == s.units > 0
    assert s.failed == 1 and s.pending_review == 1 and not s.reused
    rf = ReviewFile.model_validate_json((wd / "needs_review.json").read_text(encoding="utf-8"))
    assert [i.unit_id for i in rf.items] == [victim]
    html = (wd / "qa_report.html").read_text(encoding="utf-8")
    assert "Çevrilmedi" in html and "qa/page_" in html  # sorunlu sayfa görseli bağlı
    assert list((wd / "qa").glob("diff_*.png"))


def test_resume_reuses_everything(first: tuple[Path, TranslateSummary, str], tmp_path: Path,
                                  sample_book: SampleManifest) -> None:
    wd = fresh_copy(first, tmp_path)
    before = (wd / "output.pdf").stat().st_mtime_ns
    fake = fake_for(load_seeds(DOMAINS))
    s = run(sample_book.path, wd, fake, resume=True)
    assert fake.batch_calls == [] and s.llm_units == 0
    assert {"ingest", "glossary", "translate", "render", "qa"} <= set(s.reused)
    assert (wd / "output.pdf").stat().st_mtime_ns == before
    assert s.pending_review == 1  # bekleyen madde korunur, LLM'e tekrar gitmez


def test_review_decision_applied_without_llm(first: tuple[Path, TranslateSummary, str],
                                             tmp_path: Path, sample_book: SampleManifest) -> None:
    wd = fresh_copy(first, tmp_path)
    path = wd / "needs_review.json"
    rf = ReviewFile.model_validate_json(path.read_text(encoding="utf-8"))
    item = rf.items[0]
    item.edited_translation = "ELLE DÜZELTİLDİ " + item.source_text
    item.decision = ReviewDecision.EDITED
    path.write_text(rf.model_dump_json(indent=2), encoding="utf-8")
    fake = fake_for(load_seeds(DOMAINS))
    s = run(sample_book.path, wd, fake, resume=True)
    assert fake.batch_calls == [] and "render" not in s.reused and "qa" not in s.reused
    assert s.pending_review == 0 and s.failed == 0
    with pymupdf.open(s.out) as d:
        assert "ELLE DÜZELTİLDİ" in "".join(p.get_text() for p in d)
    # karar dosyada korunur
    again = ReviewFile.model_validate_json(path.read_text(encoding="utf-8"))
    assert again.items[0].decision is ReviewDecision.EDITED


def test_glossary_edit_retargets_without_llm(first: tuple[Path, TranslateSummary, str],
                                             tmp_path: Path, sample_book: SampleManifest) -> None:
    wd = fresh_copy(first, tmp_path)
    g = load_glossary(wd / "glossary.json")
    entries = [e.model_copy(update={"target": "moment"}) if e.source == "torque" else e
               for e in g.entries]
    save_glossary(g.model_copy(update={"entries": entries}), wd / "glossary.json")
    fake = fake_for(load_seeds(DOMAINS))
    s = run(sample_book.path, wd, fake, resume=True)
    assert s.retargeted > 0 and fake.batch_calls == []
    text = json.loads((wd / "translated.json").read_text(encoding="utf-8"))
    assert text["glossary_targets"]["torque"] == "moment"
    with pymupdf.open(s.out) as d:
        out = "".join(p.get_text() for p in d)
    assert "moment" in out and "(tork" not in out


def test_interrupted_translation_continues(first: tuple[Path, TranslateSummary, str],
                                           tmp_path: Path, sample_book: SampleManifest) -> None:
    wd = fresh_copy(first, tmp_path)
    tf = json.loads((wd / "translated.json").read_text(encoding="utf-8"))
    dropped = tf["results"][-5:]
    tf["results"] = tf["results"][:-5]
    (wd / "translated.json").write_text(json.dumps(tf, ensure_ascii=False), encoding="utf-8")
    fake = fake_for(load_seeds(DOMAINS))
    s = run(sample_book.path, wd, fake, resume=True)
    assert s.llm_units == 5
    assert {u.id for b in fake.batch_calls for u in b.batch.units} == {r["unit_id"] for r in dropped}


def test_without_resume_starts_over(first: tuple[Path, TranslateSummary, str], tmp_path: Path,
                                    sample_book: SampleManifest) -> None:
    wd = fresh_copy(first, tmp_path)
    fake = fake_for(load_seeds(DOMAINS))
    s = run(sample_book.path, wd, fake, resume=False)
    assert s.llm_units == s.units and not s.reused and s.pending_review == 0


def test_cli_review_and_qa(first: tuple[Path, TranslateSummary, str], tmp_path: Path,
                           sample_book: SampleManifest) -> None:
    wd = fresh_copy(first, tmp_path)
    runner = CliRunner()
    r = runner.invoke(app, ["review", str(sample_book.path), "--work-dir", str(wd)])
    assert r.exit_code == 0 and "pending=1" in r.output, r.output
    r = runner.invoke(app, ["review", str(sample_book.path), "--work-dir", str(wd),
                            "--keep-source-all"])
    assert r.exit_code == 0 and "keep_source=1" in r.output, r.output
    (wd / "qa_report.html").unlink()
    r = runner.invoke(app, ["qa", str(sample_book.path), "--work-dir", str(wd), "--qa-pages", "1"])
    assert r.exit_code == 0, r.output
    assert (wd / "qa_report.html").exists() and (wd / "qa" / "page_0001.png").exists()
    rep = json.loads((wd / "qa_report.json").read_text(encoding="utf-8"))
    assert rep["pending_review"] == 0


def test_cli_translate_resume(sample_book: SampleManifest, tmp_path: Path) -> None:
    wd = tmp_path / "w"
    args = ["translate", str(sample_book.path), "--fake", "--pages", "2", "--work-dir", str(wd)]
    r1 = CliRunner().invoke(app, args)
    assert r1.exit_code == 0, r1.output
    r2 = CliRunner().invoke(app, [*args, "--resume"])
    assert r2.exit_code == 0 and "checkpoint'ten" in r2.output and "LLM'e giden 0" in r2.output
