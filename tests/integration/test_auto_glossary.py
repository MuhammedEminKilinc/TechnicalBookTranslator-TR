"""Faz 2 Adım 4: otomatik kitap sözlüğü, sözlük onayında duraklatma, kalıcı kullanıcı tohumları.

LLM yok: `FakeTermTranslator` / `FakeTranslator`. Kullanıcı tohum dizini her testte `tmp_path`
altındadır (conftest `isolated_user_seeds`), gerçek ~/.techbook_tr'ye dokunulmaz.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from techbook_tr.cli import app
from techbook_tr.glossary import (
    BookGlossaryBuilder,
    FakeTermTranslator,
    TermCandidate,
    build_glossary,
    load_glossary,
    load_seeds,
    save_user_seeds,
    user_seed_dir,
)
from techbook_tr.glossary.extractor import TermSource
from techbook_tr.progress import (
    AwaitingGlossary,
    EventKind,
    JobCancelled,
    ProgressEvent,
    Stage,
    progress_scope,
)
from techbook_tr.reconstruction import translate_pdf
from techbook_tr.schemas import DomainProfile, Glossary, GlossaryEntry, TermOrigin, TermPolicy
from techbook_tr.translation import FakeTranslator
from tests.fixtures.sample_book import SampleManifest

DOMAINS = ["electrical", "mechanical"]
PROFILE = DomainProfile(domain="electrical", rule_profiles=DOMAINS)


def entry(src: str, tgt: str | None, **kw: Any) -> GlossaryEntry:
    pol = TermPolicy.KEEP if tgt is None else TermPolicy.FIXED
    return GlossaryEntry(source=src, target=tgt, policy=pol, **kw)


def cand(src: str, score: float = 1.0) -> TermCandidate:
    return TermCandidate(source=src, score=score, sources=[TermSource.BODY], frequency=1)


def fake_terms() -> FakeTermTranslator:
    return FakeTermTranslator(fallback=lambda s: f"tr-{s.casefold()}")


# ---------------------------------------------------------------------- kalıcı tohumlar


def test_user_seed_dir_is_isolated(isolated_user_seeds: Path) -> None:
    assert user_seed_dir() == isolated_user_seeds
    assert not str(user_seed_dir()).startswith(str(Path.home() / ".techbook_tr"))


def test_user_seeds_merged_automatically_user_wins(isolated_user_seeds: Path) -> None:
    pkg = load_seeds(["electrical"])
    arm = pkg.lookup("armature")
    assert arm is not None and pkg.seeded_from == ["package:electrical.json"]
    book = Glossary(domain=PROFILE, entries=[
        entry("armature", "endüvi sargısı", locked=True, origin=TermOrigin.HUMAN),
        entry("idler pulley", "avare kasnak", locked=True),
        entry("gizmo", "alet"),  # onaysız → kaydedilmez
    ])
    n, path = save_user_seeds(book, "electrical")
    assert n == 2 and path == isolated_user_seeds / "electrical.json"
    merged = load_seeds(["electrical"])  # dizin verilmeden: kullanıcı dosyası otomatik gelir
    assert merged.lookup("armature").target == "endüvi sargısı"  # type: ignore[union-attr]
    assert merged.lookup("idler pulley").target == "avare kasnak"  # type: ignore[union-attr]
    assert merged.lookup("gizmo") is None
    assert merged.lookup("idler pulley").origin is TermOrigin.SEED  # type: ignore[union-attr]
    assert merged.lookup("idler pulley").locked  # type: ignore[union-attr]
    assert merged.seeded_from == ["package:electrical.json", f"user:{path}"]
    assert len(merged.entries) == len(pkg.entries) + 1
    assert load_seeds(["electrical"], include_user=False).lookup("idler pulley") is None


def test_save_user_seeds_filters(isolated_user_seeds: Path) -> None:
    seeded = load_seeds(["electrical"]).entries[0]  # tohumdan aynen gelen kilitli terim
    book = Glossary(domain=PROFILE, entries=[
        seeded, entry("slip ring", "bilezik", locked=True), entry("end bell", "yan kapak"),
    ])
    n, path = save_user_seeds(book)  # varsayılan: kitabın birincil alanı
    data = json.loads(path.read_text(encoding="utf-8"))
    assert n == 1 and [e["source"] for e in data["entries"]] == ["slip ring"]
    # satır bazında: açıkça seçilen terim kilitsiz olsa da kaydedilir (ve kilitlenir)
    n2, _ = save_user_seeds(book, "mechanical", keys=["End Bell"])
    mech = load_glossary(isolated_user_seeds / "mechanical.json")
    assert n2 == 1 and mech.lookup("end bell").locked  # type: ignore[union-attr]
    with pytest.raises(ValueError):
        save_user_seeds(book, "../etc")


def test_seed_learned_in_one_book_inherited_by_next(sample_book: SampleManifest,
                                                    tmp_path: Path) -> None:
    from techbook_tr.ingestion import PyMuPDFBackend

    ir = PyMuPDFBackend().analyze(sample_book.path)
    g1 = BookGlossaryBuilder(DOMAINS, auto=True, max_terms=5, batch_size=5,
                             translator=fake_terms())(ir)
    extracted = [e for e in g1.entries if e.origin is TermOrigin.EXTRACTED]
    assert extracted
    approved = extracted[0].model_copy(update={"target": "onaylı karşılık", "locked": True,
                                               "origin": TermOrigin.HUMAN})
    g1 = g1.model_copy(update={"entries": [approved if e.key() == approved.key() else e
                                           for e in g1.entries]})
    save_user_seeds(g1, "electrical")
    g2 = BookGlossaryBuilder(DOMAINS)(ir)  # otomatik çeviri kapalı: yalnızca tohumlar
    e2 = g2.lookup(approved.source)
    assert e2 is not None and e2.target == "onaylı karşılık" and e2.origin is TermOrigin.SEED
    assert any(s.startswith("user:") for s in g2.seeded_from)


# ---------------------------------------------------------------------- otomatik sözlük


def test_build_glossary_emits_progress_and_partials() -> None:
    events: list[ProgressEvent] = []
    partials: list[int] = []
    cands = [cand(f"widget {c}", score=10 - i) for i, c in enumerate("abcde")]
    with progress_scope(events.append):
        g = build_glossary(cands, PROFILE, translator=fake_terms(), batch_size=2, max_terms=4,
                           on_batch=lambda part: partials.append(len(part.entries)))
    assert len(g.entries) == 4 and partials == [2, 4]
    msgs = [e.message for e in events if e.stage is Stage.GLOSSARY]
    assert any(m.startswith("Sözlük: 2 / 4 yeni terim çevriliyor…") for m in msgs)
    assert "Sözlük: 4 / 4 yeni terim çevrildi" in msgs
    prog = [(e.done, e.total) for e in events if e.kind is EventKind.PROGRESS]
    assert prog == [(0, 4), (2, 4), (4, 4)]


def test_auto_glossary_cancel_and_resume(sample_book: SampleManifest, tmp_path: Path) -> None:
    from techbook_tr.ingestion import PyMuPDFBackend

    ir = PyMuPDFBackend().analyze(sample_book.path)
    partial = tmp_path / "glossary.partial.json"
    t1 = fake_terms()
    seen = [0]

    def stop_after_two(ev: ProgressEvent) -> None:
        if ev.kind is EventKind.ACTIVITY:
            seen[0] += 1
            if seen[0] == 3:
                raise JobCancelled

    builder = BookGlossaryBuilder(DOMAINS, auto=True, max_terms=12, batch_size=4, translator=t1)
    with progress_scope(stop_after_two), pytest.raises(JobCancelled):
        builder(ir, partial)
    assert len(t1.calls) == 2 and partial.exists()
    done_terms = {t for c in t1.calls for t in c}
    t2 = fake_terms()
    events: list[ProgressEvent] = []
    builder2 = BookGlossaryBuilder(DOMAINS, auto=True, max_terms=12, batch_size=4, translator=t2)
    with progress_scope(events.append):
        g = builder2(ir, partial)
    again = {t for c in t2.calls for t in c}
    assert not (again & done_terms)  # çevrilenler yeniden istenmez
    assert len(done_terms) + len(again) <= 12  # toplam bütçe korunur
    assert sum(1 for e in g.entries if e.origin is TermOrigin.EXTRACTED) == 12
    assert not partial.exists()
    msgs = [e.message for e in events]
    assert any("yarım kalan otomatik çeviri sürdürülüyor" in m for m in msgs)
    assert any(m == "Sözlük: 12 / 12 yeni terim çevrildi" for m in msgs)


# ---------------------------------------------------------------------- pipeline + duraklatma


def fake_translator() -> FakeTranslator:
    return FakeTranslator(fn=lambda u: f"TR: {u.masked_text}")


def test_pipeline_pause_then_resume(sample_book: SampleManifest, tmp_path: Path) -> None:
    wd = tmp_path / "w"
    events: list[ProgressEvent] = []
    builder = BookGlossaryBuilder(DOMAINS, auto=True, max_terms=8, batch_size=4,
                                  translator=fake_terms())
    kw: dict[str, Any] = {"domains": DOMAINS, "pages": [1], "work_dir": wd,
                          "glossary_builder": builder}
    with pytest.raises(AwaitingGlossary) as exc:
        translate_pdf(sample_book.path, None, translator=fake_translator(),
                      progress=events.append, pause_after_glossary=True, **kw)
    assert exc.value.entries > 0
    assert (wd / "glossary.json").exists() and not (wd / "translated.json").exists()
    assert any(e.data.get("awaiting") for e in events)
    st = json.loads((wd / "state.json").read_text(encoding="utf-8"))
    assert st["glossary"]["auto"] is True
    # kullanıcı düzenlemesi korunur, çeviri onaydan sonra başlar
    g = load_glossary(wd / "glossary.json")
    auto_e = next(e for e in g.entries if e.origin is TermOrigin.EXTRACTED)
    g = g.model_copy(update={"entries": [
        e.model_copy(update={"target": "düzeltilmiş", "locked": True, "origin": TermOrigin.HUMAN})
        if e.key() == auto_e.key() else e for e in g.entries]})
    (wd / "glossary.json").write_text(g.model_dump_json(indent=2), encoding="utf-8")
    t_terms = FakeTermTranslator(fallback=lambda s: "olmamalı")
    kw["glossary_builder"] = BookGlossaryBuilder(DOMAINS, auto=True, max_terms=8,
                                                 translator=t_terms)
    s = translate_pdf(sample_book.path, None, translator=fake_translator(), resume=True, **kw)
    assert "glossary" in s.reused and s.llm_units == s.units > 0 and not t_terms.calls
    assert load_glossary(wd / "glossary.json").lookup(auto_e.source).target == "düzeltilmiş"  # type: ignore[union-attr]


def test_resume_adds_auto_terms_to_existing_glossary(sample_book: SampleManifest,
                                                     tmp_path: Path) -> None:
    wd = tmp_path / "w"
    kw: dict[str, Any] = {"domains": DOMAINS, "work_dir": wd}
    translate_pdf(sample_book.path, None, translator=fake_translator(),
                  glossary_builder=BookGlossaryBuilder(DOMAINS), **kw)
    before = load_glossary(wd / "glossary.json")
    assert not any(e.origin is TermOrigin.EXTRACTED for e in before.entries)
    t = fake_terms()
    translate_pdf(sample_book.path, None, translator=fake_translator(), resume=True,
                  glossary_builder=BookGlossaryBuilder(DOMAINS, auto=True, max_terms=6,
                                                       translator=t), **kw)
    after = load_glossary(wd / "glossary.json")
    assert sum(1 for e in after.entries if e.origin is TermOrigin.EXTRACTED) == 6
    assert {e.key() for e in before.entries} <= {e.key() for e in after.entries}
    # üçüncü çalıştırma: otomatik sözlük zaten yapıldı → LLM'e terim gitmez
    t3 = fake_terms()
    translate_pdf(sample_book.path, None, translator=fake_translator(), resume=True,
                  glossary_builder=BookGlossaryBuilder(DOMAINS, auto=True, max_terms=6,
                                                       translator=t3), **kw)
    assert not t3.calls


# ---------------------------------------------------------------------- CLI


def test_cli_auto_glossary_pause_and_resume(sample_book: SampleManifest, tmp_path: Path) -> None:
    wd = tmp_path / "w"
    base = ["translate", str(sample_book.path), "--fake", "--work-dir", str(wd),
            "--domain", ",".join(DOMAINS)]
    r1 = CliRunner().invoke(app, [*base, "--auto-glossary", "--max-glossary-terms", "7",
                                  "--pause-after-glossary"])
    assert r1.exit_code == 0, r1.output
    assert "Sözlük hazır" in r1.output and "--resume" in r1.output
    assert "Sözlük: 7 / 7 yeni terim çevrildi" in r1.output
    g = load_glossary(wd / "glossary.json")
    assert sum(1 for e in g.entries if e.origin is TermOrigin.EXTRACTED) == 7
    assert not (wd / "translated.json").exists()
    r2 = CliRunner().invoke(app, [*base, "--resume"])
    assert r2.exit_code == 0, r2.output
    assert "checkpoint'ten: ingest, glossary" in r2.output and "QA:" in r2.output


def test_cli_glossary_save_seed(sample_book: SampleManifest, tmp_path: Path,
                                isolated_user_seeds: Path) -> None:
    out = tmp_path / "glossary.json"
    args = ["glossary", str(sample_book.path), "--domain", ",".join(DOMAINS), "--out", str(out)]
    assert CliRunner().invoke(app, args).exit_code == 0
    g = load_glossary(out)
    g = g.model_copy(update={"entries": [*g.entries, entry(
        "flux ring", "akı halkası", locked=True, origin=TermOrigin.HUMAN)]})
    out.write_text(g.model_dump_json(indent=2), encoding="utf-8")
    r = CliRunner().invoke(app, [*args, "--save-seed", "--seed-domain", "mechanical"])
    assert r.exit_code == 0, r.output
    assert "kalıcı tohum sözlük: 1 onaylı terim" in r.output
    mech = load_glossary(isolated_user_seeds / "mechanical.json")
    assert mech.lookup("flux ring").target == "akı halkası"  # type: ignore[union-attr]
    # sonraki kitap: kalıcı terim otomatik gelir
    out2 = tmp_path / "g2.json"
    r2 = CliRunner().invoke(app, ["glossary", str(sample_book.path), "--domain", "mechanical",
                                  "--out", str(out2)])
    assert r2.exit_code == 0
    assert load_glossary(out2).lookup("flux ring").origin is TermOrigin.SEED  # type: ignore[union-attr]
