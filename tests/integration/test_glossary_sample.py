"""Adım 4: sentetik kitap üzerinde terim çıkarımı ve CLI (LLM'siz)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from techbook_tr.cli import app
from techbook_tr.glossary import TermMatcher, TermSource, extract_candidates, load_glossary
from techbook_tr.glossary.morph import is_generic
from techbook_tr.ingestion import PyMuPDFBackend
from techbook_tr.schemas import DocumentIR, DomainProfile, Glossary, GlossaryEntry, TermPolicy
from tests.fixtures.sample_book import SampleManifest


@pytest.fixture(scope="module")
def ir(sample_book: SampleManifest) -> DocumentIR:
    return PyMuPDFBackend().analyze(sample_book.path)


def test_candidates_from_all_sources(ir: DocumentIR) -> None:
    c = {x.source: x for x in extract_candidates(ir)}
    assert TermSource.INDEX in c["centrifugal switch"].sources
    assert TermSource.INDEX in c["commutator"].sources
    assert c["CEMF"].case_sensitive
    assert TermSource.HEADING in c["DC shunt motor"].sources  # "THE DC SHUNT MOTOR" → kısaltma korunur
    assert TermSource.CAPTION in c["torque"].sources
    assert c["motor"].frequency > c["armature"].frequency > 0
    assert "pulling force" in c and "percent slip" in c


def test_no_noise_candidates(ir: DocumentIR) -> None:
    for x in extract_candidates(ir):
        words = x.source.split()
        assert not (len(words) == 1 and is_generic(words[0])), x.source
        assert not any(ch.isdigit() for ch in x.source), x.source
        assert x.source == x.source.strip() and "  " not in x.source


def test_body_candidates_are_matchable(ir: DocumentIR) -> None:
    cands = [x for x in extract_candidates(ir) if x.frequency > 0]
    text = "\n".join(b.source_text for b in ir.iter_blocks_in_reading_order())
    for x in cands:
        g = Glossary(domain=DomainProfile(domain="electrical"),
                     entries=[GlossaryEntry(source=x.source, policy=TermPolicy.KEEP,
                                            case_sensitive=x.case_sensitive)])
        assert TermMatcher(g).find(text), x.source


def test_cli_glossary_roundtrip(sample_book: SampleManifest, tmp_path: Path) -> None:
    out, pack = tmp_path / "glossary.json", tmp_path / "pack.md"
    r = CliRunner().invoke(app, ["glossary", str(sample_book.path), "--domain", "electrical",
                                 "--out", str(out), "--pack", str(pack)])
    assert r.exit_code == 0, r.output
    g = load_glossary(out)
    assert g.lookup("armature").frequency > 0  # type: ignore[union-attr]
    cands = json.loads(pack.with_suffix(".json").read_text(encoding="utf-8"))["candidates"]
    assert "armature" not in [c["source"] for c in cands]  # seed'de var, incelemeye gitmez
    reviewed = tmp_path / "reviewed.json"
    reviewed.write_text(json.dumps([{"source": c["source"], "target": "x", "policy": "fixed"}
                                    for c in cands]), encoding="utf-8")
    r = CliRunner().invoke(app, ["glossary", str(sample_book.path), "--domain", "electrical",
                                 "--out", str(out), "--glossary", str(reviewed), "--pack", str(pack)])
    assert r.exit_code == 0, r.output
    assert "karşılıksız 0" in r.output
    assert json.loads(pack.with_suffix(".json").read_text(encoding="utf-8"))["candidates"] == []
