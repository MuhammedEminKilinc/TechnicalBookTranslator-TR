"""Sürüm ve dil kaydı eşiklik kapısı: tek kaynak `techbook_tr.__version__` / `languages.py`.

Biri kayarsa bu test kırılır (pyproject, kurulu meta veri, CHANGELOG, README, /api/meta, Baslat.bat).
"""

from __future__ import annotations

import re
import tomllib
from importlib import metadata
from pathlib import Path

import pytest

import techbook_tr
from techbook_tr.languages import SOURCE_LANG_LABELS, SOURCE_LANG_OPTIONS, SOURCE_LANGS

ROOT = Path(__file__).resolve().parents[2]
VER = techbook_tr.__version__


def test_pyproject_uses_dynamic_version_and_metadata_matches() -> None:
    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "version" not in cfg["project"], "pyproject.toml içinde sabit sürüm kalmamalı"
    assert cfg["project"]["dynamic"] == ["version"]
    assert cfg["tool"]["hatch"]["version"]["path"] == "src/techbook_tr/__init__.py"
    try:
        installed = metadata.version("technical-book-translator-tr")
    except metadata.PackageNotFoundError:
        pytest.skip("paket kurulu değil (pip install -e .)")
    assert installed == VER, f"kurulu meta veri {installed} != __version__ {VER}: `pip install -e .` çalıştırın"


def test_version_is_semver() -> None:
    assert re.fullmatch(r"\d+\.\d+\.\d+", VER)


def test_changelog_top_version_matches() -> None:
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    m = re.search(r"^## \[(\d+\.\d+\.\d+)\]", text, re.M)
    assert m, "CHANGELOG.md içinde sürüm başlığı yok"
    assert m.group(1) == VER


def test_readme_version_and_languages() -> None:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    m = re.search(r"\*\*v(\d+\.\d+\.\d+)\*\*", text)
    assert m, "README.md durum satırında **vX.Y.Z** yok"
    assert m.group(1) == VER
    for code in SOURCE_LANGS:
        assert re.search(rf"\b{code}\b", text), f"README.md'de kaynak dil kodu yok: {code}"


def test_api_meta_matches_engine(tmp_path: Path) -> None:
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from techbook_tr.web import create_app

    with TestClient(create_app(tmp_path / "data", demo=True)) as c:
        meta = c.get("/api/meta").json()
    assert meta["version"] == VER
    assert [(x["value"], x["label"]) for x in meta["source_langs"]] == list(SOURCE_LANG_LABELS.items())
    assert tuple(x["value"] for x in meta["source_langs"]) == SOURCE_LANG_OPTIONS


def test_baslat_bat_has_no_hardcoded_version_or_languages() -> None:
    bat = (ROOT / "Baslat.bat").read_bytes().decode("utf-8")
    for stale in ("1.3.", "1.4.", "1.5.", "1.6.", "EN / ZH / JA", "EN / DE"):
        assert stale not in bat, f"Baslat.bat içinde sabit dizge: {stale!r}"
    for var in ("APP_VER", "TB_MODEL", "APP_LANGS"):
        assert f'set "{var}=%%' in bat, f"{var} Python'dan dinamik okunmuyor"
    assert "__version__" in bat and "fast_model" in bat and "source_langs_banner" in bat
    assert "clean --mode artifacts" in bat and "LLM onbellegi korunuyor" in bat


def test_banner_follows_registry() -> None:
    from techbook_tr.languages import source_langs_banner

    assert source_langs_banner() == " / ".join(c.upper() for c in SOURCE_LANGS)
    assert source_langs_banner() == "EN / DE / ZH / JA"


def test_cli_version_flag() -> None:
    from typer.testing import CliRunner

    from techbook_tr.cli import app

    r = CliRunner().invoke(app, ["--version"])
    assert r.exit_code == 0 and r.stdout.strip() == VER
