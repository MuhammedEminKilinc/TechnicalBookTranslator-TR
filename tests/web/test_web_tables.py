"""Web: "Tablo metinlerini çevir" seçeneği iş parametresi ve ayara yansır."""

from __future__ import annotations

from techbook_tr.web.jobs import JobParams, default_settings_factory


def test_translate_tables_default_on_and_reaches_settings() -> None:
    assert JobParams().translate_tables is True
    assert default_settings_factory(JobParams()).layout.translate_tables is True
    off = JobParams(translate_tables=False)
    assert default_settings_factory(off).layout.translate_tables is False
