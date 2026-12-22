from __future__ import annotations

from techbook_tr.web.jobs import JobParams, default_settings_factory


def test_cli_exposes_translate_images_flag() -> None:
    import typer.main

    from techbook_tr.cli import app

    cmd = typer.main.get_command(app).commands["translate"]  # type: ignore[attr-defined]
    opt = next(p for p in cmd.params if p.name == "translate_images")
    assert "--translate-images" in opt.opts and "--no-translate-images" in opt.secondary_opts
    assert opt.default is False


def test_web_param_defaults_off_and_maps_to_settings() -> None:
    assert JobParams().translate_images is False
    assert default_settings_factory(JobParams()).media.translate_images is False
    assert default_settings_factory(JobParams(translate_images=True)).media.translate_images is True
