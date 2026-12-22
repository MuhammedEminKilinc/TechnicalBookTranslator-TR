"""`techbook-tr` komut satırı (Faz 1).

    techbook-tr glossary kitap.pdf --domain electrical,mechanical --out glossary.json \
        [--pack inceleme.md] [--glossary onayli.json] [--translate] [--save-seed]
    techbook-tr translate kitap.pdf [-o cikti.pdf] [--bilingual] [--pages 1-3] [--resume] \
        [--auto-glossary --max-glossary-terms 150] [--pause-after-glossary]
    techbook-tr review kitap.pdf [--accept-all | --keep-source-all]
    techbook-tr qa kitap.pdf [--qa-pages 5,9]
    techbook-tr batch kitap1.pdf kitap2.pdf | klasor/ [--out-dir cikti] [ortak ayarlar]
    techbook-tr web [--port 8000] [--fake]
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(no_args_is_help=True, add_completion=False)


def _version_cb(value: bool) -> None:
    if value:
        from . import __version__

        typer.echo(__version__)
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[bool, typer.Option("--version", callback=_version_cb, is_eager=True,
                                          help="Sürümü yaz ve çık")] = False,
) -> None:
    """Düzen korumalı teknik PDF çeviri motoru (EN / DE / ZH / JA → TR)."""
    import sys

    for stream in (sys.stdout, sys.stderr):  # cp1252'ye yönlenen çıktıda '→', 'ş' hata vermesin
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(errors="replace")
            except (ValueError, OSError):
                pass


@app.command()
def glossary(
    ctx: typer.Context,
    pdf: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Kaynak PDF")],
    domain: Annotated[str, typer.Option(help="Alanlar, virgülle: electrical,mechanical")] = "electrical",
    out: Annotated[Path, typer.Option(help="Yazılacak kitap sözlüğü")] = Path("glossary.json"),
    reviewed: Annotated[Path | None, typer.Option("--glossary", help="Harici incelemeden dönen onaylı JSON")] = None,
    pack: Annotated[Path | None, typer.Option(help="Harici inceleme için prompt paketi (.md); yanına aday JSON'u yazılır")] = None,
    translate: Annotated[bool, typer.Option(help="Kalan yeni terimleri LLM ile çevir (aktif profil)")] = False,
    seed_dir: Annotated[Path | None, typer.Option(help="Kalıcı kullanıcı tohum sözlük dizini (varsayılan ~/.techbook_tr/seeds)")] = None,
    max_terms: Annotated[int, typer.Option(help="LLM'e gidecek en fazla yeni terim")] = 150,
    save_seed: Annotated[bool, typer.Option("--save-seed", help="Onaylı (kilitli) terimleri kalıcı kullanıcı tohum sözlüğüne kaydet")] = False,
    seed_domain: Annotated[str | None, typer.Option(help="--save-seed hedef alanı (varsayılan: ilk alan)")] = None,
    source_lang: Annotated[str, typer.Option("--source-lang", help="Kaynak dil: auto | en | zh | ja | de (varsayılan auto: PDF'ten algılanır)")] = "auto",
) -> None:
    """Kitaptan terim adaylarını çıkarır, tohum + onaylı terimlerle sözlüğü kurar.

    `--save-seed`: kitapta onaylanan (kilitli) terimler kullanıcı dizinindeki kalıcı tohum
    sözlüğe (`~/.techbook_tr/seeds/<alan>.json`) yazılır; sonraki kitaplar otomatik miras alır.
    """
    import os

    from .config import Settings
    from .glossary import (
        LLMTermTranslator,
        build_glossary,
        build_prompt_pack,
        export_candidates,
        extract_candidates,
        import_reviewed,
        load_glossary,
        load_seeds,
        pending_candidates,
        save_glossary,
        save_user_seeds,
    )
    from .ingestion import PyMuPDFBackend
    from .schemas.glossary import DomainProfile

    def _from_cli(name: str) -> bool:
        return getattr(ctx.get_parameter_source(name), "name", None) == "COMMANDLINE"

    kw: dict[str, object] = {}
    if _from_cli("domain"):
        kw["layout"] = {"domains": _parse_domains(domain)}
    elif "TECHBOOK_LAYOUT__DOMAINS" not in os.environ:
        kw["layout"] = {"domains": ["electrical"]}
    if _from_cli("source_lang"):
        kw["source_lang"] = _check_source_lang(source_lang)
    settings = Settings(**kw)  # type: ignore[arg-type]
    domains = list(settings.layout.domains)
    resolved_lang = settings.source_lang
    if resolved_lang == "auto":
        from .languages import detect_pdf_source_lang

        resolved_lang = detect_pdf_source_lang(pdf)
        typer.echo(f"kaynak dil algılandı: {resolved_lang}")
    ir = PyMuPDFBackend().analyze(pdf)
    ir = ir.model_copy(update={"source_lang": resolved_lang})
    cands = extract_candidates(ir, domains)
    profile = DomainProfile(domain=domains[0], rule_profiles=domains)
    base = load_glossary(out) if out.exists() else None
    g = build_glossary(cands, profile, seed=load_seeds(domains, user_dir=seed_dir), base=base)
    if reviewed is not None:
        g, rep = import_reviewed(reviewed, g)
        typer.echo(f"onaylı: +{len(rep.added)} yeni, {len(rep.updated)} güncellendi, {len(rep.errors)} hata")
        for err in rep.errors:
            typer.echo(f"  ! {err}", err=True)
    if translate:
        tr = LLMTermTranslator(settings.active_profile, source_lang=resolved_lang)
        g = build_glossary(cands, profile, base=g, translator=tr, max_terms=max_terms,
                           batch_size=settings.glossary.batch_size)
    save_glossary(g, out)
    if save_seed:
        dom = seed_domain or domains[0]
        try:
            n, path = save_user_seeds(g, dom, user_dir=seed_dir)
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
        typer.echo(f"kalıcı tohum sözlük: {n} onaylı terim → {path}")
    todo = pending_candidates(cands, g)
    typer.echo(f"{len(cands)} aday, sözlükte {len(g.entries)} terim, karşılıksız {len(todo)} → {out}")
    if pack is not None:
        export_candidates(todo, profile, pack.with_suffix(".json"), draft=g)
        examples = [e for e in g.entries if e.locked][:12]
        pack.write_text(build_prompt_pack(todo, profile, examples, draft=g), encoding="utf-8")
        typer.echo(f"prompt paketi → {pack} (+ {pack.with_suffix('.json').name})")


def _check_source_lang(value: str) -> str:
    from .languages import SOURCE_LANG_OPTIONS

    if value not in SOURCE_LANG_OPTIONS:
        raise typer.BadParameter(f"--source-lang: {' | '.join(SOURCE_LANG_OPTIONS)}")
    return value


def _parse_domains(raw: str) -> list[str]:
    domains = [d.strip() for d in raw.split(",") if d.strip()]
    if not domains:
        raise typer.BadParameter("--domain en az bir geçerli alan içermeli")
    return domains


def _work_dir(pdf: Path, work_dir: Path | None) -> Path:
    from .config import Settings

    return work_dir or Settings().work_dir / pdf.stem


@app.command()
def translate(
    ctx: typer.Context,
    pdf: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Kaynak PDF")],
    out: Annotated[Path | None, typer.Option("-o", "--out", help="Çıktı PDF (varsayılan: <work_dir>/output.pdf)")] = None,
    bilingual: Annotated[bool, typer.Option("--bilingual", help="Yan yana: sol orijinal, sağ Türkçe")] = False,
    pages: Annotated[str | None, typer.Option(help="Yalnızca bu sayfalar (1 tabanlı): 1-3,5")] = None,
    domain: Annotated[str, typer.Option(help="Alanlar, virgülle: electrical,mechanical")] = "electrical",
    glossary_path: Annotated[Path | None, typer.Option("--glossary", help="Kitap sözlüğü JSON (yoksa tohum sözlükler)")] = None,
    profile: Annotated[str | None, typer.Option(help="LLM profili: local | api")] = None,
    fake: Annotated[bool, typer.Option("--fake", help="LLM'siz sahte çevirmen (test/önizleme)")] = False,
    keep_all: Annotated[bool, typer.Option("--keep-all", help="--pages ile seçilmeyen sayfaları da (çevrilmeden) çıktıya koy")] = False,
    review: Annotated[Path | None, typer.Option(help="needs_review.json yolu (varsayılan: <work_dir>/needs_review.json)")] = None,
    resume: Annotated[bool, typer.Option("--resume", help="Checkpoint'leri kullan, yalnızca eksik/bayat adımları çalıştır")] = False,
    retry_failed: Annotated[bool, typer.Option("--retry-failed", help="--resume ile: doğrulamadan geçemeyen (FAILED) birimleri önbelleksiz yeniden çevir")] = False,
    work_dir: Annotated[Path | None, typer.Option("--work-dir", help="Checkpoint dizini (varsayılan: .techbook_tr/<kitap adı>)")] = None,
    preview: Annotated[Path | None, typer.Option(help="Tüm çıktı sayfaları için PNG önizleme dizini")] = None,
    qa_pages: Annotated[str | None, typer.Option("--qa-pages", help="QA raporunda ayrıca görseli istenen sayfalar: 1-3,7")] = None,
    ocr: Annotated[str, typer.Option("--ocr", help="Taranmış sayfalar: auto (SCANNED/görünmez katmanlı MIXED) | always | off")] = "auto",
    min_quality: Annotated[float | None, typer.Option("--min-quality", min=0, max=100, help="Kalite hedefi (0-100, varsayılan 95): belge skoru altında kalırsa 'kalite uyarılı' biter (PDF yine üretilir)")] = None,
    translate_tables: Annotated[bool, typer.Option("--translate-tables/--no-translate-tables", help="Tablo başlık/açıklama hücrelerini kendi hücrelerinde çevir (sayı/kod hücreleri ve çizgiler korunur)")] = True,
    translate_images: Annotated[bool, typer.Option("--translate-images/--no-translate-images", help="Gömülü raster şekil/diyagramlardaki açıklamaları görselde çevir (şema kodları, değerler, dikey yazı ve telif dokunulmaz; taranmış sayfalardaki şekil kırpıkları da işlenir)")] = False,
    auto_glossary: Annotated[bool | None, typer.Option("--auto-glossary/--no-auto-glossary", help="Kitapta karşılığı olmayan yeni terimleri LLM ile otomatik çevirip sözlüğe ekle")] = None,
    max_glossary_terms: Annotated[int | None, typer.Option("--max-glossary-terms", min=0, help="Otomatik çevrilecek en fazla yeni terim (varsayılan 150)")] = None,
    pause_after_glossary: Annotated[bool, typer.Option("--pause-after-glossary", help="Analiz + sözlükten sonra dur; glossary.json'u düzenleyip --resume ile devam et")] = False,
    seed_dir: Annotated[Path | None, typer.Option(help="Kalıcı kullanıcı tohum sözlük dizini (varsayılan ~/.techbook_tr/seeds)")] = None,
    source_lang: Annotated[str, typer.Option("--source-lang", help="Kaynak dil: auto | en | zh | ja | de (varsayılan auto: PDF'ten algılanır)")] = "auto",
) -> None:
    """PDF'i Türkçeye çevirir: düzen korunur, şekil/kod/formül dokunulmaz.

    Checkpoint'ler <work_dir> altına yazılır; `--resume` ile yalnızca eksik adımlar çalışır,
    düzenlenen glossary.json / needs_review.json LLM'e gitmeden uygulanır.
    `--pause-after-glossary`: sözlük hazır olunca durur; devam için bayraksız `--resume`.
    """
    import os
    import time

    import pymupdf

    from .config import Settings
    from .glossary import BookGlossaryBuilder, FakeTermTranslator, LLMTermTranslator, load_glossary
    from .progress import AwaitingGlossary, EventKind, ProgressEvent, Stage
    from .reconstruction import parse_pages, translate_pdf
    from .schemas import TranslationUnit
    from .schemas.glossary import Glossary
    from .translation import (
        FakeTranslator,
        LLMTranslator,
        ModelRouter,
        TranslationCache,
        Translator,
    )

    def from_cli(name: str) -> bool:
        return getattr(ctx.get_parameter_source(name), "name", None) == "COMMANDLINE"

    if from_cli("ocr") and ocr not in ("auto", "always", "off"):
        raise typer.BadParameter("--ocr: auto | always | off")
    base_settings = Settings()
    layout_upd: dict[str, object] = {}
    if from_cli("domain"):
        layout_upd["domains"] = _parse_domains(domain)
    elif "TECHBOOK_LAYOUT__DOMAINS" not in os.environ:
        layout_upd["domains"] = ["electrical"]
    if from_cli("translate_tables"):
        layout_upd["translate_tables"] = translate_tables
    upd: dict[str, object] = {}
    if layout_upd:
        upd["layout"] = base_settings.layout.model_copy(update=layout_upd)
    if from_cli("source_lang"):
        upd["source_lang"] = _check_source_lang(source_lang)
    if from_cli("ocr"):
        upd["ocr"] = base_settings.ocr.model_copy(update={"mode": ocr})
    if from_cli("translate_images"):
        upd["media"] = base_settings.media.model_copy(update={"translate_images": translate_images})
    if min_quality is not None:
        upd["quality"] = base_settings.quality.model_copy(update={"min_score": min_quality})
    if profile:
        upd["profile"] = profile
    gl_upd: dict[str, object] = {}
    if auto_glossary is not None:
        gl_upd["auto"] = auto_glossary
    if max_glossary_terms is not None:
        gl_upd["max_terms"] = max_glossary_terms
    if gl_upd:
        upd["glossary"] = base_settings.glossary.model_copy(update=gl_upd)
    settings = Settings.model_validate({**base_settings.model_dump(), **{
        k: v.model_dump() if hasattr(v, "model_dump") else v for k, v in upd.items()
    }})
    domains = list(settings.layout.domains)
    with pymupdf.open(pdf) as d:
        page_list = parse_pages(pages, d.page_count)
        extra = parse_pages(qa_pages, d.page_count) or []
    wd = _work_dir(pdf, work_dir)
    gs = settings.glossary
    gl_lang = None if settings.source_lang == "auto" else settings.source_lang  # auto: pipeline çözer
    # --resume: work_dir/glossary.json (kullanıcı düzenlemesi) önceliklidir
    builder = BookGlossaryBuilder(
        domains, auto=gs.auto, max_terms=gs.max_terms, batch_size=gs.batch_size,
        base=load_glossary(glossary_path) if glossary_path else None,
        translator=FakeTermTranslator(fallback=lambda s: f"tr-{s.casefold()}") if fake else None,
        translator_factory=None if fake else (lambda: LLMTermTranslator(
            settings.active_profile, source_lang=gl_lang or "en")),
        user_seed_dir=seed_dir, source_lang=gl_lang)
    if fake:
        book_g: list[Glossary] = []

        def fake_fn(u: TranslationUnit) -> str:  # sözlük hedeflerini ekler: terim denetimi geçer
            if not book_g:
                book_g.append(load_glossary(wd / "glossary.json"))
            g = book_g[0]
            targets = [e.target or e.source for t in u.active_terms if (e := g.lookup(t))]
            return f"TR: {u.masked_text}" + (f" ({', '.join(targets)})" if targets else "")

        translator: Translator = FakeTranslator(fn=fake_fn)
    else:
        translator = LLMTranslator(ModelRouter(settings.active_profile),
                                   cache=TranslationCache(settings.cache_path))
    last = [0.0]

    def on_progress(ev: ProgressEvent) -> None:  # sözlük ilerlemesi konsola (en çok 2 sn'de bir)
        if ev.stage is not Stage.GLOSSARY or not ev.message:
            return
        if ev.kind is EventKind.ACTIVITY and time.monotonic() - last[0] < 2.0:
            return
        last[0] = time.monotonic()
        if ev.kind is not EventKind.ACTIVITY or ev.done:
            typer.echo(f"  {ev.message}")

    try:
        s = translate_pdf(pdf, out, translator=translator, domains=domains,
                          pages=page_list, bilingual=bilingual, keep_all_pages=keep_all,
                          settings=settings, review_path=review, resume=resume, preview_dir=preview,
                          work_dir=wd, qa_pages=extra, echo=typer.echo, progress=on_progress,
                          glossary_builder=builder, pause_after_glossary=pause_after_glossary,
                          retry_failed=retry_failed)
    except AwaitingGlossary as aw:
        typer.echo(f"Sözlük hazır ({aw.entries} terim): {aw.glossary_path}")
        typer.echo("İnceleyip düzenleyin, sonra çeviriyi başlatın: "
                   f"techbook-tr translate \"{pdf}\" --resume"
                   + (f" --work-dir \"{work_dir}\"" if work_dir else ""))
        raise typer.Exit(0) from None
    finally:
        close_tr = getattr(translator, "close", None)
        if callable(close_tr):
            close_tr()
    _print_summary(s)
    if s.previews:
        typer.echo(f"önizleme: {len(s.previews)} PNG → {preview}")


def collect_batch_pdfs(inputs: list[Path]) -> list[Path]:
    """PDF dosyalarını ve klasörlerdeki `*.pdf` dosyalarını (alfabetik) sıralı, tekrarsız listeler."""
    out: list[Path] = []
    seen: set[Path] = set()
    for item in inputs:
        found = sorted((c for c in item.iterdir() if c.is_file() and c.suffix.lower() == ".pdf"),
                       key=lambda c: c.name.casefold()) if item.is_dir() else [item]
        for c in found:
            key = c.resolve()
            if key not in seen:
                seen.add(key)
                out.append(c)
    return out


def _precheck_pdf(pdf: Path) -> None:
    """Açılamayan/bozuk PDF'i çeviri sürecini başlatmadan tek satırlık hatayla reddeder."""
    import pymupdf

    try:
        with pymupdf.open(pdf) as d:
            if d.page_count < 1:
                raise ValueError("sayfa yok")
    except Exception as exc:
        raise RuntimeError(f"PDF açılamadı ({pdf.name}): {str(exc).splitlines()[0] if str(exc) else exc.__class__.__name__}") from exc


def _run_translate(argv: list[str]) -> int:
    """Tek kitabı ayrı süreçte çevirir (VRAM/bellek her kitap sonunda serbest kalır, hata yalıtılır)."""
    import subprocess
    import sys

    cmd = [sys.executable, "-c", "from techbook_tr.cli import app; app()", "translate", *argv]
    return subprocess.run(cmd, check=False).returncode


@app.command()
def batch(
    inputs: Annotated[list[Path], typer.Argument(exists=True, help="PDF dosyaları ve/veya PDF klasörleri (klasörde *.pdf alfabetik sırayla)")],
    out_dir: Annotated[Path | None, typer.Option("--out-dir", help="Çıktı klasörü: <ad>_tr.pdf (varsayılan: her kitabın çalışma klasörü)")] = None,
    domain: Annotated[str | None, typer.Option(help="Alanlar, virgülle")] = None,
    bilingual: Annotated[bool, typer.Option("--bilingual", help="Yan yana çift dilli")] = False,
    profile: Annotated[str | None, typer.Option(help="LLM profili: local | api")] = None,
    fake: Annotated[bool, typer.Option("--fake", help="LLM'siz sahte çevirmen (test/önizleme)")] = False,
    resume: Annotated[bool, typer.Option("--resume", help="Her kitapta checkpoint'leri kullan")] = False,
    ocr: Annotated[str | None, typer.Option("--ocr", help="auto | always | off")] = None,
    source_lang: Annotated[str | None, typer.Option("--source-lang", help="auto | en | de | zh | ja")] = None,
    min_quality: Annotated[float | None, typer.Option("--min-quality", min=0, max=100)] = None,
    translate_tables: Annotated[bool | None, typer.Option("--translate-tables/--no-translate-tables")] = None,
    translate_images: Annotated[bool | None, typer.Option("--translate-images/--no-translate-images")] = None,
    auto_glossary: Annotated[bool | None, typer.Option("--auto-glossary/--no-auto-glossary")] = None,
    max_glossary_terms: Annotated[int | None, typer.Option("--max-glossary-terms", min=0)] = None,
    stop_on_error: Annotated[bool, typer.Option("--stop-on-error", help="İlk hatada dur (varsayılan: sıradaki kitaba geç)")] = False,
) -> None:
    """Birden çok PDF'i ortak ayarlarla SIRAYLA çevirir (8 GB VRAM: paralel değil).

    Bir kitap hata verirse özete yazılır ve sıradaki kitaba geçilir; sonda özet tablosu basılır.
    Herhangi bir kitap başarısızsa çıkış kodu 1'dir.
    """
    import json
    import time

    if source_lang is not None:
        _check_source_lang(source_lang)
    if ocr is not None and ocr not in ("auto", "always", "off"):
        raise typer.BadParameter("--ocr: auto | always | off")
    pdfs = collect_batch_pdfs(inputs)
    if not pdfs:
        raise typer.BadParameter("hiç PDF bulunamadı")
    common: list[str] = []
    for flag, val in (("--domain", domain), ("--profile", profile), ("--ocr", ocr),
                      ("--source-lang", source_lang),
                      ("--min-quality", None if min_quality is None else str(min_quality)),
                      ("--max-glossary-terms", None if max_glossary_terms is None else str(max_glossary_terms))):
        if val is not None:
            common += [flag, val]
    for on, off, val in (("--translate-tables", "--no-translate-tables", translate_tables),
                         ("--translate-images", "--no-translate-images", translate_images),
                         ("--auto-glossary", "--no-auto-glossary", auto_glossary)):
        if val is not None:
            common.append(on if val else off)
    for flag, on in (("--bilingual", bilingual), ("--fake", fake), ("--resume", resume)):
        if on:
            common.append(flag)
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for i, pdf in enumerate(pdfs, 1):
        typer.echo(f"\n[{i}/{len(pdfs)}] {pdf.name}")
        argv = [str(pdf), *common]
        if out_dir:
            argv += ["-o", str(out_dir / f"{pdf.stem}_tr.pdf")]
        t0 = time.monotonic()
        try:
            _precheck_pdf(pdf)
            code = _run_translate(argv)
        except Exception as exc:  # noqa: BLE001 — bir kitap diğerlerini durdurmasın
            typer.echo(f"  HATA: {exc}", err=True)  # tek satır; traceback basılmaz
            code = 1
        wd = _work_dir(pdf, None)
        score: float | None = None
        qj = wd / "quality.json"
        if qj.exists():
            try:
                score = float(json.loads(qj.read_text(encoding="utf-8")).get("score"))
            except (ValueError, TypeError, OSError):
                score = None
        rows.append({"pdf": pdf.name, "ok": code == 0, "code": code, "seconds": time.monotonic() - t0,
                     "score": score})
        if code != 0 and stop_on_error:
            break
    done = len(rows)
    typer.echo("\nToplu çeviri özeti")
    typer.echo(f"{'#':>3}  {'Kitap':<44} {'Durum':<8} {'Kalite':>7} {'Süre':>9}")
    for n, r in enumerate(rows, 1):
        name = str(r["pdf"])
        name = name if len(name) <= 44 else name[:41] + "..."
        sc = f"{r['score']:.1f}" if isinstance(r["score"], float) else "-"
        sec = int(float(r["seconds"]))  # type: ignore[arg-type]
        typer.echo(f"{n:>3}  {name:<44} {'TAMAM' if r['ok'] else 'HATA':<8} {sc:>7} {sec // 60:>3}d {sec % 60:02d}s")
    failed = [r for r in rows if not r["ok"]]
    skipped = len(pdfs) - done
    typer.echo(f"Toplam {len(pdfs)} kitap: {done - len(failed)} tamam, {len(failed)} hata"
               + (f", {skipped} atlandı (--stop-on-error)" if skipped else ""))
    if failed:
        raise typer.Exit(1)


def _print_summary(s: object) -> None:
    from .reconstruction import TranslateSummary

    assert isinstance(s, TranslateSummary)
    totals = ", ".join(f"{k}={v}" for k, v in s.qa.totals.items()) or "sorun yok"
    if s.reused:
        typer.echo(f"checkpoint'ten: {', '.join(s.reused)}")
    typer.echo(f"{len(s.pages)} sayfa, {s.units} birim: {s.translated} çevrildi, {s.failed} incelemede, "
               f"LLM'e giden {s.llm_units}, sözlükten güncellenen {s.retargeted} → {s.out}")
    typer.echo(f"QA: {'GEÇTİ' if s.qa.passed else 'HATA VAR'} ({totals}) → {s.qa_html}")
    if s.quality is not None:
        q = s.quality
        typer.echo(f"Kalite: {q.score:.1f}/100 ({q.band}), hedef ≥ {q.threshold:.0f} — "
                   + ("hedefler sağlandı" if q.passed else "KALİTE UYARILI (PDF üretildi)"))
        for w in q.warnings:
            typer.echo(f"  ⚠ {w}")
        if q.auto_accepted:
            typer.echo(f"  ikinci kontrol: {q.auto_accepted} birim otomatik kabul edildi")
        if q.deepl.units_translated:
            typer.echo(f"  DeepL: {q.deepl.units_translated} birim, {q.deepl.chars_used_run} karakter")
    if s.pending_review:
        typer.echo(f"inceleme bekleyen {s.pending_review} madde: {s.review_path}")


@app.command()
def review(
    pdf: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Kaynak PDF")],
    work_dir: Annotated[Path | None, typer.Option("--work-dir", help="Checkpoint dizini")] = None,
    accept_all: Annotated[bool, typer.Option("--accept-all", help="Bekleyen ve çevirisi olan maddeleri kabul et")] = False,
    keep_source_all: Annotated[bool, typer.Option("--keep-source-all", help="Bekleyen maddelerde orijinal kalsın")] = False,
    show: Annotated[int, typer.Option(help="Listelenecek en fazla bekleyen madde")] = 20,
) -> None:
    """needs_review.json özetini gösterir; toplu karar verebilir (sonra `translate --resume`)."""
    from .schemas.review import ReviewDecision
    from .translation import load_needs_review

    path = _work_dir(pdf, work_dir) / "needs_review.json"
    if not path.exists():
        typer.echo(f"inceleme dosyası yok: {path}", err=True)
        raise typer.Exit(1)
    rf = load_needs_review(path)
    if accept_all or keep_source_all:
        n = 0
        for i in rf.pending:
            if keep_source_all:
                i.decision = ReviewDecision.KEEP_SOURCE
            elif i.current_translation:
                i.decision = ReviewDecision.ACCEPT
            else:
                continue
            n += 1
        from .fsutil import atomic_write_text

        atomic_write_text(path, rf.model_dump_json(indent=2))
        typer.echo(f"{n} maddeye karar yazıldı → {path}")
    counts: dict[str, int] = {}
    for i in rf.items:
        counts[i.decision.value] = counts.get(i.decision.value, 0) + 1
    typer.echo(f"{len(rf.items)} madde: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    for i in rf.pending[:show]:
        src = i.source_text.replace("\n", " ")[:90]
        typer.echo(f"  [{i.unit_id}] s.{i.page_index + 1} {','.join(r.value for r in i.reasons)}: {src}")
    if rf.pending:
        typer.echo("Karar: decision = accept | edited (+edited_translation) | keep_source; "
                   "sonra `techbook-tr translate ... --resume`")


@app.command()
def qa(
    pdf: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Kaynak PDF")],
    work_dir: Annotated[Path | None, typer.Option("--work-dir", help="Checkpoint dizini")] = None,
    qa_pages: Annotated[str | None, typer.Option("--qa-pages", help="Ayrıca görseli istenen sayfalar: 1-3,7")] = None,
) -> None:
    """Son çevirinin QA raporunu (JSON + HTML) LLM'siz yeniden üretir."""
    import json

    import pymupdf

    from .config import Settings
    from .reconstruction import parse_pages, translate_pdf

    wd = _work_dir(pdf, work_dir)
    state_path = wd / "state.json"
    if not state_path.exists():
        typer.echo(f"checkpoint yok: {wd} (önce `techbook-tr translate`)", err=True)
        raise typer.Exit(1)
    st = json.loads(state_path.read_text(encoding="utf-8")).get("render") or {}
    opts, domains = st.get("options") or {}, st.get("domains") or ["electrical"]
    with pymupdf.open(pdf) as d:
        extra = parse_pages(qa_pages, d.page_count) or []
    try:
        out = wd / opts["out"] if opts.get("out") else None  # göreli ise work_dir'e göre
        qa_settings = Settings(
            layout={"domains": domains,
                    "translate_tables": bool(opts.get("translate_tables", True))},
            ocr={"mode": opts.get("ocr", "auto")},
            media={"translate_images": bool(opts.get("translate_images"))},
            source_lang=opts.get("source_lang", "auto"),
        )
        s = translate_pdf(pdf, out, translator=None,
                          domains=domains, pages=opts.get("pages"),
                          bilingual=bool(opts.get("bilingual")),
                          keep_all_pages=bool(opts.get("keep_all")),
                          settings=qa_settings,
                          resume=True,
                          work_dir=wd, qa_pages=extra, force_qa=True, echo=typer.echo)
    except RuntimeError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc
    _print_summary(s)


def _attach_owned_ollama(pid: int) -> int | None:
    """Windows'ta harici Ollama sürecini Job Object'e bağlar: bu süreç ölünce OS kapatır."""
    import sys

    if pid <= 0 or sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    PROCESS_SET_QUOTA = 0x0100
    PROCESS_TERMINATE = 0x0001
    JOB_EXTENDED_LIMIT_INFO = 9
    KILL_ON_JOB_CLOSE = 0x2000

    class _IoCounters(ctypes.Structure):
        _fields_ = [(n, ctypes.c_uint64) for n in (
            "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
            "ReadTransferCount", "WriteTransferCount", "OtherTransferCount",
        )]

    class _BasicLimit(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _ExtendedLimit(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _BasicLimit),
            ("IoInfo", _IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    k32 = ctypes.windll.kernel32
    # 64-bit Windows'ta HANDLE'lar 32-bit int'e kırpılmasın
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    job = k32.CreateJobObjectW(None, None)
    if not job:
        return None
    info = _ExtendedLimit()
    info.BasicLimitInformation.LimitFlags = KILL_ON_JOB_CLOSE
    if not k32.SetInformationJobObject(job, JOB_EXTENDED_LIMIT_INFO,
                                       ctypes.byref(info), ctypes.sizeof(info)):
        k32.CloseHandle(job)
        return None
    proc = k32.OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, False, pid)
    if not proc:
        k32.CloseHandle(job)
        return None
    try:
        if not k32.AssignProcessToJobObject(job, proc):
            k32.CloseHandle(job)
            return None
    finally:
        k32.CloseHandle(proc)
    return int(job)


def _release_owned_ollama(job_handle: int | None, model: str,
                          api_base: str = "http://127.0.0.1:11434") -> None:
    """Önce Ollama VRAM'ini boşaltır, sonra Job Object'i kapatarak süreci sonlandırır."""
    import json
    import sys
    import urllib.request

    if job_handle is None or sys.platform != "win32":
        return
    try:
        body = json.dumps({"model": model, "keep_alive": 0}).encode("utf-8")
        req = urllib.request.Request(f"{api_base.rstrip('/')}/api/generate", data=body,
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=1.5):
            pass
    except Exception:  # noqa: BLE001
        pass
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.windll.kernel32
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle(job_handle)


@app.command()
def web(
    host: Annotated[str, typer.Option(help="Dinlenecek adres (varsayılan yalnızca bu bilgisayar)")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port")] = 8000,
    data_dir: Annotated[Path | None, typer.Option("--data-dir", help="İş kayıtları + dosyalar (varsayılan: .techbook_tr/web)")] = None,
    fake: Annotated[bool, typer.Option("--fake", help="LLM'siz demo çevirmen (arayüzü denemek için)")] = False,
    fake_delay: Annotated[float, typer.Option("--fake-delay", help="--fake: paket başına yapay gecikme (sn)")] = 0.8,
    open_browser: Annotated[bool, typer.Option("--open/--no-open", help="Tarayıcıyı otomatik aç")] = True,
    allow_remote: Annotated[bool, typer.Option("--allow-remote", help="127.0.0.1 dışındaki adresi dinlemeye izin ver (kimlik doğrulama YOK)")] = False,
    owned_ollama_pid: Annotated[int | None, typer.Option("--owned-ollama-pid", hidden=True)] = None,
) -> None:
    """Yerel web arayüzü: http://127.0.0.1:8000 (Redis/Docker/Node gerekmez)."""
    import ipaddress
    import threading
    import urllib.request
    import webbrowser

    try:
        import uvicorn

        from .web import create_app
        from .web.jobs import demo_term_translator_factory, demo_translator_factory
    except ImportError as exc:  # pragma: no cover — ekstra kurulmamış
        typer.echo(f"web bağımlılıkları eksik ({exc.name}): pip install -e \".[web]\"", err=True)
        raise typer.Exit(1) from exc
    try:
        loopback = host == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = False
    if not loopback and not allow_remote:
        typer.echo(f"{host} ağa açık bir adres; arayüzde kimlik doğrulama yok. "
                   "Bilerek istiyorsanız --allow-remote ekleyin.", err=True)
        raise typer.Exit(2)
    from .config import Settings

    s = Settings()
    application = create_app(data_dir,
                             translator_factory=demo_translator_factory(fake_delay) if fake else None,
                             term_translator_factory=demo_term_translator_factory(fake_delay / 4)
                             if fake else None,
                             demo=fake,
                             allowed_hosts=["*"] if allow_remote else None)
    disp_host = "127.0.0.1" if host in ("0.0.0.0", "::") else (f"[{host}]" if ":" in host else host)
    url = f"http://{disp_host}:{port}"
    typer.echo(f"TechnicalBookTranslator-TR web → {url}  (durdurmak için Ctrl+C)")
    if fake:
        typer.echo("DEMO modu: LLM çağrılmaz, çeviriler 'TR: …' önekli sahte metindir.")

    ollama_job = _attach_owned_ollama(owned_ollama_pid) if owned_ollama_pid else None
    stop_open = threading.Event()
    if open_browser:
        def _wait_and_open() -> None:
            for _ in range(40):
                if stop_open.wait(0.25):
                    return
                try:
                    with urllib.request.urlopen(f"{url}/api/meta", timeout=0.8) as resp:
                        if resp.status == 200:
                            webbrowser.open(url)
                            return
                except Exception:  # noqa: BLE001
                    continue

        threading.Thread(target=_wait_and_open, name="open-browser", daemon=True).start()
    try:
        uvicorn.run(application, host=host, port=port, log_level="warning",
                    timeout_graceful_shutdown=3)
    finally:
        stop_open.set()
        local_model = s.profiles["local"].fast_model.split("/", 1)[-1]
        _release_owned_ollama(ollama_job, local_model,
                              s.profiles["local"].api_base or "http://127.0.0.1:11434")


@app.command("deepl-test")
def deepl_test() -> None:
    """DeepL bağlantı denemesi: anahtar (TECHBOOK_DEEPL__API_KEY), kota ve yer tutucu korunumu.

    Anahtarı ekrana yazmaz. Kısa bir deneme cümlesi DeepL'e gider (≈60 karakter kota).
    """
    from .config import Settings
    from .quality import DeepLClient, DeepLError

    cfg = Settings().deepl
    if not cfg.active:
        typer.echo("DeepL kapalı: TECHBOOK_DEEPL__API_KEY tanımlı değil (yeni pencere açtınız mı?).", err=True)
        raise typer.Exit(1)
    client = DeepLClient(cfg)
    try:
        client.load_usage()
        if not client.enabled:
            typer.echo(f"DeepL kullanılamıyor: {client.disabled_reason}", err=True)
            raise typer.Exit(1)
        typer.echo(f"sunucu: {client.base_url}")
        used = client.usage_report()
        if used.character_limit:
            typer.echo(f"kota: {used.character_count or 0:,}/{used.character_limit:,} karakter")
        sample = "Connect the wire to <REF_001> and set the gap to <UNIT_002>."
        try:
            out = client.translate_masked([sample], "en")[0]
        except DeepLError as exc:
            typer.echo(f"çeviri hatası: {exc}", err=True)
            raise typer.Exit(1) from None
        kept = "<REF_001>" in out and "<UNIT_002>" in out
        typer.echo(f"deneme çevirisi: {out}")
        typer.echo("yer tutucular korundu: " + ("evet ✓" if kept else "HAYIR ✗"))
        if not kept:
            raise typer.Exit(2)
        typer.echo("DeepL bağlantısı çalışıyor.")
    finally:
        client.close()


@app.command()
def clean(
    mode: Annotated[str, typer.Option("--mode", help="Temizlik kapsamı: artifacts (yalnızca başarıyla biten işlerin ara dosyaları) | cache (yalnızca LLM önbelleği cache.sqlite) | all (tüm bitmiş işler + önbellek)")] = "artifacts",
    data_dir: Annotated[Path | None, typer.Option("--data-dir", help="Web iş dizini (varsayılan: .techbook_tr/web)")] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Silmeden yalnızca ne silineceğini göster")] = False,
) -> None:
    """Eski iş ara dosyalarını ve LLM önbelleğini temizler; kalıcı kişisel sözlüğe dokunmaz."""
    from .config import Settings
    from .web.jobs import JobManager

    mode_map = {"artifacts": "artifacts", "cache": "cache", "all": "all_finished", "all_finished": "all_finished"}
    if mode not in mode_map:
        raise typer.BadParameter("--mode: artifacts | cache | all")
    s = Settings()
    cache_p = s.cache_path if data_dir is None else None
    mgr = JobManager(data_dir or s.work_dir / "web", cache_path=cache_p)
    if dry_run:
        pv = mgr.cleanup_preview(mode_map[mode])  # type: ignore[arg-type]
        for r in pv["jobs"]:
            warn = "  (devam edilemez olur!)" if r["loses_resume"] else ""
            typer.echo(f"  {r['id']} {r['filename']} [{r['status']}] {r['bytes'] / 1048576:.1f} MB{warn}")
        typer.echo(f"Silinecek: {pv['total_bytes'] / 1048576:.1f} MB (önbellek {pv['cache_bytes'] / 1048576:.1f} MB)")
        mgr.store.close()
        raise typer.Exit(0)
    try:
        res = mgr.cleanup_storage(mode=mode_map[mode])  # type: ignore[arg-type]
    except RuntimeError as exc:
        typer.echo(f"Temizlenemedi: {exc}", err=True)
        raise typer.Exit(1) from exc
    finally:
        mgr.store.close()
    mb = res["freed_bytes"] / (1024 * 1024)
    rem = res["storage"]["total_bytes"] / (1024 * 1024)
    typer.echo(
        f"Temizlik tamamlandı ({mode}): {mb:.1f} MB boşaltıldı "
        f"(ara dosyası temizlenen {res['pruned_jobs']}, silinen iş {res['deleted_jobs']}) · "
        f"kalan {rem:.1f} MB"
    )
    typer.echo(f"Kalıcı kişisel sözlüğünüz korundu: {res['storage']['user_seed_dir']}")
