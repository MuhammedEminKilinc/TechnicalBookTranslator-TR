"""`qa_report.json` + tarayıcıda açılan yalın `qa_report.html` ve görsel seçimi."""

from __future__ import annotations

import html
from collections.abc import Sequence
from pathlib import Path

import pymupdf

from ..config import QASettings
from ..schemas.qa import IssueCode, PageQA, QAReport, Severity
from ..schemas.quality import QualityReport
from .gates import PageMapping
from .visual import page_clip, save_diff, save_preview

CODE_TR: dict[IssueCode, str] = {
    IssueCode.PLACEHOLDER_MISSING: "Eksik yer tutucu / sayı",
    IssueCode.PLACEHOLDER_EXTRA: "Fazla yer tutucu / sayı",
    IssueCode.STYLE_TAG_BROKEN: "Bozuk stil etiketi",
    IssueCode.BATCH_TAG_BROKEN: "Bozuk paket etiketi",
    IssueCode.TERM_VIOLATION: "Sözlük ihlali",
    IssueCode.OVERFLOW: "Taşma",
    IssueCode.OVERLAP: "Çakışma",
    IssueCode.FIGURE_COLLISION: "Şekil çakışması",
    IssueCode.MIN_FONT_REACHED: "En küçük yazı boyutu",
    IssueCode.TOFU_GLYPH: "Eksik glif (tofu)",
    IssueCode.UNTRANSLATED: "Çevrilmedi",
    IssueCode.GRAPHICS_CHANGED: "Grafik değişti",
    IssueCode.LOW_CONFIDENCE: "Düşük güven",
}
SEV_TR = {Severity.ERROR: "hata", Severity.WARN: "uyarı", Severity.INFO: "bilgi"}
_RANK = {Severity.ERROR: 100, Severity.WARN: 10, Severity.INFO: 1}


def pick_visual_pages(pages: Sequence[PageQA], extra: Sequence[int] = (), limit: int = 40
                      ) -> list[int]:
    """Önce istenen sayfalar, sonra hata > uyarı > bilgi ağırlığına göre sorunlu sayfalar."""
    scored = sorted(((sum(_RANK[i.severity] for i in p.issues
                          if i.code is not IssueCode.MIN_FONT_REACHED), p.page_index)
                     for p in pages), key=lambda t: (-t[0], t[1]))
    chosen = list(dict.fromkeys(e for e in extra if any(p.page_index == e for p in pages)))
    for score, idx in scored:
        if len(chosen) >= max(limit, len(extra)):
            break
        if score > 0 and idx not in chosen:
            chosen.append(idx)
    return sorted(chosen)


def render_visuals(report: QAReport, source: pymupdf.Document, output: pymupdf.Document,
                   mappings: Sequence[PageMapping], work_dir: Path, *,
                   extra_pages: Sequence[int] = (), settings: QASettings | None = None) -> int:
    """Seçilen sayfalar için `qa/page_NNNN.png` ve `qa/diff_NNNN.png` yazar, rapora bağlar."""
    s = settings or QASettings()
    by_src = {m.source_index: m for m in mappings}
    qa_dir = work_dir / "qa"
    n = 0
    for idx in pick_visual_pages(report.pages, extra_pages, s.max_visual_pages):
        m, pqa = by_src.get(idx), report.page(idx)
        if m is None or pqa is None:
            continue
        src_clip = page_clip(source[idx], 0.0)
        out_clip = page_clip(output[m.output_index], m.x_offset, src_clip.width)
        prev = save_preview(output[m.output_index], out_clip, qa_dir / f"page_{idx + 1:04d}.png",
                            dpi=s.preview_dpi, issues=pqa.issues)
        diff = save_diff(source[idx], src_clip, output[m.output_index], out_clip,
                         qa_dir / f"diff_{idx + 1:04d}.png", dpi=s.preview_dpi, tol=s.pixel_tol)
        pqa.preview_png = prev.relative_to(work_dir).as_posix()
        pqa.diff_png = diff.relative_to(work_dir).as_posix()
        n += 1
    return n


# ---------------------------------------------------------------------- HTML

_CSS = """
body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#f6f7f9;color:#1f2328}
header{background:#fff;border-bottom:1px solid #d8dee4;padding:16px 28px}
h1{font-size:20px;margin:0 0 6px} h2{font-size:16px;margin:0}
main{padding:20px 28px;max-width:1400px}
.meta{color:#57606a;font-size:13px}
.badge{display:inline-block;padding:2px 10px;border-radius:12px;font-weight:600;font-size:13px}
.pass{background:#dafbe1;color:#116329}.fail{background:#ffebe9;color:#a40e26}
.cards{display:flex;gap:12px;flex-wrap:wrap;margin:16px 0}
.card{background:#fff;border:1px solid #d8dee4;border-radius:8px;padding:10px 14px;min-width:120px}
.card b{display:block;font-size:22px}
table{border-collapse:collapse;background:#fff;width:100%;font-size:13px}
th,td{border-bottom:1px solid #eaeef2;padding:6px 8px;text-align:left;vertical-align:top}
th{background:#f6f8fa}
.error{color:#a40e26;font-weight:600}.warn{color:#9a6700;font-weight:600}.info{color:#0550ae}
section.page{background:#fff;border:1px solid #d8dee4;border-radius:8px;margin:16px 0;padding:14px}
.imgs{display:flex;gap:12px;flex-wrap:wrap;margin-top:10px}
.imgs figure{margin:0;flex:1 1 420px}.imgs img{width:100%;border:1px solid #d8dee4}
figcaption{font-size:12px;color:#57606a}
nav a{margin-right:8px;font-size:13px}
code{font-size:12px}
"""


def _issue_rows(p: PageQA) -> str:
    rows = []
    for i in p.issues:
        sev = i.severity.value
        rows.append(f"<tr><td class='{sev}'>{SEV_TR[i.severity]}</td>"
                    f"<td>{html.escape(CODE_TR.get(i.code, i.code.value))}</td>"
                    f"<td><code>{html.escape(i.block_id or '')}</code></td>"
                    f"<td>{html.escape(i.message)}</td></tr>")
    return "".join(rows)


def _quality_html(q: QualityReport) -> str:
    badge = "pass" if q.passed else "fail"
    warns = "".join(f"<li>{html.escape(w)}</li>" for w in q.warnings)
    notes = "".join(f"<li>{html.escape(n)}</li>" for n in q.notes)
    show = [p for p in q.pages if p.showcase]
    srows = "".join(
        f"<tr><td>s.{p.page_index + 1}</td><td>{p.score:.1f}</td><td>{p.target:.0f}</td>"
        f"<td class='{'info' if p.met else 'error'}'>{'✓' if p.met else '✗'}</td></tr>"
        for p in show if p.target is not None)
    worst = "".join(
        f"<tr><td>s.{u.page_index + 1}</td><td><code>{html.escape(u.unit_id)}</code></td>"
        f"<td>{u.total:.0f}</td><td>{html.escape(u.note or '')}</td></tr>" for u in q.worst_units)
    deepl = ""
    if q.deepl.enabled:
        deepl = (f"<p class='meta'>DeepL: bu çalıştırmada {q.deepl.chars_used_run} karakter, "
                 f"{q.deepl.units_translated} birim"
                 + (f"; kota {q.deepl.character_count}/{q.deepl.character_limit}"
                    if q.deepl.character_limit else "")
                 + (f" ({html.escape(q.deepl.disabled_reason)})" if q.deepl.disabled_reason else "")
                 + "</p>")
    return (f"<h2>Kalite skoru <span class='badge {badge}'>{q.score:.1f} / 100 · "
            f"{html.escape(q.band)}</span></h2>"
            f"<p class='meta'>Hedef ≥ {q.threshold:.0f} · metin kalitesi {q.text_score:.1f} "
            f"(kalanı yerleşim cezası) · {q.units} birim · çözülmemiş inceleme "
            f"{q.unresolved} (%{q.unresolved_ratio * 100:.1f}) · otomatik kabul {q.auto_accepted} · "
            f"hakemden geçen {q.judged_units}</p>"
            + (f"<h3>Uyarı noktaları</h3><ul>{warns}</ul>" if warns else "")
            + (f"<ul class='meta'>{notes}</ul>" if notes else "")
            + (f"<h3>Vitrin sayfaları (kapak, ilk sayfalar, bölüm başları)</h3><table><tr><th>Sayfa"
               f"</th><th>Skor</th><th>Hedef</th><th></th></tr>{srows}</table>" if srows else "")
            + (f"<h3>En düşük skorlu birimler</h3><table><tr><th>Sayfa</th><th>Birim</th>"
               f"<th>Skor</th><th>Not</th></tr>{worst}</table>" if worst else "")
            + deepl)


def build_html(report: QAReport, title: str = "QA raporu") -> str:
    status = "<span class='badge pass'>GEÇTİ</span>" if report.passed \
        else "<span class='badge fail'>HATA VAR</span>"
    cards = [("Sayfa", len(report.pages)), ("Birim", report.units),
             ("Çevrildi", report.translated), ("İncelemede", report.failed),
             ("Bekleyen karar", report.pending_review), ("Hata", report.count(Severity.ERROR)),
             ("Uyarı", report.count(Severity.WARN)), ("Bilgi", report.count(Severity.INFO))]
    card_html = "".join(f"<div class='card'>{k}<b>{v}</b></div>" for k, v in cards)
    totals: dict[tuple[IssueCode, Severity], int] = {}
    for i in report.issues:
        totals[(i.code, i.severity)] = totals.get((i.code, i.severity), 0) + 1
    tot_rows = "".join(
        f"<tr><td>{html.escape(CODE_TR.get(c, c.value))}</td><td class='{s.value}'>{SEV_TR[s]}</td>"
        f"<td>{n}</td></tr>" for (c, s), n in sorted(totals.items(), key=lambda t: -t[1]))
    pages_with = [p for p in report.pages if p.issues or p.preview_png]
    nav = "".join(f"<a href='#p{p.page_index + 1}'>s.{p.page_index + 1}</a>" for p in pages_with)
    sections = []
    for p in pages_with:
        imgs = ""
        if p.preview_png:
            imgs += (f"<figure><a href='{html.escape(p.preview_png)}'><img loading='lazy' "
                     f"src='{html.escape(p.preview_png)}'></a><figcaption>Çıktı (sorunlar "
                     f"çerçeveli)</figcaption></figure>")
        if p.diff_png:
            imgs += (f"<figure><a href='{html.escape(p.diff_png)}'><img loading='lazy' "
                     f"src='{html.escape(p.diff_png)}'></a><figcaption>Fark: kırmızı = eklenen, "
                     f"mavi = silinen</figcaption></figure>")
        table = (f"<table><tr><th>Önem</th><th>Kod</th><th>Blok</th><th>Açıklama</th></tr>"
                 f"{_issue_rows(p)}</table>") if p.issues else "<p class='meta'>Sorun yok.</p>"
        sections.append(f"<section class='page' id='p{p.page_index + 1}'><h2>Sayfa "
                        f"{p.page_index + 1} <span class='meta'>({len(p.issues)} sorun)</span></h2>"
                        f"{table}<div class='imgs'>{imgs}</div></section>")
    quality_html = _quality_html(report.quality) if report.quality else ""
    clean = len(report.pages) - sum(1 for p in report.pages if p.issues)
    src = html.escape(report.source_pdf or "")
    out = html.escape(report.output_pdf or "")
    return f"""<!DOCTYPE html>
<html lang="tr"><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>{_CSS}</style></head><body>
<header><h1>{html.escape(title)} {status}</h1>
<div class="meta">Kaynak: {src} &nbsp;·&nbsp; Çıktı: {out} &nbsp;·&nbsp;
süre {report.duration_s:.1f} sn &nbsp;·&nbsp; sorunsuz sayfa: {clean}</div></header>
<main><div class="cards">{card_html}</div>
{quality_html}
<h2>Özet</h2>
<table><tr><th>Sorun</th><th>Önem</th><th>Adet</th></tr>{tot_rows or "<tr><td colspan=3>Sorun yok</td></tr>"}</table>
<p><nav>{nav}</nav></p>
{''.join(sections)}
</main></body></html>
"""


def write_reports(report: QAReport, json_path: Path, html_path: Path) -> tuple[Path, Path]:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_j = json_path.with_suffix(json_path.suffix + ".tmp")
    tmp_j.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    tmp_j.replace(json_path)
    title = f"QA raporu: {Path(report.source_pdf).name}" if report.source_pdf else "QA raporu"
    tmp_h = html_path.with_suffix(html_path.suffix + ".tmp")
    tmp_h.write_text(build_html(report, title), encoding="utf-8")
    tmp_h.replace(html_path)
    return json_path, html_path


__all__ = ["CODE_TR", "build_html", "pick_visual_pages", "render_visuals", "write_reports"]
