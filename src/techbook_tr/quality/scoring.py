"""Birim/sayfa/belge kalite skoru (0-100) ve vitrin hedefleri.

Birim skoru ağırlıkları: bütünlük 30, terim 20, eksiksizlik 20, yabancı yazı
15, hakem 15. Hakem puanı olmayan birimde ağırlıklar kalan bileşenlere orantılı dağıtılır.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from ..config import QualitySettings
from ..schemas.glossary import GlossaryEntry
from ..schemas.qa import QAReport, Severity
from ..schemas.quality import (DeepLUsage, PageScore, QualityReport, UnitScore, quality_band)
from ..schemas.review import ReviewFile
from ..schemas.translation import TranslationResult, TranslationStatus, TranslationUnit
from ..translation.validator import TranslationValidator, ValidationReport, page_of

#: Yerleşim kaynaklı sayfa cezası (vitrin sayfalarında iki katı)
#: Bilgi düzeyi (en küçük punto) neredeyse ceza getirmez: sayfa başına onlarca olabilir
LAYOUT_PENALTY = {Severity.INFO: 0.5, Severity.WARN: 4.0, Severity.ERROR: 15.0}
LAYOUT_CODES = {"overflow", "overlap", "figure_collision", "min_font_reached", "tofu_glyph",
                "graphics_changed", "residual_source"}
MAX_LAYOUT_PENALTY = 30.0
MAX_INFO_PENALTY = 3.0
SHOWCASE_PENALTY_FACTOR = 1.5
FAILED_CAP = 40.0
#: Sızıntılı (çevrilmemiş/uydurma sözcük) birimin sayfa skorundaki en az ağırlığı (kelime)
MIN_LEAK_WORDS = 6
LEAK_CAP = 60.0
TermsFor = Callable[[TranslationUnit], list[GlossaryEntry]]


def _integrity_part(rep: ValidationReport) -> float:
    i = rep.integrity
    if i.empty or i.missing_placeholders or i.extra_placeholders or not i.style_tags_ok:
        return 0.0
    if i.missing_numbers:
        return 40.0
    return 90.0 if i.soft_missing_numbers else 100.0


def score_unit(unit: TranslationUnit, result: TranslationResult, rep: ValidationReport | None,
               q: QualitySettings, *, judge: float | None = None, note: str | None = None
               ) -> UnitScore:
    page = page_of(unit.block_ids[0])
    words = max(1, unit.word_count)
    if result.status in (TranslationStatus.HUMAN_EDITED, TranslationStatus.SKIPPED):
        return UnitScore(unit_id=unit.id, page_index=page, words=words, total=100, integrity=100,
                         terms=100, completeness=100, foreign=100, judge=judge, note=note)
    if rep is None:
        integrity, terms, completeness, foreign = 100.0, 100.0, 100.0, 100.0
        if not result.placeholder_ok:
            integrity = 0.0
        terms = max(0.0, 100.0 - 40.0 * len(result.term_violations))
    else:
        integrity = _integrity_part(rep)
        terms = max(0.0, 100.0 - 40.0 * len(rep.term_violations))
        completeness = 100.0 if rep.length is None else 40.0
        if rep.integrity.empty:
            completeness = 0.0
        foreign = max(0.0, 100.0 - 50.0 * len(rep.foreign_script))
        if rep.foreign_script:
            # Çevrilmeden kalan tek kelimelik başlık/etiket de belge için tam bir kusurdur
            words = max(words, MIN_LEAK_WORDS)
    parts: list[tuple[float, float]] = [
        (q.w_integrity, integrity), (q.w_terms, terms), (q.w_completeness, completeness),
        (q.w_foreign, foreign)]
    if judge is not None:
        parts.append((q.w_judge, judge))
    wsum = sum(w for w, _ in parts) or 1.0
    total = sum(w * v for w, v in parts) / wsum
    if result.status is TranslationStatus.FAILED:
        total = min(total, FAILED_CAP)
    elif rep is not None and rep.foreign_script:
        total = min(total, LEAK_CAP)
    return UnitScore(unit_id=unit.id, page_index=page, words=words, total=round(total, 2),
                     integrity=integrity, terms=terms, completeness=completeness, foreign=foreign,
                     judge=judge, note=note)


def score_units(units: Sequence[TranslationUnit], final: Mapping[str, TranslationResult],
                validator: TranslationValidator, terms_for: TermsFor, q: QualitySettings,
                judge: Mapping[str, tuple[float, str | None]] | None = None) -> list[UnitScore]:
    out: list[UnitScore] = []
    for u in units:
        r = final.get(u.id)
        if r is None:
            continue
        rep = None
        if r.status not in (TranslationStatus.HUMAN_EDITED, TranslationStatus.SKIPPED):
            rep = validator.check(u, r.masked_translation, terms_for(u))
        j = (judge or {}).get(u.id)
        out.append(score_unit(u, r, rep, q, judge=j[0] if j else None, note=j[1] if j else None))
    return out


def showcase_targets(units: Sequence[TranslationUnit], page_indices: Sequence[int],
                     q: QualitySettings) -> dict[int, float]:
    """Sayfa → hedef skor: kapak + ilk N sayfa (≥showcase_min), her bölümün ilk M sayfası (≥section_min)."""
    targets: dict[int, float] = {}
    ordered = sorted(page_indices)
    for p in ordered[: q.showcase_pages + 1]:  # kapak + ilk N sayfa
        targets[p] = q.showcase_min
    seen: dict[str, list[int]] = {}
    for u in units:
        if not u.section_path:
            continue
        pages = seen.setdefault(u.section_path[0], [])
        p = page_of(u.block_ids[0])
        if p not in pages:
            pages.append(p)
    for pages in seen.values():
        for p in sorted(pages)[: q.section_pages]:
            targets[p] = max(targets.get(p, 0.0), q.section_min)
    return targets


@dataclass
class QualityInputs:
    units: Sequence[TranslationUnit]
    final: Mapping[str, TranslationResult]
    review: ReviewFile
    validator: TranslationValidator
    terms_for: TermsFor
    page_indices: Sequence[int]
    settings: QualitySettings
    qa: QAReport | None = None
    judge: Mapping[str, tuple[float, str | None]] = field(default_factory=dict)
    auto_accepted: int = 0
    deepl: DeepLUsage = field(default_factory=DeepLUsage)


def _layout_penalty(qa: QAReport | None, page: int, showcase: bool) -> float:
    if qa is None:
        return 0.0
    pg = qa.page(page)
    if pg is None:
        return 0.0
    issues = [i for i in pg.issues if i.code.value in LAYOUT_CODES]
    # Bilgi notları (en küçük punto) sayfa başına en çok MAX_INFO_PENALTY; vitrin çarpanı yalnız
    # gerçek sorunlara (uyarı/hata) uygulanır: bilgi notu yüzünden vitrin sayfası cezalanmaz
    info = min(MAX_INFO_PENALTY, sum(LAYOUT_PENALTY[i.severity] for i in issues
                                     if i.severity is Severity.INFO))
    real = sum(LAYOUT_PENALTY[i.severity] for i in issues if i.severity is not Severity.INFO)
    return min(MAX_LAYOUT_PENALTY, info + real * (SHOWCASE_PENALTY_FACTOR if showcase else 1))


def build_quality_report(inp: QualityInputs) -> QualityReport:
    q = inp.settings
    scores = score_units(inp.units, inp.final, inp.validator, inp.terms_for, q, inp.judge)
    by_page: dict[int, list[UnitScore]] = {}
    for s in scores:
        by_page.setdefault(s.page_index, []).append(s)
    targets = showcase_targets(inp.units, inp.page_indices, q)
    pages: list[PageScore] = []
    for p in sorted(set(inp.page_indices) | set(by_page)):
        ss = by_page.get(p, [])
        words = sum(s.words for s in ss)
        base = sum(s.total * s.words for s in ss) / words if words else 100.0
        pen = _layout_penalty(inp.qa, p, p in targets)
        score = max(0.0, base - pen)
        tgt = targets.get(p)
        pages.append(PageScore(page_index=p, score=round(score, 2), text_score=round(base, 2),
                               units=len(ss),
                               layout_penalty=round(pen, 2), showcase=tgt is not None, target=tgt,
                               met=tgt is None or score >= tgt))
    wsum = {p.page_index: max(1, sum(s.words for s in by_page.get(p.page_index, []))) for p in pages}
    total_w = sum(wsum.values()) or 1
    doc = sum(p.score * wsum[p.page_index] for p in pages) / total_w if pages else 100.0
    doc = round(doc, 2)
    unresolved = len(inp.review.pending)
    ratio = unresolved / max(1, len(inp.units))
    warnings: list[str] = []
    text_doc = round(sum(p.text_score * wsum[p.page_index] for p in pages) / total_w, 2) \
        if pages else 100.0
    if doc < q.min_score:
        warnings.append(f"Belge skoru {doc:.1f} < hedef {q.min_score:.0f} "
                        f"(metin {text_doc:.1f}, yerleşim cezası −{text_doc - doc:.1f})")
    if ratio > q.max_unresolved_ratio:
        warnings.append(f"Çözülmemiş inceleme {unresolved} birim (%{ratio * 100:.1f}) > "
                        f"%{q.max_unresolved_ratio * 100:.0f}")
    low = [p for p in pages if p.score < q.page_floor and p.units]
    if low:
        warnings.append("Skoru %.0f altında sayfalar: " % q.page_floor
                        + ", ".join(str(p.page_index + 1) for p in low[:20]))
    miss = [p for p in pages if p.showcase and not p.met]
    if miss:
        warnings.append("Vitrin hedefini tutturamayan sayfalar (skor/hedef, yerleşim cezası): "
                        + ", ".join(f"{p.page_index + 1} ({p.score:.1f}/{p.target:.0f}, "
                                    f"−{p.layout_penalty:.0f})"
                                    for p in miss[:20]))
    call_err = sum(1 for i in inp.review.pending if any(r.value == "call_error" for r in i.reasons))
    if call_err:
        warnings.append(f"{call_err} birim model çağrı hatası nedeniyle çevrilemedi (Devam Et)")
    notes = ["Kapak (s.1) ilk izlenimdir: tasarım metni otomatik değerlendirilemez, elle gözden geçirin."]
    worst = sorted(scores, key=lambda s: s.total)[:15]
    return QualityReport(
        score=doc, band=quality_band(doc), threshold=q.min_score, passed=not warnings,
        text_score=text_doc, units=len(inp.units), unresolved=unresolved, unresolved_ratio=round(ratio, 4),
        judged_units=len(inp.judge), auto_accepted=inp.auto_accepted, deepl=inp.deepl,
        pages=pages, warnings=warnings, notes=notes,
        worst_units=[w for w in worst if w.total < 100])
