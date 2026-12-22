"""İş yöneticisi: yükleme → kuyruk → `translate_pdf(progress=…)` → SQLite durum/olaylar."""

from __future__ import annotations

import asyncio
import logging
import shutil
import threading
import time
import traceback
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import pymupdf
from pydantic import BaseModel, Field, field_validator

from ..config import Settings
from ..domains.rules import ALL_DOMAINS
from ..glossary import BookGlossaryBuilder, FakeTermTranslator, TermTranslator
from ..progress import AwaitingGlossary, EventKind, JobCancelled, ProgressEvent
from ..translation import ChatReply, FakeTranslator, Translator
from ..translation.llm_translator import BatchRequest
from .queue import InProcessQueue, JobQueue
from .store import ACTIVE, TERMINAL, JobStore
from .tracker import ProgressTracker

log = logging.getLogger(__name__)

JOB_ID_RE = r"^[0-9a-f]{12}$"


class JobParams(BaseModel):
    domains: list[str] = Field(default_factory=lambda: ["electrical"], min_length=1)
    pages: str | None = None  # 1 tabanlı: "1-3,5"; boş → tümü
    bilingual: bool = False
    ocr: Literal["auto", "always", "off"] = "auto"
    #: Kaynak dil: auto → PDF'ten algılanır (en | zh | ja)
    source_lang: Literal["auto", "en", "zh", "ja", "de"] = "auto"
    profile: Literal["local", "api"] = "local"
    #: Vektörel tabloların başlık/açıklama hücrelerini kendi hücrelerinde çevir
    translate_tables: bool = True
    #: Gömülü raster şekil/diyagram içi açıklamaları görselde çevir (`--translate-images`)
    translate_images: bool = False
    #: Karşılıksız yeni terimleri LLM ile otomatik çevir (`--auto-glossary`)
    auto_glossary: bool = False
    max_glossary_terms: int = Field(default=150, ge=0, le=5000)
    #: Analiz + sözlükten sonra dur (`awaiting_glossary`), kullanıcı onayıyla çeviriye geç
    pause_after_glossary: bool = False
    #: Kullanıcı "Onayla ve Çeviriye Başla" dedi (iç durum)
    glossary_approved: bool = False
    #: İş sorunsuz bitince ara dosyaları (source.pdf, ingested.json, qa/…) sil; yalnızca çıktı PDF'i + sözlük kalır
    auto_cleanup: bool = False
    #: Kalite hedefi (0-100): belge skoru bunun altındaysa iş "kalite uyarılı" biter
    min_quality: float = Field(default=95, ge=0, le=100)

    @field_validator("domains")
    @classmethod
    def _known(cls, v: list[str]) -> list[str]:
        out = [d.strip() for d in v if d.strip()]
        bad = [d for d in out if d not in ALL_DOMAINS]
        if bad or not out:
            raise ValueError(f"bilinmeyen alan: {bad} (geçerli: {', '.join(ALL_DOMAINS)})")
        return list(dict.fromkeys(out))

    @field_validator("pages")
    @classmethod
    def _pages(cls, v: str | None) -> str | None:
        v = (v or "").replace(" ", "")
        return v or None


TranslatorFactory = Callable[[JobParams, Settings], Translator]
TermTranslatorFactory = Callable[[JobParams, Settings], TermTranslator]
SettingsFactory = Callable[[JobParams], Settings]


def default_settings_factory(params: JobParams) -> Settings:
    return Settings(layout={"domains": params.domains, "translate_tables": params.translate_tables},
                    ocr={"mode": params.ocr},  # type: ignore[arg-type]
                    media={"translate_images": params.translate_images},
                    source_lang=params.source_lang,
                    quality={"min_score": params.min_quality},
                    profile=params.profile)


def default_translator_factory(params: JobParams, settings: Settings) -> Translator:
    from ..translation import LLMTranslator, ModelRouter, TranslationCache

    return LLMTranslator(ModelRouter(settings.active_profile),
                         cache=TranslationCache(settings.cache_path))


def default_term_translator_factory(params: JobParams, settings: Settings) -> TermTranslator:
    from ..glossary import LLMTermTranslator

    lang = params.source_lang if params.source_lang != "auto" else "en"
    return LLMTermTranslator(settings.active_profile, source_lang=lang)


class DemoTermTranslator(FakeTermTranslator):
    """`--fake`: LLM'siz terim çevirmeni ('tr-<terim>'), isteğe bağlı parti gecikmesi."""

    def __init__(self, delay_s: float = 0.0) -> None:
        super().__init__(fallback=lambda s: f"tr-{s.casefold()}", model="fake/demo-terms")
        self.delay_s = delay_s

    def translate(self, terms: Any, profile: Any, examples: Any) -> list[dict[str, Any]]:
        if self.delay_s:
            time.sleep(self.delay_s)
        return super().translate(terms, profile, examples)


def demo_term_translator_factory(delay_s: float = 0.0) -> TermTranslatorFactory:
    def make(params: JobParams, settings: Settings) -> TermTranslator:
        return DemoTermTranslator(delay_s)

    return make


class DemoTranslator(FakeTranslator):
    """`techbook-tr web --fake`: LLM'siz, sözlük hedeflerini ekleyen ve yavaşlatılabilen çevirmen."""

    def __init__(self, delay_s: float = 0.0) -> None:
        super().__init__(model="fake/demo")
        self.delay_s = delay_s

    async def translate_batch(self, req: BatchRequest) -> ChatReply:
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        by_src = {e.source: e for e in req.terms}
        parts = []
        for i, u in enumerate(req.batch.units):
            targets = [e.target or e.source for t in u.active_terms if (e := by_src.get(t))]
            text = f"TR: {u.masked_text}" + (f" ({', '.join(targets)})" if targets else "")
            parts.append(f"[{req.batch.tag(i)}]{text}[/{req.batch.tag(i)}]")
        return ChatReply(text="\n".join(parts), model=self.model)


def demo_translator_factory(delay_s: float = 0.0) -> TranslatorFactory:
    def make(params: JobParams, settings: Settings) -> Translator:
        return DemoTranslator(delay_s)

    return make


def scanned_ratio(pdf: Path, pages: list[int] | None) -> float:
    """Hızlı ön kestirim: metin katmanı (neredeyse) boş sayfaların oranı."""
    with pymupdf.open(pdf) as d:
        idx = pages if pages is not None else list(range(d.page_count))
        if not idx:
            return 0.0
        sample = idx if len(idx) <= 40 else idx[:: max(1, len(idx) // 40)]
        empty = sum(1 for i in sample if len(d[i].get_text("text").strip()) < 30)
        return empty / len(sample)


def build_book_glossary(params: JobParams, settings: Settings,
                        term_factory: TermTranslatorFactory) -> BookGlossaryBuilder:
    """Kitap sözlüğü: aday terimler + paket/kullanıcı tohumları (+ isteğe bağlı otomatik çeviri)."""
    gs = settings.glossary
    return BookGlossaryBuilder(
        params.domains, auto=params.auto_glossary, max_terms=params.max_glossary_terms,
        batch_size=gs.batch_size, translator_factory=lambda: term_factory(params, settings),
        user_seed_dir=gs.resolved_seed_dir(),
        source_lang=None if params.source_lang == "auto" else params.source_lang)


#: Temizlenebilir ara dosyalar (çıktı PDF'i, glossary.json ve needs_review.json her zaman korunur)
_ARTIFACT_RELS: tuple[str, ...] = (
    "source.pdf",
    "work/ingested.json",
    "work/translated.json",
    "work/render_qa.json",
    "work/state.json",
    "work/glossary.partial.json",
    "work/qa_report.html",
    "work/qa_report.json",
    "work/qa",
    "work/preview",
)


def _path_size(path: Path) -> int:
    """Dosya veya dizinin toplam bayt boyutu (yoksa 0)."""
    try:
        if not path.exists():
            return 0
        if path.is_file():
            return path.stat().st_size
        total = 0
        for p in path.rglob("*"):
            try:
                if p.is_file():
                    total += p.stat().st_size
            except OSError:
                continue
        return total
    except OSError:
        return 0


def _sqlite_size(path: Path) -> int:
    return sum(_path_size(p) for p in (path, Path(f"{path}-wal"), Path(f"{path}-shm")))


class JobManager:
    def __init__(self, data_dir: Path, *, translator_factory: TranslatorFactory | None = None,
                 term_translator_factory: TermTranslatorFactory | None = None,
                 queue_factory: Callable[[Callable[[str], None]], JobQueue] | None = None,
                 settings_factory: SettingsFactory | None = None,
                 cache_path: Path | None = None,
                 previews: bool = False, snapshot_interval: float = 1.0) -> None:
        self.data_dir = data_dir.resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.cache_path = (cache_path or self.data_dir.parent / "cache.sqlite").resolve()
        self.store = JobStore(self.data_dir / "jobs.sqlite3")
        self.translator_factory = translator_factory or default_translator_factory
        self.term_translator_factory = term_translator_factory or default_term_translator_factory
        self.settings_factory = settings_factory or default_settings_factory
        self.queue: JobQueue = (queue_factory or InProcessQueue)(self.run_job)
        self.previews = previews
        self.snapshot_interval = snapshot_interval
        self.trackers: dict[str, ProgressTracker] = {}
        self._cancel: set[str] = set()
        self._uploading: set[str] = set()
        self._lock = threading.Lock()
        #: (iş, tür) → (zaman, bayt): iş klasörünü her görünümde taramamak için kısa ömürlü önbellek
        self._size_cache: dict[tuple[str, str], tuple[float, int]] = {}

    def begin_upload(self, job_id: str) -> None:
        with self._lock:
            self._uploading.add(job_id)

    def end_upload(self, job_id: str) -> None:
        with self._lock:
            self._uploading.discard(job_id)

    # ------------------------------------------------------------------ yaşam döngüsü

    def start(self) -> None:
        """Yeniden başlatmada: yarım kalan işler 'interrupted', sıradakiler tekrar kuyruğa."""
        for job in self.store.by_status("running", "cancelling"):
            self.store.update(job["id"], status="interrupted",
                              error="sunucu yeniden başladı; --resume ile devam edin")
            self.store.add_event(job["id"], job["run"], time.time(), None, "warning",
                                 "Sunucu kapandığında iş yarım kaldı — 'Devam Et' ile sürdürün")
        self.queue.start()
        for job in self.store.by_status("queued"):
            self.queue.submit(job["id"])

    def stop(self) -> None:
        with self._lock:
            self._cancel.update(j for j in self.trackers)
        self.queue.stop()
        self.store.close()

    # ------------------------------------------------------------------ yollar

    def job_dir(self, job_id: str) -> Path:
        return self.data_dir / "jobs" / job_id

    def source_pdf(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "source.pdf"

    def work_dir(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "work"

    def output_pdf(self, job_id: str) -> Path:
        return self.work_dir(job_id) / "output.pdf"

    # ------------------------------------------------------------------ işlemler

    def new_job_id(self) -> str:
        return uuid.uuid4().hex[:12]

    def create(self, job_id: str, filename: str, params: JobParams) -> dict[str, Any]:
        job = self.store.create(job_id, filename, params.model_dump())
        self.store.add_event(job_id, 0, time.time(), None, "info",
                             f"İş oluşturuldu: {filename} — sıraya alındı")
        self.queue.submit(job_id)
        return job

    def cancel_queued(self) -> list[str]:
        """Sırada bekleyen (henüz başlamamış) tüm işleri iptal eder; çalışan iş etkilenmez."""
        cancelled: list[str] = []
        with self._lock:
            for job in self.store.by_status("queued"):
                if self.store.transition(job["id"], ("queued",), status="cancelled"):
                    self.store.add_event(job["id"], job["run"], time.time(), None, "info",
                                         "Sıradaki iş toplu olarak iptal edildi")
                    cancelled.append(job["id"])
        return cancelled

    def cancel(self, job_id: str) -> str:
        with self._lock:
            job = self.store.get(job_id)
            if job is None:
                raise KeyError(job_id)
            if self.store.transition(job_id, ("queued",), status="cancelled"):
                self.store.add_event(job_id, job["run"], time.time(), None, "info",
                                     "Sıradaki iş iptal edildi")
                return "cancelled"
            self._cancel.add(job_id)
            if self.store.transition(job_id, ("running",), status="cancelling"):
                self.store.add_event(job_id, job["run"], time.time(), None, "warning",
                                     "Durdurma istendi — aktif adım bitince duracak "
                                     "(checkpoint'ler korunur)")
                return "cancelling"
            self._cancel.discard(job_id)
            cur = self.store.get(job_id)
            return str(cur["status"] if cur else job["status"])

    def resume(self, job_id: str, *, rerender: bool = False,
               retry_failed: bool = False) -> dict[str, Any]:
        with self._lock:
            job = self.store.get(job_id)
            if job is None:
                raise KeyError(job_id)
            if job["status"] in ACTIVE:
                raise RuntimeError("iş zaten sırada veya çalışıyor")
            params = dict(job["params"])
            params["mode"] = ("retry_failed" if retry_failed else
                              "rerender" if rerender else "resume")
            if not self.store.transition(job_id, (*TERMINAL, "awaiting_glossary"),
                                         status="queued", error=None, params=params):
                raise RuntimeError("iş zaten sırada veya çalışıyor")
            msg = ("Başarısız birimler yeniden çevrilecek (önbelleksiz) — sıraya alındı"
                   if retry_failed else
                   "Değişikliklerle PDF yeniden üretilecek (--resume, LLM yalnızca gerekirse)"
                   if rerender else "Kaldığı yerden devam (--resume) — sıraya alındı")
            self.store.add_event(job_id, job["run"], time.time(), None, "info", msg)
        self.queue.submit(job_id)
        job = self.store.get(job_id)
        assert job is not None
        return job

    def approve_glossary(self, job_id: str) -> dict[str, Any]:
        """'Onayla ve Çeviriye Başla': duraklatılmış işi (glossary.json ile) çeviriye sokar."""
        with self._lock:
            job = self.store.get(job_id)
            if job is None:
                raise KeyError(job_id)
            if job["status"] != "awaiting_glossary":
                raise RuntimeError("iş sözlük onayı beklemiyor")
            params = {**job["params"], "glossary_approved": True, "mode": "resume"}
            if not self.store.transition(job_id, ("awaiting_glossary",),
                                         status="queued", error=None, params=params):
                raise RuntimeError("iş sözlük onayı beklemiyor")
            self.store.add_event(job_id, job["run"], time.time(), "glossary", "info",
                                 "Sözlük onaylandı — çeviri sıraya alındı")
        self.queue.submit(job_id)
        job = self.store.get(job_id)
        assert job is not None
        return job

    def delete(self, job_id: str) -> None:
        with self._lock:
            job = self.store.get(job_id)
            if job is None:
                raise KeyError(job_id)
            if job["status"] in ACTIVE:
                raise RuntimeError("çalışan/sıradaki iş silinemez; önce durdurun")
            self.store.delete(job_id)
            self.trackers.pop(job_id, None)
            self._forget_sizes(job_id)
        shutil.rmtree(self.job_dir(job_id), ignore_errors=True)

    # ------------------------------------------------------------------ depolama ve temizlik

    def _cached(self, key: tuple[str, str], ttl: float, compute: Callable[[], int]) -> int:
        now = time.monotonic()
        hit = self._size_cache.get(key)
        if hit is not None and now - hit[0] < ttl:
            return hit[1]
        val = compute()
        self._size_cache[key] = (now, val)
        return val

    def _forget_sizes(self, job_id: str) -> None:
        for kind in ("size", "artifacts"):
            self._size_cache.pop((job_id, kind), None)

    def job_size_bytes(self, job_id: str, *, ttl: float = 0.0) -> int:
        return self._cached((job_id, "size"), ttl, lambda: _path_size(self.job_dir(job_id)))

    def job_artifacts_bytes(self, job_id: str, *, ttl: float = 0.0) -> int:
        root = self.job_dir(job_id)
        return self._cached((job_id, "artifacts"), ttl,
                            lambda: sum(_path_size(root / rel) for rel in _ARTIFACT_RELS))

    def storage_stats(self) -> dict[str, Any]:
        """Disk kullanımı özeti (iş dosyaları, temizlenebilir ara dosyalar, LLM önbelleği)."""
        jobs = self.store.list(limit=100000)
        jobs_bytes = _path_size(self.data_dir / "jobs")
        artifacts_bytes = sum(
            self.job_artifacts_bytes(j["id"]) for j in jobs if j["status"] in TERMINAL
        )
        cache_bytes = _sqlite_size(self.cache_path)
        db_bytes = _sqlite_size(self.store.path)
        active_count = sum(1 for j in jobs if j["status"] in ACTIVE)
        terminal_count = sum(1 for j in jobs if j["status"] in TERMINAL)
        return {
            "total_bytes": jobs_bytes + cache_bytes + db_bytes,
            "jobs_bytes": jobs_bytes,
            "artifacts_bytes": artifacts_bytes,
            "cache_bytes": cache_bytes,
            "db_bytes": db_bytes,
            "jobs_count": len(jobs),
            "active_jobs": active_count,
            "finished_jobs": terminal_count,
            "user_seed_dir": str(Settings().glossary.resolved_seed_dir()),
        }

    def _prune_files(self, job_id: str) -> tuple[int, int]:
        """İç yardımcı: ara dosyaları siler ve `(freed_bytes, remaining_bytes)` döndürür."""
        self._forget_sizes(job_id)
        root = self.job_dir(job_id)
        before = _path_size(root)
        for rel in _ARTIFACT_RELS:
            target = root / rel
            if target.is_dir():
                shutil.rmtree(target, ignore_errors=True)
            elif target.exists():
                try:
                    target.unlink()
                except OSError:
                    pass
        after = _path_size(root)
        self._forget_sizes(job_id)
        return max(0, before - after), after

    def prune_job_artifacts(self, job_id: str) -> dict[str, Any]:
        """İşin ağır ara dosyalarını siler; çıktı PDF'i, glossary.json ve needs_review.json korunur."""
        with self._lock:
            job = self.store.get(job_id)
            if job is None:
                raise KeyError(job_id)
            if job["status"] in ACTIVE:
                raise RuntimeError("çalışan/sıradaki işin ara dosyaları temizlenemez; önce durdurun")
            if job["status"] == "awaiting_glossary":
                raise RuntimeError("sözlük onayı bekleyen işin ara dosyaları temizlenemez")
            freed, after = self._prune_files(job_id)
        if freed > 0:
            mb = freed / (1024 * 1024)
            self.store.add_event(
                job_id, job["run"], time.time(), None, "info",
                f"Ara dosyalar temizlendi ({mb:.1f} MB boşaltıldı); çıktı PDF'i korundu",
            )
        return {"id": job_id, "freed_bytes": freed, "remaining_bytes": after}

    def clear_llm_cache(self) -> dict[str, Any]:
        """LLM yanıt önbelleğini (`cache.sqlite`) sıfırlar; kalıcı kişisel sözlüğe dokunmaz."""
        if self.store.by_status(*ACTIVE):
            raise RuntimeError("aktif iş çalışırken LLM önbelleği temizlenemez")
        before = _sqlite_size(self.cache_path)
        entries = 0
        if self.cache_path.exists():
            from ..translation.cache import TranslationCache

            cache = TranslationCache(self.cache_path)
            try:
                entries = cache.clear()
            finally:
                cache.close()
            for suffix in ("-wal", "-shm"):
                side = Path(f"{self.cache_path}{suffix}")
                if side.exists():
                    try:
                        side.unlink()
                    except OSError:
                        pass
            try:
                self.cache_path.unlink()
            except OSError:
                pass
        after = _sqlite_size(self.cache_path)
        return {"freed_bytes": max(0, before - after), "entries_cleared": entries}

    def cleanup_preview(
        self, mode: Literal["artifacts", "cache", "all_finished"] = "artifacts",
    ) -> dict[str, Any]:
        """`cleanup_storage` neyi silecek: iş başına bayt ve 'devam edilemez' uyarısı (silmeden)."""
        rows: list[dict[str, Any]] = []
        if mode == "artifacts":
            for j in self.store.by_status("done"):
                rows.append({"id": j["id"], "filename": j["filename"], "status": j["status"],
                             "bytes": self.job_artifacts_bytes(j["id"]), "loses_resume": False})
        elif mode == "all_finished":
            for j in self.store.by_status(*TERMINAL):
                rows.append({"id": j["id"], "filename": j["filename"], "status": j["status"],
                             "bytes": self.job_size_bytes(j["id"]),
                             "loses_resume": j["status"] != "done"})
        cache_bytes = _sqlite_size(self.cache_path) if mode in ("cache", "all_finished") else 0
        return {"mode": mode, "jobs": [r for r in rows if r["bytes"] > 0 or mode == "all_finished"],
                "cache_bytes": cache_bytes,
                "total_bytes": sum(r["bytes"] for r in rows) + cache_bytes,
                "resume_lost": sum(1 for r in rows if r["loses_resume"]),
                "blocked": bool(self.store.by_status(*ACTIVE))}

    def cleanup_storage(
        self, mode: Literal["artifacts", "cache", "all_finished"] = "artifacts",
    ) -> dict[str, Any]:
        """Toplu disk/önbellek temizliği (`artifacts` | `cache` | `all_finished`)."""
        freed = 0
        pruned_jobs = 0
        deleted_jobs = 0
        if mode == "cache":
            res = self.clear_llm_cache()
            freed += res["freed_bytes"]
        elif mode == "artifacts":
            # Yalnızca başarıyla bitmiş işler: iptal/başarısız/kesintiye uğramış işlerin
            # checkpoint'i ve kaynak PDF'i "Devam Et" için saklanır. LLM önbelleği ayrı moddur.
            for j in self.store.by_status("done"):
                try:
                    r = self.prune_job_artifacts(j["id"])
                except RuntimeError:
                    continue
                if r["freed_bytes"] > 0:
                    freed += r["freed_bytes"]
                    pruned_jobs += 1
        elif mode == "all_finished":
            for j in self.store.by_status(*TERMINAL):
                sz = self.job_size_bytes(j["id"])
                try:
                    self.delete(j["id"])
                except (RuntimeError, KeyError):
                    continue  # bu arada yeniden başlatıldı / silindi
                freed += sz
                deleted_jobs += 1
            # Yetim kalmış iş klasörleri varsa (aktif yüklemeler hariç) temizle
            jobs_root = self.data_dir / "jobs"
            if jobs_root.is_dir():
                with self._lock:
                    known = self.store.all_ids() | set(self._uploading)
                for d in jobs_root.iterdir():
                    if d.is_dir() and d.name not in known:
                        freed += _path_size(d)
                        shutil.rmtree(d, ignore_errors=True)
            if not self.store.by_status(*ACTIVE):
                freed += self.clear_llm_cache()["freed_bytes"]
            db_before = _sqlite_size(self.store.path)
            self.store.vacuum()
            freed += max(0, db_before - _sqlite_size(self.store.path))
        return {
            "mode": mode,
            "freed_bytes": freed,
            "pruned_jobs": pruned_jobs,
            "deleted_jobs": deleted_jobs,
            "storage": self.storage_stats(),
        }

    # ------------------------------------------------------------------ görünüm

    def view(self, job: dict[str, Any]) -> dict[str, Any]:
        tr = self.trackers.get(job["id"])
        snap = tr.snapshot() if tr is not None and job["status"] in ACTIVE else job["snapshot"]
        out = {k: job[k] for k in ("id", "filename", "status", "created_at", "updated_at",
                                   "params", "run", "summary", "error")}
        out["snapshot"] = snap
        ttl = 5.0 if job["status"] in ACTIVE else 30.0  # liste/SSE her saniye klasör taramasın
        out["size_bytes"] = self.job_size_bytes(job["id"], ttl=ttl)
        out["artifacts_bytes"] = 0 if job["status"] not in TERMINAL \
            else self.job_artifacts_bytes(job["id"], ttl=ttl)
        out["has_source"] = self.source_pdf(job["id"]).exists()
        out["has_output"] = self.output_pdf(job["id"]).exists()
        if job["status"] == "queued":
            pend = self.queue.pending()
            out["queue_position"] = pend.index(job["id"]) + 1 if job["id"] in pend else None
            out["queue_running"] = self.queue.running()
        return out

    def get_view(self, job_id: str) -> dict[str, Any] | None:
        job = self.store.get(job_id)
        return self.view(job) if job else None

    def heartbeat(self, job_id: str) -> dict[str, Any]:
        now = time.time()
        job = self.store.get(job_id)
        tr = self.trackers.get(job_id)
        hb: dict[str, Any] = {"server_time": now, "status": job["status"] if job else None,
                              "worker_alive": self.queue.worker_alive()}
        if tr is not None and job is not None and job["status"] in ACTIVE:
            with tr._lock:
                hb.update(activity=tr.activity, activity_age_s=round(now - tr.activity_since, 1),
                          last_event_age_s=round(now - tr.last_event, 1),
                          elapsed_s=round(now - tr.started), stage=tr.current.value if tr.current
                          else None)
        return hb

    # ------------------------------------------------------------------ işçi

    def run_job(self, job_id: str) -> None:
        with self._lock:
            job = self.store.get(job_id)
            if job is None or job["status"] != "queued":
                return
            params = JobParams.model_validate(job["params"])
            mode = job["params"].get("mode", "new")
            run = int(job["run"]) + 1
            if not self.store.transition(job_id, ("queued",), status="running", run=run, error=None):
                return
            self._cancel.discard(job_id)
        src = self.source_pdf(job_id)
        from ..reconstruction import parse_pages, translate_pdf

        try:
            with pymupdf.open(src) as d:
                pages = parse_pages(params.pages, d.page_count)
            ratio = scanned_ratio(src, pages) if params.ocr != "off" else 0.0
        except Exception as exc:  # noqa: BLE001
            self._fail(job_id, run, exc)
            return
        tracker = ProgressTracker(scanned_ratio=ratio,
                                  expect_ocr=params.ocr == "always" or ratio > 0.0,
                                  heavy_render=params.translate_images or params.translate_tables)
        self.trackers[job_id] = tracker
        last_snap = [0.0]

        def log_event(ev: ProgressEvent) -> None:
            self.store.add_event(job_id, run, ev.ts, ev.stage.value, ev.kind.value, ev.message,
                                 ev.data or None)

        def on_progress(ev: ProgressEvent) -> None:
            cancel = job_id in self._cancel
            if cancel and ev.kind is EventKind.ACTIVITY:
                raise JobCancelled  # yeni uzun iş başlamasın
            tracker.on_event(ev)  # biten adım (ör. kaydedilmiş paket) önce kayda geçer
            if ev.message:
                log_event(ev)
            if time.time() - last_snap[0] >= self.snapshot_interval:
                last_snap[0] = time.time()
                self.store.update(job_id, snapshot=tracker.snapshot())
            if cancel:
                raise JobCancelled

        label = {"new": "Çeviri başladı", "resume": "Kaldığı yerden devam ediliyor (--resume)",
                 "rerender": "Değişikliklerle yeniden basım (--resume)",
                 "retry_failed": "Başarısız birimler yeniden çevriliyor"}.get(mode, mode)
        self.store.add_event(job_id, run, time.time(), None, "info",
                             f"{label} · çalıştırma #{run} · alanlar: {', '.join(params.domains)}"
                             f" · OCR: {params.ocr} · profil: {params.profile}"
                             + f" · kaynak dil: {params.source_lang}"
                             + ("" if params.translate_tables else " · tablolar çevrilmez")
                             + (" · görsel içi metinler çevrilir" if params.translate_images else "")
                             + (f" · otomatik sözlük ≤{params.max_glossary_terms} terim"
                                if params.auto_glossary else "")
                             + (" · sözlük onayında duraklat" if params.pause_after_glossary
                                and not params.glossary_approved else "")
                             + (f" · taranmış sayfa oranı ~%{round(ratio * 100)}" if ratio else ""))
        translator: Translator | None = None
        try:
            settings = self.settings_factory(params).model_copy(update={"cache_path": self.cache_path})
            if self.translator_factory is default_translator_factory and mode != "rerender":
                from ..translation.health import check_ollama

                check_ollama(settings.active_profile)  # kapalıysa ilk pakette toplu hata olmasın
            translator = self.translator_factory(params, settings)
            s = translate_pdf(
                src, self.output_pdf(job_id), translator=translator, progress=on_progress,
                domains=params.domains, pages=pages, bilingual=params.bilingual,
                settings=settings, resume=run > 1 or mode != "new",
                work_dir=self.work_dir(job_id),
                preview_dir=self.work_dir(job_id) / "preview" if self.previews else None,
                glossary_builder=build_book_glossary(params, settings, self.term_translator_factory),
                pause_after_glossary=params.pause_after_glossary and not params.glossary_approved,
                retry_failed=mode == "retry_failed")
        except AwaitingGlossary as aw:
            tracker.finish("awaiting_glossary")
            with self._lock:
                self.store.update(job_id, status="awaiting_glossary", snapshot=tracker.snapshot())
            self.store.add_event(job_id, run, time.time(), "glossary", "info",
                                 f"Duraklatıldı: sözlük ({aw.entries} terim) onayınızı bekliyor — "
                                 "Sözlük sekmesinde inceleyip 'Onayla ve Çeviriye Başla'")
            return
        except JobCancelled:
            tracker.finish("cancelled")
            with self._lock:
                self.store.update(job_id, status="cancelled", snapshot=tracker.snapshot())
            self.store.add_event(job_id, run, time.time(), None, "warning",
                                 "İş durduruldu — 'Devam Et' ile kaldığı yerden sürer")
            return
        except Exception as exc:  # noqa: BLE001
            tracker.finish("failed")
            with self._lock:
                self.store.update(job_id, snapshot=tracker.snapshot())
                self._fail(job_id, run, exc)
            return
        finally:
            close_tr = getattr(translator, "close", None)
            if callable(close_tr):
                try:
                    close_tr()
                except Exception:  # noqa: BLE001
                    pass
            with self._lock:
                self._cancel.discard(job_id)
                self.trackers.pop(job_id, None)
        tracker.finish("done")
        summary = {
            "pages": len(s.pages), "units": s.units, "translated": s.translated,
            "failed": s.failed, "pending_review": s.pending_review, "llm_units": s.llm_units,
            "retargeted": s.retargeted, "reused": s.reused, "qa_passed": s.qa.passed,
            "qa_totals": {str(k): v for k, v in s.qa.totals.items()},
            "duration_s": round(time.time() - tracker.started, 1),
        }
        if s.quality is not None:
            q = s.quality
            summary["quality"] = {
                "score": q.score, "band": q.band, "threshold": q.threshold, "passed": q.passed,
                "warnings": q.warnings, "notes": q.notes, "unresolved": q.unresolved,
                "auto_accepted": q.auto_accepted, "judged_units": q.judged_units,
                "deepl": q.deepl.model_dump(mode="json"),
            }
        freed_auto = 0
        # Kalite uyarılı iş temizlenmez: revize için kaynak PDF ve ara dosyalar gerekir
        if (params.auto_cleanup and s.pending_review == 0 and s.failed == 0
                and s.qa.passed and (s.quality is None or s.quality.passed)
                and self.output_pdf(job_id).exists()):
            freed_auto, _ = self._prune_files(job_id)
        with self._lock:
            self._forget_sizes(job_id)  # çıktı PDF'i yeni yazıldı: boyut önbelleği bayat
            self.store.update(job_id, status="done", summary=summary, snapshot=tracker.snapshot())
        self.store.add_event(
            job_id, run, time.time(), None, "info",
            f"Tamamlandı: {s.units} birim, {s.translated} çevrildi, {s.pending_review} incelemede, "
            f"LLM'e giden {s.llm_units} · QA {'GEÇTİ' if s.qa.passed else 'HATA VAR'}"
            + (f" · Kalite {s.quality.score:.1f}/100 ({s.quality.band})"
               + ("" if s.quality.passed else " — kalite uyarılı") if s.quality else ""))
        if freed_auto > 0:
            self.store.add_event(
                job_id, run, time.time(), None, "info",
                f"Ara dosyalar otomatik temizlendi ({freed_auto / 1048576:.1f} MB boşaltıldı); "
                "çıktı PDF'i korundu")

    def _fail(self, job_id: str, run: int, exc: BaseException) -> None:
        log.exception("iş %s başarısız", job_id, exc_info=exc)
        msg = f"{type(exc).__name__}: {exc}"
        self.store.update(job_id, status="failed", error=msg)
        tb = "".join(traceback.format_exception(exc)[-6:])
        self.store.add_event(job_id, run, time.time(), None, "error", f"Hata: {msg}",
                             {"traceback": tb})


__all__ = ["JOB_ID_RE", "DemoTermTranslator", "DemoTranslator", "JobManager", "JobParams",
           "TermTranslatorFactory", "build_book_glossary", "default_settings_factory",
           "default_term_translator_factory", "default_translator_factory",
           "demo_term_translator_factory", "demo_translator_factory", "scanned_ratio"]
