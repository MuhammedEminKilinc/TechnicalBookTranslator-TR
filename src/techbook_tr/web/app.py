"""FastAPI uygulaması: iş API'si, SSE canlı ilerleme, sözlük/inceleme editörü, çıktılar."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

import pymupdf
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel, ValidationError

from .. import __version__
from ..domains.rules import ALL_DOMAINS
from ..fsutil import atomic_write_text
from ..languages import SOURCE_LANG_LABELS

#: Web arayüzünde alan adları (kod → görünen ad)
DOMAIN_LABELS: dict[str, str] = {
    "electrical": "Elektrik", "electronics": "Elektronik", "mechanical": "Makine",
    "mechatronics": "Mekatronik", "programming": "Programlama",
    "manufacturing": "İmalat / Kalıphane",
}
from ..schemas.glossary import Glossary, GlossaryEntry, TermOrigin
from ..schemas.review import ReviewDecision, ReviewFile
from .jobs import JOB_ID_RE, JobManager, JobParams, TermTranslatorFactory, TranslatorFactory
from .store import ACTIVE

STATIC = Path(__file__).parent / "static"
MAX_UPLOAD = 1 << 30  # 1 GiB
_ID = re.compile(JOB_ID_RE)
#: Arayüzden açılabilen dosya uzantıları
SERVABLE = {".pdf", ".png", ".html", ".json", ".jpg", ".jpeg", ".svg"}


def safe_path(root: Path, rel: str) -> Path:
    """`root` altında kalan gerçek dosya yolu; dışarı çıkan/saklı yol → 404 (path traversal)."""
    if not rel or "\x00" in rel or "\\" in rel or rel.startswith("/") or ":" in rel:
        raise HTTPException(404, "dosya yok")
    parts = Path(rel).parts
    if any(p in ("..", ".") or p.startswith(".") for p in parts):
        raise HTTPException(404, "dosya yok")
    root_r = root.resolve()
    target = (root_r / rel).resolve()
    if not target.is_relative_to(root_r) or not target.is_file():
        raise HTTPException(404, "dosya yok")
    if target.suffix.lower() not in SERVABLE:
        raise HTTPException(404, "dosya yok")
    return target


def clean_filename(name: str | None) -> str:
    base = Path((name or "kitap.pdf").replace("\\", "/")).name
    base = re.sub(r"[^\w\-. ()\[\]]+", "_", base).strip(" .") or "kitap.pdf"
    return base[:150]


class UTF8JSONResponse(JSONResponse):
    """charset açık: Windows PowerShell 5.1 Invoke-RestMethod Türkçe karakterleri bozmasın."""

    media_type = "application/json; charset=utf-8"


def sse(event: str, data: Any, event_id: int | None = None) -> str:
    payload = json.dumps(data, ensure_ascii=False, default=str)
    head = f"id: {event_id}\n" if event_id is not None else ""
    return f"{head}event: {event}\ndata: {payload}\n\n"


class ResumeBody(BaseModel):
    rerender: bool = False
    #: Doğrulamadan geçemeyen (FAILED) birimleri önbelleksiz yeniden çevir
    retry_failed: bool = False


class GlossaryBody(BaseModel):
    entries: list[dict[str, Any]]


class SeedBody(BaseModel):
    #: None → kitapta onaylanan (kilitli) tüm terimler; liste → yalnızca bu terimler
    keys: list[str] | None = None
    domain: str | None = None


class ReviewEdit(BaseModel):
    unit_id: str
    decision: ReviewDecision
    edited_translation: str | None = None
    reviewer_note: str | None = None


class ReviewBody(BaseModel):
    items: list[ReviewEdit]


class CleanStorageBody(BaseModel):
    mode: Literal["artifacts", "cache", "all_finished"] = "artifacts"


def _origin_allowed(origin: str, req_host: str) -> bool:
    """Tarayıcı Origin/Referer başlığının sunucu Host başlığıyla aynı köken olduğunu doğrular."""
    if not origin:
        return True
    if origin.lower() == "null":
        return False
    parsed = urlsplit(origin)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return False
    req_p = urlsplit(f"http://{req_host}") if req_host else urlsplit("")
    if not req_p.hostname:
        return False
    o_host = (parsed.hostname or "").lower()
    r_host = req_p.hostname.lower()
    o_port = parsed.port or (443 if parsed.scheme == "https" else 80)
    r_port = req_p.port or (443 if parsed.scheme == "https" else 80)
    if o_port != r_port:
        return False
    loopbacks = {"127.0.0.1", "localhost", "::1"}
    if o_host in loopbacks and r_host in loopbacks:
        return True
    return o_host == r_host


def create_app(data_dir: Path | None = None, *, translator_factory: TranslatorFactory | None = None,
               term_translator_factory: TermTranslatorFactory | None = None,
               manager: JobManager | None = None, demo: bool = False,
               poll_interval: float = 0.5, heartbeat_interval: float = 2.0,
               allowed_hosts: list[str] | None = None) -> FastAPI:
    from ..config import Settings

    if manager is not None:
        mgr = manager
    elif data_dir is not None:
        mgr = JobManager(data_dir, translator_factory=translator_factory,
                         term_translator_factory=term_translator_factory)
    else:
        s0 = Settings()
        mgr = JobManager(s0.work_dir / "web", translator_factory=translator_factory,
                         term_translator_factory=term_translator_factory,
                         cache_path=s0.cache_path)

    shutdown_ev = asyncio.Event()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        shutdown_ev.clear()
        mgr.start()
        try:
            yield
        finally:
            shutdown_ev.set()
            mgr.stop()

    app = FastAPI(title="TechnicalBookTranslator-TR", version=__version__, lifespan=lifespan,
                  default_response_class=UTF8JSONResponse, docs_url="/api/docs", redoc_url=None)
    app.state.manager = mgr
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.middleware("http")
    async def same_origin_csrf_guard(request: Request, call_next: Any) -> Any:
        if request.method in ("POST", "PUT", "DELETE", "PATCH"):
            origin = request.headers.get("origin") or request.headers.get("referer") or ""
            if origin and not _origin_allowed(origin, request.headers.get("host", "")):
                return UTF8JSONResponse({"detail": "farklı kökenli yazma isteği reddedildi"},
                                        status_code=403)
        resp = await call_next(request)
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("Referrer-Policy", "same-origin")
        if "/files/" in request.url.path:
            # İş klasöründen sunulan HTML/SVG betik çalıştıramaz (savunma derinliği)
            resp.headers["Content-Security-Policy"] = (
                "default-src 'none'; img-src 'self' data:; style-src 'unsafe-inline'; sandbox")
        return resp

    # DNS rebinding: Host başlığı yalnızca loopback adlarına (ya da --allow-remote ile "*") izin verir
    app.add_middleware(TrustedHostMiddleware,
                       allowed_hosts=allowed_hosts or ["127.0.0.1", "localhost", "[::1]", "::1",
                                                       "testserver"])

    def job_or_404(job_id: str) -> dict[str, Any]:
        if not _ID.fullmatch(job_id):
            raise HTTPException(404, "iş yok")
        job = mgr.store.get(job_id)
        if job is None:
            raise HTTPException(404, "iş yok")
        return job

    def _need_source(job_id: str) -> None:
        """Ara dosyaları temizlenmiş işte düzenleme PDF'e hiç yansımaz: baştan reddet."""
        if not mgr.source_pdf(job_id).exists():
            raise HTTPException(409, "ara dosyalar temizlendi (kaynak PDF yok): düzenlemeler "
                                     "uygulanamaz; işi yeniden başlatmak için PDF'i yeniden yükleyin")

    # ------------------------------------------------------------------ sayfa

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse((STATIC / "index.html").read_text(encoding="utf-8"))

    @app.get("/api/meta")
    def meta() -> dict[str, Any]:
        return {"version": __version__, "domains": list(ALL_DOMAINS), "demo": demo,
                "domain_labels": DOMAIN_LABELS,
                "source_langs": [{"value": v, "label": lbl} for v, lbl in SOURCE_LANG_LABELS.items()],
                "ocr_modes": ["auto", "always", "off"], "profiles": ["local", "api"],
                "defaults": JobParams().model_dump(exclude={"glossary_approved"}),
                "ui_defaults": {
                    "translate_tables": True,
                    "translate_images": True,
                    "auto_glossary": True,
                    "max_glossary_terms": 150,
                    "pause_after_glossary": False,
                    # Ara dosyalar yalnızca kullanıcı isteyince silinir
                    "auto_cleanup": False,
                },
                "user_seed_dir": str(Settings().glossary.resolved_seed_dir())}

    # ------------------------------------------------------------------ işler

    @app.get("/api/jobs")
    def list_jobs() -> list[dict[str, Any]]:
        return [mgr.view(j) for j in mgr.store.list()]

    @app.post("/api/jobs", status_code=201)
    async def create_job(file: UploadFile = File(...), domains: str = Form("electrical"),  # noqa: B008
                         pages: str = Form(""), bilingual: bool = Form(False),
                         ocr: str = Form("auto"), profile: str = Form("local"),
                         source_lang: str = Form("auto"),
                         auto_glossary: bool = Form(False), max_glossary_terms: int = Form(150),
                         pause_after_glossary: bool = Form(False),
                         translate_tables: bool = Form(True),
                         translate_images: bool = Form(False),
                         auto_cleanup: bool = Form(False),
                         min_quality: float = Form(95)) -> dict[str, Any]:
        try:
            params = JobParams(domains=domains.split(","), pages=pages, bilingual=bilingual,
                               ocr=ocr, profile=profile, source_lang=source_lang,  # type: ignore[arg-type]
                               auto_glossary=auto_glossary, max_glossary_terms=max_glossary_terms,
                               pause_after_glossary=pause_after_glossary,
                               translate_tables=translate_tables,
                               translate_images=translate_images,
                               auto_cleanup=auto_cleanup, min_quality=min_quality)
        except ValidationError as exc:
            raise HTTPException(422, _errors(exc)) from exc
        job_id = mgr.new_job_id()
        mgr.begin_upload(job_id)
        try:
            dest = mgr.source_pdf(job_id)
            dest.parent.mkdir(parents=True, exist_ok=True)
            size, head = 0, b""
            with dest.open("wb") as f:
                while chunk := await file.read(1 << 20):
                    if not head:
                        head = chunk[:5]
                    size += len(chunk)
                    if size > MAX_UPLOAD:
                        break
                    f.write(chunk)
            if size > MAX_UPLOAD:
                raise HTTPException(413, "dosya çok büyük (en çok 1 GB)")
            if head[:4] != b"%PDF":
                raise HTTPException(422, "PDF dosyası değil")
            try:
                with pymupdf.open(dest) as d:
                    n = d.page_count
                from ..reconstruction import parse_pages

                parse_pages(params.pages, n)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            except Exception as exc:
                raise HTTPException(422, f"PDF açılamadı: {exc}") from exc
            job = mgr.create(job_id, clean_filename(file.filename), params)
        except BaseException:
            shutil.rmtree(mgr.job_dir(job_id), ignore_errors=True)
            raise
        finally:
            mgr.end_upload(job_id)
        return mgr.view(job)

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str, events: int = 300) -> dict[str, Any]:
        job = job_or_404(job_id)
        out = mgr.view(job)
        out["events"] = mgr.store.events(job_id, 0, max(1, min(events, 2000)))
        return out

    @app.get("/api/jobs/{job_id}/events")
    def get_events(job_id: str, after: int = 0, limit: int = 500) -> list[dict[str, Any]]:
        job_or_404(job_id)
        return mgr.store.events(job_id, after, max(1, min(limit, 2000)))

    @app.get("/api/jobs/{job_id}/stream")
    async def stream(job_id: str, request: Request) -> StreamingResponse:
        job_or_404(job_id)
        last_id = request.headers.get("last-event-id", "")

        async def gen() -> AsyncIterator[str]:
            view = mgr.get_view(job_id)
            if view is None:
                return
            after = int(last_id) if last_id.isdigit() else 0
            events = mgr.store.events(job_id, after, 300)
            last = events[-1]["seq"] if events else after
            yield "retry: 2000\n\n"
            yield sse("snapshot", {**view, "events": events}, last or None)
            last_state = last_hb = time.monotonic()
            while not shutdown_ev.is_set():
                if await request.is_disconnected():
                    return
                new = await asyncio.to_thread(mgr.store.events, job_id, last, 500)
                for e in new:
                    last = e["seq"]
                    yield sse("log", e, last)
                view = await asyncio.to_thread(mgr.get_view, job_id)
                if view is None:
                    yield sse("end", {"id": job_id, "status": "deleted"})
                    return
                now = time.monotonic()
                if new or now - last_state >= 1.0:
                    last_state = now
                    yield sse("state", view)
                if now - last_hb >= heartbeat_interval:
                    last_hb = now
                    yield sse("heartbeat", await asyncio.to_thread(mgr.heartbeat, job_id))
                if view["status"] not in ACTIVE:
                    # Bitiş anında eklenen son olayları kaçırmadan aktar
                    tail = await asyncio.to_thread(mgr.store.events, job_id, last, 500)
                    for e in tail:
                        last = e["seq"]
                        yield sse("log", e, last)
                    yield sse("end", view)
                    return
                try:
                    await asyncio.wait_for(shutdown_ev.wait(), timeout=poll_interval)
                    return
                except TimeoutError:
                    pass

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/api/jobs/cancel-queued")
    def cancel_queued() -> dict[str, Any]:
        """Sıradaki (başlamamış) tüm işleri iptal eder; çalışan iş sürer."""
        ids = mgr.cancel_queued()
        return {"cancelled": ids, "count": len(ids)}

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel(job_id: str) -> dict[str, Any]:
        job_or_404(job_id)
        try:
            status = mgr.cancel(job_id)
        except KeyError as exc:
            raise HTTPException(404, "iş yok") from exc
        return {"id": job_id, "status": status}

    @app.post("/api/jobs/{job_id}/resume")
    def resume(job_id: str, body: ResumeBody | None = None) -> dict[str, Any]:
        job_or_404(job_id)
        if not mgr.source_pdf(job_id).exists():
            raise HTTPException(409, "kaynak PDF bulunamadı")
        try:
            job = mgr.resume(job_id, rerender=bool(body and body.rerender),
                             retry_failed=bool(body and body.retry_failed))
        except KeyError as exc:
            raise HTTPException(404, "iş yok") from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        return mgr.view(job)

    @app.delete("/api/jobs/{job_id}")
    def delete(job_id: str) -> dict[str, Any]:
        job_or_404(job_id)
        try:
            mgr.delete(job_id)
        except KeyError as exc:
            raise HTTPException(404, "iş yok") from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"id": job_id, "deleted": True, "storage": mgr.storage_stats()}

    @app.post("/api/jobs/{job_id}/prune")
    def prune_job(job_id: str) -> dict[str, Any]:
        job_or_404(job_id)
        try:
            res = mgr.prune_job_artifacts(job_id)
        except KeyError as exc:
            raise HTTPException(404, "iş yok") from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {**res, "storage": mgr.storage_stats()}

    # ------------------------------------------------------------------ depolama ve önbellek

    @app.get("/api/storage")
    def storage() -> dict[str, Any]:
        return mgr.storage_stats()

    @app.get("/api/storage/preview")
    def storage_preview(mode: Literal["artifacts", "cache", "all_finished"] = "artifacts") -> dict[str, Any]:
        """Temizlik ön izlemesi: hangi işlerden kaç bayt silinecek, hangileri devam edemez."""
        return mgr.cleanup_preview(mode)

    @app.post("/api/storage/clean")
    def clean_storage(body: CleanStorageBody | None = None) -> dict[str, Any]:
        mode = body.mode if body is not None else "artifacts"
        try:
            return mgr.cleanup_storage(mode=mode)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    # ------------------------------------------------------------------ sözlük

    @app.get("/api/jobs/{job_id}/glossary")
    def get_glossary(job_id: str) -> dict[str, Any]:
        job_or_404(job_id)
        path = mgr.work_dir(job_id) / "glossary.json"
        if not path.exists():
            raise HTTPException(404, "sözlük henüz yok (Sözlük aşaması bitmedi)")
        return json.loads(path.read_text(encoding="utf-8"))  # type: ignore[no-any-return]

    @app.put("/api/jobs/{job_id}/glossary")
    def put_glossary(job_id: str, body: GlossaryBody) -> dict[str, Any]:
        job = job_or_404(job_id)
        if job["status"] in ACTIVE:
            raise HTTPException(409, "iş çalışırken sözlük düzenlenemez; önce durdurun")
        _need_source(job_id)
        from ..glossary.io import load_glossary, save_glossary

        path = mgr.work_dir(job_id) / "glossary.json"
        if not path.exists():
            raise HTTPException(404, "sözlük yok")
        old = load_glossary(path)
        before = {e.key(): e for e in old.entries}
        entries: list[GlossaryEntry] = []
        errors: list[str] = []
        for raw in body.entries:
            try:
                e = GlossaryEntry.model_validate(raw)
            except ValidationError as exc:
                errors.append(f"{raw.get('source', '?')}: {_errors(exc)}")
                continue
            prev = before.get(e.key())
            if prev is None or (prev.target, prev.policy, prev.note) != (e.target, e.policy, e.note):
                e = e.model_copy(update={"origin": TermOrigin.HUMAN, "locked": True})
            entries.append(e)
        if errors:
            raise HTTPException(422, errors)
        keys = [e.key() for e in entries]
        if len(set(keys)) != len(keys):
            raise HTTPException(422, "aynı terim birden fazla kez var")
        try:
            g = Glossary.model_validate({**old.model_dump(), "entries": [
                e.model_dump() for e in entries]})
        except ValidationError as exc:
            raise HTTPException(422, _errors(exc)) from exc
        save_glossary(g, path)
        after_keys = {e.key() for e in entries}
        deleted = sum(1 for k in before if k not in after_keys)
        changed = sum(1 for e in entries if before.get(e.key()) != e) + deleted
        mgr.store.add_event(job_id, job["run"], time.time(), "glossary", "info",
                            f"Sözlük düzenlendi: {len(entries)} terim, {changed} değişiklik")
        return {"saved": len(entries), "changed": changed}

    @app.post("/api/jobs/{job_id}/glossary/approve")
    def approve_glossary(job_id: str) -> dict[str, Any]:
        """'Onayla ve Çeviriye Başla': duraklatılmış iş glossary.json ile çeviriye geçer."""
        job_or_404(job_id)
        if not (mgr.work_dir(job_id) / "glossary.json").exists():
            raise HTTPException(409, "sözlük yok")
        try:
            job = mgr.approve_glossary(job_id)
        except KeyError as exc:
            raise HTTPException(404, "iş yok") from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        return mgr.view(job)

    @app.post("/api/jobs/{job_id}/glossary/seed")
    def save_seed(job_id: str, body: SeedBody | None = None) -> dict[str, Any]:
        """Onaylı terimleri kalıcı kullanıcı tohum sözlüğüne (~/.techbook_tr/seeds) kaydeder."""
        job = job_or_404(job_id)
        if job["status"] in ACTIVE:
            raise HTTPException(409, "iş çalışırken sözlük düzenlenemez; önce durdurun")
        from ..glossary import save_user_seeds
        from ..glossary.io import load_glossary, save_glossary

        body = body or SeedBody()
        path = mgr.work_dir(job_id) / "glossary.json"
        if not path.exists():
            raise HTTPException(404, "sözlük yok")
        domain = body.domain or job["params"]["domains"][0]
        if domain not in ALL_DOMAINS:
            raise HTTPException(422, f"bilinmeyen alan: {domain}")
        g = load_glossary(path)
        if body.keys is not None:
            exact_wanted = set(body.keys)
            ci_wanted = {k.casefold() for k in body.keys}

            def _matches(e: GlossaryEntry) -> bool:
                return e.source in exact_wanted if e.case_sensitive else e.key() in ci_wanted

            missing = [k for k in body.keys
                       if not any((e.source == k if e.case_sensitive else e.key() == k.casefold())
                                  for e in g.entries)]
            if missing:
                raise HTTPException(422, f"sözlükte olmayan terim: {', '.join(sorted(set(missing)))}")
            # Satır bazında kalıcı ekleme kitapta da onay sayılır: terim kilitlenir
            g = g.model_copy(update={"entries": [
                e.model_copy(update={"locked": True}) if _matches(e) else e
                for e in g.entries]})
            save_glossary(g, path)
        n, seed_path = save_user_seeds(g, domain, keys=body.keys,
                                       user_dir=Settings().glossary.resolved_seed_dir())
        mgr.store.add_event(job_id, job["run"], time.time(), "glossary", "info",
                            f"Kalıcı sözlüğe kaydedildi: {n} terim → {seed_path}")
        return {"saved": n, "domain": domain, "path": str(seed_path)}

    # ------------------------------------------------------------------ inceleme

    @app.get("/api/jobs/{job_id}/review")
    def get_review(job_id: str) -> dict[str, Any]:
        job_or_404(job_id)
        path = mgr.work_dir(job_id) / "needs_review.json"
        if not path.exists():
            raise HTTPException(404, "inceleme dosyası henüz yok")
        return json.loads(path.read_text(encoding="utf-8"))  # type: ignore[no-any-return]

    @app.put("/api/jobs/{job_id}/review")
    def put_review(job_id: str, body: ReviewBody) -> dict[str, Any]:
        job = job_or_404(job_id)
        if job["status"] in ACTIVE:
            raise HTTPException(409, "iş çalışırken inceleme düzenlenemez; önce durdurun")
        _need_source(job_id)
        path = mgr.work_dir(job_id) / "needs_review.json"
        if not path.exists():
            raise HTTPException(404, "inceleme dosyası yok")
        rf = ReviewFile.model_validate_json(path.read_text(encoding="utf-8"))
        by_id = {i.unit_id: i for i in rf.items}
        errors, n = [], 0
        for ed in body.items:
            item = by_id.get(ed.unit_id)
            if item is None:
                errors.append(f"{ed.unit_id}: bilinmeyen birim")
                continue
            edited = (ed.edited_translation or "").strip() or None
            try:
                new = item.model_validate({**item.model_dump(), "decision": ed.decision,
                                           "edited_translation": edited,
                                           "reviewer_note": ed.reviewer_note})
            except ValidationError as exc:
                errors.append(f"{ed.unit_id}: {_errors(exc)}")
                continue
            if new != item:
                n += 1
            by_id[ed.unit_id] = new
        if errors:
            raise HTTPException(422, errors)
        rf = rf.model_copy(update={"items": [by_id[i.unit_id] for i in rf.items]})
        atomic_write_text(path, rf.model_dump_json(indent=2))
        mgr.store.add_event(job_id, job["run"], time.time(), "qa", "info",
                            f"İnceleme kararları kaydedildi: {n} madde değişti, "
                            f"{len(rf.pending)} bekleyen")
        return {"changed": n, "pending": len(rf.pending)}

    # ------------------------------------------------------------------ çıktılar

    @app.get("/api/jobs/{job_id}/outputs")
    def outputs(job_id: str) -> dict[str, Any]:
        job_or_404(job_id)
        wd = mgr.work_dir(job_id)

        def rel(p: Path) -> str:
            return p.relative_to(wd).as_posix()

        def pngs(sub: str) -> list[str]:
            d = wd / sub
            return sorted(rel(p) for p in d.glob("*.png")) if d.is_dir() else []

        out_pdf = wd / "output.pdf"
        n_out = 0
        if out_pdf.exists():
            with pymupdf.open(out_pdf) as d:
                n_out = d.page_count
        return {
            "output_pdf": out_pdf.exists(),
            "output_pages": n_out,
            "source_pdf": mgr.source_pdf(job_id).exists(),
            "artifacts_bytes": mgr.job_artifacts_bytes(job_id),
            "qa_report": (wd / "qa_report.html").exists(),
            "glossary": (wd / "glossary.json").exists(),
            "review": (wd / "needs_review.json").exists(),
            "quality": (wd / "quality.json").exists(),
            "qa_images": pngs("qa"),
        }

    @app.get("/api/jobs/{job_id}/download")
    def download(job_id: str) -> FileResponse:
        job = job_or_404(job_id)
        out = mgr.output_pdf(job_id)
        if not out.exists():
            raise HTTPException(404, "çıktı PDF henüz yok")
        name = f"{Path(job['filename']).stem}_tr.pdf"
        return FileResponse(out, media_type="application/pdf", filename=name)

    @app.get("/api/jobs/{job_id}/source")
    def source(job_id: str) -> FileResponse:
        job = job_or_404(job_id)
        src = mgr.source_pdf(job_id)
        if not src.exists():
            raise HTTPException(404, "orijinal PDF ara dosyalarla birlikte temizlenmiş")
        return FileResponse(src, media_type="application/pdf",
                            filename=job["filename"], content_disposition_type="inline")

    @app.get("/api/jobs/{job_id}/pages/{n}.png")
    def page_png(job_id: str, n: int) -> FileResponse:
        """Çıktı PDF'inin n. sayfası (1 tabanlı) PNG önizleme; ilk istekte üretilir, önbelleklenir."""
        job_or_404(job_id)
        out = mgr.output_pdf(job_id)
        if not out.exists():
            raise HTTPException(404, "çıktı PDF henüz yok")
        png = mgr.work_dir(job_id) / "preview" / f"page_{n:04d}.png"
        if not png.exists() or png.stat().st_mtime < out.stat().st_mtime:
            with pymupdf.open(out) as d:
                if not 1 <= n <= d.page_count:
                    raise HTTPException(404, "sayfa yok")
                png.parent.mkdir(parents=True, exist_ok=True)
                tmp = png.with_name(f"{png.stem}.{os.getpid()}.{time.time_ns()}.tmp.png")
                try:
                    d[n - 1].get_pixmap(dpi=110).save(tmp)
                    tmp.replace(png)
                finally:
                    if tmp.exists():
                        tmp.unlink(missing_ok=True)
        return FileResponse(png, media_type="image/png", headers={"Cache-Control": "no-cache"})

    @app.get("/api/jobs/{job_id}/files/{rel:path}")
    def files(job_id: str, rel: str) -> FileResponse:
        job_or_404(job_id)
        target = safe_path(mgr.work_dir(job_id), rel)
        return FileResponse(target, content_disposition_type="inline")

    return app


def _errors(exc: ValidationError) -> str:
    return "; ".join(f"{'.'.join(str(x) for x in e['loc'])}: {e['msg']}" for e in exc.errors())


__all__ = ["clean_filename", "create_app", "safe_path"]
