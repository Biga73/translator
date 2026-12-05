"""Local HTTP API and static host for Translator Studio.

The server only listens on 127.0.0.1. It is started by ``translator.studio``
(inside a native pywebview window) and can also be run headless:

    python -m translator.studio.server
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from ..config import PROJECT_ROOT, load_config, resolve_path
from ..llm.client import OllamaClient, OllamaError
from ..llm.prompts import LANG_NAMES
from ..memory.analyzer import default_memory_path
from ..tm.store import TranslationMemory
from . import jobs, library
from .jobs import MANAGER, Busy

DIST = PROJECT_ROOT / "studio" / "dist"

app = FastAPI(title="Translator Studio", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:8765",
        "http://localhost:8765",
        "http://127.0.0.1:5173",
        "http://localhost:5173",
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def _local_host_guard(request, call_next):
    host = (request.headers.get("host") or "").split(":")[0].lower()
    if host not in ("127.0.0.1", "localhost", "::1"):
        return JSONResponse({"detail": f"Host not allowed: {host}"}, status_code=403)
    return await call_next(request)


def _book(identifier: str) -> library.BookEntry:
    entry = library.resolve(identifier)
    if entry is None:
        raise HTTPException(404, "Книга не найдена")
    return entry


def _model_entries() -> tuple[bool, list[dict[str, Any]], str]:
    cfg = load_config()
    client = OllamaClient(base_url=cfg.ollama_url, model=cfg.model)
    try:
        tags = client.tags()
    except OllamaError as exc:
        return False, [], str(exc)
    models: list[dict[str, Any]] = []
    for item in tags:
        details = item.get("details") or {}
        models.append(
            {
                "name": item.get("name"),
                "size": item.get("size") or 0,
                "modified_at": item.get("modified_at"),
                "family": details.get("family"),
                "parameter_size": details.get("parameter_size"),
                "quantization": details.get("quantization_level"),
            }
        )
    models.sort(key=lambda item: str(item["name"]))
    return True, models, ""


def _tm_count() -> int:
    path = resolve_path(load_config().tm_path)
    if not path.exists():
        return 0
    try:
        tm = TranslationMemory(path)
        try:
            return tm.count()
        finally:
            tm.close()
    except Exception:
        return 0


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/bootstrap")
def bootstrap():
    cfg = load_config()
    online, models, error = _model_entries()
    books = library.list_books()
    return {
        "config": {
            "model": cfg.model,
            "glossary_model": cfg.glossary_model,
            "ollama_url": cfg.ollama_url,
            "num_ctx": cfg.num_ctx,
            "temperature": cfg.temperature,
            "max_chars": cfg.max_chars,
            "max_blocks": cfg.max_blocks,
            "source_lang": cfg.source_lang,
            "target_lang": cfg.target_lang,
            "languages": [
                {"code": code, "name": name} for code, name in LANG_NAMES.items()
            ],
        },
        "ollama": {"online": online, "models": models, "error": error},
        "paths": {
            "project": str(PROJECT_ROOT),
            "input": str(PROJECT_ROOT / "data" / "input"),
            "output": str(PROJECT_ROOT / "data" / "output"),
            "reports": str(PROJECT_ROOT / "data" / "reports"),
            "audit": str(PROJECT_ROOT / "data" / "audit"),
        },
        "tm_records": _tm_count(),
        "counts": {
            "books": len(books),
            "translated": sum(1 for b in books if b.status == "translated"),
            "attention": sum(1 for b in books if b.status == "attention"),
            "memory": sum(1 for b in books if b.memory),
        },
        "active_job": (MANAGER.active().snapshot(0) if MANAGER.active() else None),
    }


@app.get("/api/library")
def library_list():
    books = [entry.to_dict() for entry in library.list_books()]
    return {
        "books": books,
        "counts": {
            "books": len(books),
            "translated": sum(1 for b in books if b["status"] == "translated"),
            "attention": sum(1 for b in books if b["status"] == "attention"),
            "memory": sum(1 for b in books if b["memory"]),
        },
    }


@app.post("/api/library/import")
def library_import(body: dict = Body(...)):
    path = str(body.get("path") or "").strip()
    if not path:
        raise HTTPException(400, "Не выбран файл")
    try:
        target = library.import_book(path)
    except (OSError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from exc
    entry = library.resolve(library.book_id(target))
    if entry is None:
        raise HTTPException(500, "Файл скопирован, но не виден в библиотеке")
    return {"book": entry.to_dict()}


@app.post("/api/library/pick")
def library_pick():
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        path = filedialog.askopenfilename(
            title="Выберите книгу",
            filetypes=[
                ("Книги", "*.epub *.docx"),
                ("EPUB", "*.epub"),
                ("DOCX", "*.docx"),
                ("Все файлы", "*.*"),
            ],
        )
        root.destroy()
        return {"path": path or ""}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(500, f"Диалог недоступен: {exc}") from exc


@app.get("/api/books/{book_id}")
def book_detail(book_id: str):
    payload = library.detail(book_id)
    if payload is None:
        raise HTTPException(404, "Книга не найдена")
    entry = _book(book_id)
    active = MANAGER.active()
    payload["job"] = active.snapshot(0) if active and active.book_id == book_id else None
    payload["audit"] = library.audit_report(book_id)
    memory_payload = library.memory_data(book_id)
    summary = (payload.get("book") or {}).get("memory") or {}
    if memory_payload:
        memory_payload["edited"] = summary.get("edited", False)
        memory_payload["source_changed"] = summary.get("source_changed", False)
        memory_payload["file_time"] = summary.get("file_time")
    payload["memory"] = memory_payload
    payload["last_fix"] = library.last_fix(book_id)
    payload["issues_file"] = library.issues_file(book_id)
    payload["output"] = {
        "path": entry.output,
        "size": entry.output_size,
        "time": entry.output_time,
    }
    return payload


@app.get("/api/books/{book_id}/audit")
def book_audit(book_id: str):
    _book(book_id)
    report = library.audit_report(book_id)
    if report is None:
        raise HTTPException(404, "Аудит ещё не выполнялся")
    return report


@app.get("/api/books/{book_id}/memory")
def book_memory(book_id: str):
    _book(book_id)
    data = library.memory_data(book_id)
    return {"memory": data, "summary": library.memory_summary(book_id)}


@app.get("/api/books/{book_id}/cover")
def book_cover(book_id: str):
    _book(book_id)
    path = library.cover_path(book_id)
    if path is None:
        raise HTTPException(404, "Обложка не найдена")
    return FileResponse(path, headers={"Cache-Control": "max-age=86400"})


@app.post("/api/books/{book_id}/open")
def book_open(book_id: str, body: dict = Body(default={})):
    entry = _book(book_id)
    target = str(body.get("target") or "output")
    if target == "output":
        path = Path(entry.output) if entry.output else None
        if path is None or not path.exists():
            raise HTTPException(404, "Перевод ещё не готов")
    elif target == "source":
        path = Path(entry.path)
    elif target == "folder":
        path = Path(entry.path).parent
    elif target == "memory":
        path = default_memory_path(entry.path, entry.target_lang)
    else:
        raise HTTPException(400, "Неизвестная цель")
    if not path.exists():
        raise HTTPException(404, "Файл не найден")
    if os.name != "nt":
        raise HTTPException(501, "Открытие доступно только в Windows")
    os.startfile(path)  # type: ignore[attr-defined]
    return {"opened": str(path)}


@app.get("/api/glossary")
def glossary(source_lang: str = "", target_lang: str = ""):
    cfg = load_config()
    return library.glossary_data(
        source_lang or cfg.source_lang, target_lang or cfg.target_lang
    )


def _start(kind: str, entry: library.BookEntry, options: dict[str, Any], runner):
    try:
        job = MANAGER.start(kind, entry, options, runner)
    except Busy as exc:
        raise HTTPException(409, str(exc)) from exc
    return job.snapshot(0)


@app.post("/api/books/{book_id}/translate")
def start_translate(book_id: str, body: dict = Body(...)):
    entry = _book(book_id)
    model = str(body.get("model") or "").strip()
    if not model:
        raise HTTPException(400, "Не выбрана модель")
    chapters = body.get("chapters")
    try:
        chapters = int(chapters) if chapters not in (None, "", 0) else None
    except (TypeError, ValueError):
        raise HTTPException(400, "Неверное число глав") from None
    if chapters is not None and chapters < 1:
        chapters = None
    options = {
        "model": model,
        "chapters": chapters,
        "think": body.get("think"),
        "source_lang": body.get("source_lang"),
        "target_lang": body.get("target_lang"),
        "auto_audit": bool(body.get("auto_audit", True)),
        "auto_fix": bool(body.get("auto_fix", True)),
    }
    return _start("translate", entry, options, jobs.translate)


@app.post("/api/books/{book_id}/audit")
def start_audit(book_id: str):
    entry = _book(book_id)
    return _start("audit", entry, {}, jobs.audit)


@app.post("/api/books/{book_id}/fix")
def start_fix(book_id: str, body: dict = Body(...)):
    entry = _book(book_id)
    options = {
        "keys": body.get("keys") or [],
        "severity": body.get("severity") or "all",
        "kinds": body.get("kinds") or [],
        "model": body.get("model"),
        "think": body.get("think"),
        "dry_run": bool(body.get("dry_run", False)),
    }
    return _start("fix", entry, options, jobs.fix)


@app.post("/api/books/{book_id}/memory/build")
def start_memory(book_id: str, body: dict = Body(...)):
    entry = _book(book_id)
    options = {
        "model": body.get("model"),
        "fresh": bool(body.get("fresh", False)),
        "think": body.get("think"),
    }
    return _start("memory", entry, options, jobs.build_memory)


@app.get("/api/jobs/{job_id}")
def job_state(job_id: str, after: int = 0):
    job = MANAGER.get(job_id)
    if job is None:
        raise HTTPException(404, "Задача не найдена")
    return job.snapshot(after)


@app.post("/api/jobs/{job_id}/stop")
def job_stop(job_id: str):
    return {"stopped": MANAGER.stop(job_id)}


@app.get("/api/jobs")
def jobs_list():
    active = MANAGER.active()
    return {"active": active.snapshot(0) if active else None}


@app.get("/api/settings")
def settings():
    cfg = load_config()
    return {
        "config": {
            "model": cfg.model,
            "glossary_model": cfg.glossary_model,
            "ollama_url": cfg.ollama_url,
            "num_ctx": cfg.num_ctx,
            "temperature": cfg.temperature,
            "max_chars": cfg.max_chars,
            "max_blocks": cfg.max_blocks,
            "timeout": cfg.timeout,
            "tm_path": cfg.tm_path,
        },
        "tm_records": _tm_count(),
        "audit_file": str(PROJECT_ROOT / "data" / "audit"),
        "reports": str(PROJECT_ROOT / "data" / "reports"),
    }


@app.get("/{full_path:path}", include_in_schema=False)
def spa(full_path: str):
    if full_path.startswith("api/"):
        raise HTTPException(404, "Not found")
    index = DIST / "index.html"
    if full_path:
        candidate = (DIST / full_path).resolve()
        try:
            inside = candidate.is_relative_to(DIST.resolve())
        except ValueError:
            inside = False
        if inside and candidate.is_file():
            return FileResponse(candidate)
    if index.is_file():
        return FileResponse(index)
    return JSONResponse(
        {
            "detail": "Интерфейс ещё не собран",
            "hint": "cd studio && npm install && npm run build",
        },
        status_code=503,
    )


def main() -> None:
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8765, log_level="warning")


if __name__ == "__main__":
    main()
