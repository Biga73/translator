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

from .. import support
from ..config import Config, PROJECT_ROOT, load_config, resolve_path, server_spec
from ..llm.client import LlamaClient
from ..llm.server import adoption_problem, live_from_props
from ..llm.prompts import LANG_NAMES
from ..tm.store import TranslationMemory
from . import jobs, library
from .jobs import MANAGER, Busy

DIST = PROJECT_ROOT / "studio" / "dist"

# Окно студии и браузерный фолбэк открывают адрес сервера; 5173 — dev-сервер
# Vite, чей прокси пересылает заголовок Origin браузера как есть.
_ALLOWED_ORIGINS = (
    "http://127.0.0.1:8765",
    "http://localhost:8765",
    "http://127.0.0.1:5173",
    "http://localhost:5173",
)

app = FastAPI(title="Translator Studio", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(_ALLOWED_ORIGINS),
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def _local_host_guard(request, call_next):
    host = (request.headers.get("host") or "").split(":")[0].lower()
    if host not in ("127.0.0.1", "localhost", "::1"):
        return JSONResponse({"detail": f"Host not allowed: {host}"}, status_code=403)
    # CORS закрывает только чтение ответа: простой POST без тела и без
    # нестандартных заголовков браузер отправит с чужой страницы без
    # префлайта, и он дошёл бы — снял очередь, остановил задачу. Origin
    # браузер ставит сам и скрипт подделать не может: чужой — отказ.
    # Без Origin (curl, прямой вызов) проверять нечего.
    if request.method in ("POST", "PUT", "PATCH", "DELETE"):
        origin = request.headers.get("origin")
        if origin and origin not in _ALLOWED_ORIGINS:
            return JSONResponse({"detail": f"Origin not allowed: {origin}"}, status_code=403)
    return await call_next(request)


def _book(identifier: str) -> library.BookEntry:
    entry = library.resolve(identifier)
    if entry is None:
        raise HTTPException(404, "Книга не найдена")
    return entry


def _as_int(value: Any, default: int = 0) -> int:
    """Конфиг правится руками: кривое число не должно ронять /api/bootstrap."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _profile_serving(cfg: Config, name: str) -> tuple[int, int]:
    """ctx и слоты профиля — тем же кодом, что собирает команду запуска llama-server.

    Карточка модели и реальная команда не должны расходиться: сервер строит
    аргументы через `server_spec`, и здесь тот же резолвер (профиль важнее общих
    num_ctx/parallel). Конфиг правится руками, поэтому кривой профиль не должен
    ронять /api/bootstrap — откатываемся на общие значения.
    """
    try:
        spec = server_spec(cfg, name)
        return int(spec.ctx), max(1, int(spec.parallel))
    except (AttributeError, TypeError, ValueError):
        return (
            _as_int(getattr(cfg, "num_ctx", 0), 0) or 4096,
            max(1, _as_int(getattr(cfg, "parallel", 0), 0) or 1),
        )


def _model_profiles(cfg: Config, loaded_alias: str, props: dict[str, Any]) -> list[dict[str, Any]]:
    """Модели из реестра конфига: он единственный источник списка.

    Живой процесс добавляет только квант и признак загрузки: квант известен лишь для
    загруженного профиля, а вытягивать его из имени файла — выдумывать второй источник
    истины. `think_off` берётся из того же профиля: это намерение конфига, а не факт о GPU.
    """
    entries: list[dict[str, Any]] = []
    for name in sorted(cfg.models):
        profile = cfg.models.get(name)
        profile = profile if isinstance(profile, dict) else {}
        file_value = str(profile.get("file") or "")
        path = resolve_path(file_value) if file_value else None
        size = 0
        modified: float | None = None
        present = False
        if path is not None:
            try:
                stat = path.stat()
                present = path.is_file()
                size = stat.st_size if present else 0
                modified = stat.st_mtime if present else None
            except OSError:
                pass
        loaded = bool(loaded_alias) and name == loaded_alias
        ctx, slots = _profile_serving(cfg, name)
        entries.append(
            {
                "name": name,
                "file": str(path) if path else "",
                "size": size,
                "present": present,
                "modified_at": modified,
                "ctx": ctx,
                "parallel": slots,
                "draft": bool(profile.get("draft")),
                "template": bool(profile.get("template")),
                # Chip «без рассуждений» — только когда конфиг сам выключает thinking:
                # у TranslateGemma ключа нет, потому что она не рассуждает по природе,
                # и утверждать про неё «рассуждает» было бы враньём в интерфейсе.
                "think_off": profile.get("think") is False,
                "loaded": loaded,
                "quantization": (str(props.get("model_ftype") or "") or None) if loaded else None,
            }
        )
    return entries


def _llama_state(cfg: Config) -> dict[str, Any]:
    """Живой llama-server и реестр профилей. Ничего не запускает.

    «Сервер не запущен» — обычный успешный ответ: Студия поднимает процесс сама
    в момент задачи, поэтому между прогонами пустой порт — норма, а не авария.
    """
    binary = str(resolve_path(cfg.llama_bin))
    binary_found = os.path.isfile(binary)
    manager_state = jobs.server_status()
    # «Свой» сервер — тот, который подняла эта студия. Подхваченный чужой процесс
    # ей не принадлежит: его нельзя показать как собственный и нельзя убивать
    # молча, когда дочерней задаче нужен порт.
    owned = bool(manager_state.get("running")) and not manager_state.get("adopted")
    client = LlamaClient(base_url=cfg.llama_url)
    health = client.health()
    props: dict[str, Any] = {}
    if health != "down":
        try:
            props = client.props() or {}
        except Exception:  # noqa: BLE001 — сервер жив, но /props отдал чушь
            props = {}
    if "error" in props:
        # Во время загрузки GGUF сервер отвечает ошибкой и на /props.
        props = {}

    running = owned or health != "down"
    ready = health == "ok"
    loading = running and not ready
    loaded_alias = str(manager_state.get("alias") or props.get("model_alias") or "")
    if not loaded_alias and props.get("model_path"):
        # Без --alias сервер называет модель файлом: в карточке имени путь лишнее.
        loaded_alias = Path(str(props["model_path"])).name
    errors: list[str] = []
    # Чужой процесс на порту — не обязательно беда: перевод его подхватит, если
    # совпадут веса, chat-шаблон и ёмкость. Интерфейс обязан различать эти два
    # случая, иначе он пугает остановкой там, где задача просто заработает.
    adoptable = False
    if health != "down" and not owned and props:
        try:
            adoptable = (
                adoption_problem(live_from_props(props), server_spec(cfg, cfg.model)) is None
            )
        except ValueError:
            adoptable = False
    if not binary_found:
        errors.append(f"Не найден llama-server: {binary}. Укажите llama_bin в configs/default.yaml.")
    if not cfg.models:
        errors.append("В configs/default.yaml нет ни одного профиля models — переводить нечем.")

    return {
        "llama_url": cfg.llama_url,
        "llama_port": cfg.llama_port,
        "running": running,
        "owned": owned,
        "adoptable": adoptable,
        "ready": ready,
        "loading": loading,
        "alias": loaded_alias or None,
        "quantization": (str(props.get("model_ftype") or "") or None) if running else None,
        "slots": _as_int(props.get("total_slots"), manager_state.get("parallel") if owned else 0) or None,
        "uptime": manager_state.get("uptime") if owned else None,
        "binary": binary,
        "binary_found": binary_found,
        "models": _model_profiles(cfg, loaded_alias, props),
        "error": " ".join(errors),
    }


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
    llama = _llama_state(cfg)
    books = library.list_books()
    return {
        "config": {
            "model": cfg.model,
            "glossary_model": cfg.glossary_model,
            "num_ctx": cfg.num_ctx,
            "parallel": cfg.parallel,
            "temperature": cfg.temperature,
            "max_chars": cfg.max_chars,
            "max_blocks": cfg.max_blocks,
            "source_lang": cfg.source_lang,
            "target_lang": cfg.target_lang,
            "languages": [
                {"code": code, "name": name} for code, name in LANG_NAMES.items()
            ],
        },
        "llama": llama,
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
        "active_job": (MANAGER.active().snapshot(0, log=False) if MANAGER.active() else None),
        "queue": [job.snapshot(0, log=False) for job in MANAGER.queue()],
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
        target, duplicate = library.import_book(path)
    except (OSError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from exc
    entry = library.resolve(library.book_id(target))
    if entry is None:
        raise HTTPException(500, "Файл скопирован, но не виден в библиотеке")
    return {"book": entry.to_dict(), "duplicate": duplicate}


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
    payload["job"] = active.snapshot(0, log=False) if active and active.book_id == book_id else None
    payload["queued"] = any(job.book_id == book_id for job in MANAGER.queue())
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


@app.post("/api/books/{book_id}/quality-issue")
def book_quality_issue(
    book_id: str,
    body: dict | None = Body(default=None),
    open_browser: bool = True,
):
    """Issue по шаблону «Качество перевода» по замечаниям аудита.

    Из отчёта берутся глава, абзац, тип и формулировка замечания; абзацы
    оригинала и перевода (`source`/`target`) в ссылку не попадают.
    """
    entry = _book(book_id)
    report = library.audit_report(book_id)
    if report is None:
        raise HTTPException(404, "Аудит ещё не выполнялся")
    findings = report.get("findings") or []
    keys = {str(key) for key in ((body or {}).get("keys") or [])}
    chosen = [
        item
        for item in findings
        if not keys or f"{item.get('chapter')}:{item.get('block')}" in keys
    ]
    if not chosen:
        raise HTTPException(400, "Под выбранные замечания ничего не подошло")

    cfg = load_config()
    model = str((entry.run or {}).get("model") or cfg.model)
    kinds: dict[str, int] = {}
    for item in chosen:
        kind = str(item.get("kind") or "—")
        kinds[kind] = kinds.get(kind, 0) + 1
    kinds_line = ", ".join(f"{kind} ×{count}" for kind, count in sorted(kinds.items()))
    chapters = sorted({int(item.get("chapter", 0)) + 1 for item in chosen})
    shown = ", ".join(str(chapter) for chapter in chapters[:8])
    if len(chapters) > 8:
        shown += "…"
    glossary = report.get("glossary") or []
    stage = (
        f"Студия, `translator audit`: замечаний {len(chosen)} ({kinds_line}), "
        f"главы {shown}. Проверено блоков {report.get('checked_blocks', 0)}, "
        f"покрытие глоссария {round(float(report.get('glossary_coverage', 1.0)) * 100)}%. "
        f"Перевод: модель {model}, Book Memory "
        f"{'собрана' if entry.memory else 'не собрана'}, имён в глоссарие {len(glossary)}, "
        f"translator {support.package_version()}."
    )
    url = support.quality_url(
        book=Path(entry.path).name,
        model=model,
        stage=stage,
        findings=support.findings_list(chosen),
    )
    opened = bool(support.open_in_browser(url)) if open_browser else False
    return {"url": url, "opened": opened, "count": len(chosen)}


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
    return FileResponse(path, headers={"Cache-Control": "private, max-age=86400, immutable"})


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
        path = library.memory_file_for(entry)
        if path is None:
            # Ключ книги с форматом — своя память; старое имя без формата общее
            # для одноимённых файлов, и его владелец подтверждает поле `source`.
            # Чужой файл не открывается на правку: правки уехали бы в память
            # другой книги.
            raise HTTPException(404, "Память этой книги ещё не собрана")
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


def _start(
    kind: str,
    entry: library.BookEntry,
    options: dict[str, Any],
    runner,
    *,
    enqueue: bool = False,
    meta: dict[str, Any] | None = None,
):
    try:
        job = MANAGER.start(kind, entry, options, runner, enqueue=enqueue, meta=meta)
    except Busy as exc:
        raise HTTPException(409, str(exc)) from exc
    return job.snapshot(0, log=False)


def _job_meta(entry: library.BookEntry, options: dict[str, Any]) -> dict[str, Any]:
    """Что показать в очереди: модель, этапы и сколько это займёт."""
    return {
        "model": options.get("model"),
        "chapters": options.get("chapters"),
        "think": options.get("think"),
        "build_memory": bool(options.get("build_memory", True)),
        "memory_missing": not entry.memory,
        "auto_audit": bool(options.get("auto_audit", True)),
        "auto_fix": bool(options.get("auto_fix", True)),
        "blocks": entry.blocks,
        "estimate_seconds": jobs.planned_seconds(entry),
        "source_lang": options.get("source_lang") or entry.source_lang,
        "target_lang": options.get("target_lang") or entry.target_lang,
    }


def _queue_state() -> dict[str, Any]:
    active = MANAGER.active()
    return {
        "active": active.snapshot(0, log=False) if active else None,
        "queue": [job.snapshot(0, log=False) for job in MANAGER.queue()],
    }


def _translate_options(body: dict[str, Any]) -> dict[str, Any]:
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
    return {
        "model": model,
        "chapters": chapters,
        "think": body.get("think"),
        "source_lang": body.get("source_lang"),
        "target_lang": body.get("target_lang"),
        "auto_audit": bool(body.get("auto_audit", True)),
        "auto_fix": bool(body.get("auto_fix", True)),
        "build_memory": bool(body.get("build_memory", True)),
        "memory_fresh": bool(body.get("memory_fresh", False)),
    }


@app.post("/api/books/{book_id}/translate")
def start_translate(book_id: str, body: dict = Body(...)):
    entry = _book(book_id)
    options = _translate_options(body)
    return _start(
        "translate",
        entry,
        options,
        jobs.translate,
        enqueue=bool(body.get("enqueue")),
        meta=_job_meta(entry, options),
    )


@app.post("/api/queue")
def queue_add(body: dict = Body(...)):
    """Несколько книг в очередь одним запросом — запуск на ночь."""
    options = _translate_options(body)
    book_ids = [str(item) for item in (body.get("book_ids") or [])]
    if not book_ids:
        raise HTTPException(400, "Не выбраны книги")
    taken = MANAGER.busy_books()
    queued: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for identifier in book_ids:
        entry = library.resolve(identifier)
        if entry is None:
            skipped.append({"book_id": identifier, "title": identifier, "reason": "книга не найдена"})
            continue
        if entry.id in taken:
            skipped.append({"book_id": entry.id, "title": entry.title, "reason": "уже переводится или в очереди"})
            continue
        if entry.status == "translated" and bool(body.get("skip_done", False)):
            skipped.append({"book_id": entry.id, "title": entry.title, "reason": "перевод уже готов"})
            continue
        job = _start(
            "translate",
            entry,
            options,
            jobs.translate,
            enqueue=True,
            meta=_job_meta(entry, options),
        )
        queued.append(job)
        taken.add(entry.id)
    return {"queued": queued, "skipped": skipped, **_queue_state()}


@app.post("/api/queue/remove")
def queue_remove(body: dict = Body(default={})):
    job_id = str(body.get("job_id") or "")
    return {"removed": MANAGER.remove(job_id), **_queue_state()}


@app.post("/api/queue/move")
def queue_move(body: dict = Body(default={})):
    job_id = str(body.get("job_id") or "")
    delta = int(body.get("delta") or 0)
    return {"moved": MANAGER.move(job_id, delta), **_queue_state()}


@app.post("/api/queue/clear")
def queue_clear():
    return {"cleared": MANAGER.clear(), **_queue_state()}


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
    meta = {"model": options["model"], "blocks": entry.blocks, "memory_missing": not entry.memory}
    return _start("memory", entry, options, jobs.build_memory, meta=meta)


@app.get("/api/jobs/{job_id}")
def job_state(job_id: str, after: int = 0):
    job = MANAGER.get(job_id)
    if job is None:
        raise HTTPException(404, "Задача не найдена")
    return job.snapshot(after)


@app.post("/api/jobs/{job_id}/stop")
def job_stop(job_id: str):
    return {"stopped": MANAGER.stop(job_id)}


def _issue_command(
    snap: dict[str, Any],
    meta: dict[str, Any],
    entry: library.BookEntry | None,
    name: str,
) -> str:
    """Команда, равная нажатию кнопки в интерфейсе, — чтобы её можно было повторить.

    Пути в issue сокращаются до имён файлов (репорт правки живёт внутри
    репозитория и идёт относительным путём). Строится только из meta: раннеры
    пишут туда разрешённые факты (`model`, `think`, пары языков), а не сырые
    опции карточки — иначе репорт советует то, чего прогон не делал.
    """
    kind = str(snap.get("kind") or "translate")
    if kind == "audit":
        parts = ["translator", "audit", f'"{name}"']
        if entry is not None and entry.output:
            parts.append(f'"{Path(entry.output).name}"')
        if meta.get("chapters"):
            parts += ["--chapters", str(meta["chapters"])]
        return " ".join(parts)
    if kind == "fix":
        parts = ["translator", "fix", f'"{name}"']
        if entry is not None and entry.output:
            parts += ["--output", f'"{Path(entry.output).name}"']
        if meta.get("report"):
            parts += ["--report", f'"{meta["report"]}"']
        if meta.get("model"):
            parts += ["--model", str(meta["model"])]
        if meta.get("think") is True:
            parts.append("--think")
        elif meta.get("think") is False:
            parts.append("--no-think")
        if meta.get("dry_run"):
            parts.append("--dry-run")
        return " ".join(parts)
    if kind == "memory":
        # память строит дочерний `translator glossary` — команда та же
        parts = ["translator", "glossary", f'"{name}"']
        if meta.get("model"):
            parts += ["--model", str(meta["model"])]
        if meta.get("source_lang"):
            parts += ["--from", str(meta["source_lang"])]
        if meta.get("target_lang"):
            parts += ["--to", str(meta["target_lang"])]
        if meta.get("fresh"):
            parts.append("--fresh")
        if meta.get("think"):
            parts.append("--think")
        return " ".join(parts)
    parts = ["translator", "translate", f'"{name}"']
    if meta.get("target_lang"):
        parts += ["--to", str(meta["target_lang"])]
    if meta.get("model"):
        parts += ["--model", str(meta["model"])]
    if meta.get("chapters"):
        parts += ["--limit-chapters", str(meta["chapters"])]
    if meta.get("think") is False:
        parts.append("--no-think")
    if not meta.get("build_memory", True) and meta.get("memory_missing"):
        # --no-memory честен, только когда памяти не было вовсе: иначе студия
        # всё равно подмешала бы существующую, а репорт предлагал бы её игнорировать
        parts.append("--no-memory")
    return " ".join(parts)


@app.post("/api/jobs/{job_id}/issue")
def job_issue(job_id: str, open_browser: bool = True):
    """Баг-репорт по завершившейся задаче: открывает GitHub с уже собранным текстом."""
    job = MANAGER.get(job_id)
    if job is None:
        raise HTTPException(404, "Задача не найдена")
    snap = job.snapshot(0)
    meta = snap.get("meta") or {}
    entry = library.resolve(str(snap.get("book_id") or ""))
    name = Path(entry.path).name if entry else str(snap.get("book_title") or "книга")
    cfg = load_config()
    error = str(snap.get("error") or "").strip() or "Задача завершилась без текста ошибки — см. журнал."
    body = support.issue_body(
        command=_issue_command(snap, meta, entry, name),
        error=error,
        detail=support.last_log_lines(snap.get("lines") or []),
        env=support.environment(cfg, model=str(meta.get("model") or cfg.model)),
        book=name,
    )
    url = support.issue_url(title=error.splitlines()[0][:80], body=body)
    opened = bool(support.open_in_browser(url)) if open_browser else False
    return {"url": url, "opened": opened}


@app.get("/api/jobs")
def jobs_list():
    return _queue_state()


@app.get("/api/settings")
def settings():
    cfg = load_config()
    return {
        "config": {
            "model": cfg.model,
            "glossary_model": cfg.glossary_model,
            "llama_url": cfg.llama_url,
            "llama_port": cfg.llama_port,
            "llama_bin": str(resolve_path(cfg.llama_bin)),
            "models": sorted(cfg.models),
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
