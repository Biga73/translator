"""Background jobs for the Studio.

Only one heavy job runs at a time: a single RTX 3090 is shared by the
translation and the glossary model, so a second LLM run would only thrash
VRAM. Audit and repair still go through the same queue for predictable logs.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import traceback
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from ..config import PROJECT_ROOT, load_config, resolve_path
from ..documents.epub import EpubDocument
from ..glossary.loader import load_glossary
from ..llm.client import OllamaClient, OllamaError
from ..memory.analyzer import default_memory_path, file_sha256
from ..memory.book import load_memory
from ..pipeline.runner import Stats, translate_chapters
from ..quality.audit import audit_books
from ..quality.runlog import (
    IssueLog,
    fixes_log_path,
    issues_log_path,
    now_iso,
    reports_dir,
    run_log_path,
    write_json,
)
from . import library
from .library import BookEntry, DATA, STUDIO_DIR


class Busy(RuntimeError):
    pass


def _tone(text: str) -> str:
    low = text.lower()
    if any(
        marker in low
        for marker in (
            "ошибка",
            "error",
            "fatal",
            "traceback",
            "не найдена",
            "не удалось",
            "недоступна",
        )
    ):
        return "error"
    if any(marker in low for marker in ("внимание", "⚠", "fallback", "останов")):
        return "warn"
    if any(marker in low for marker in ("готово", "файл:", "проверка завершена", "ok")):
        return "ok"
    return "info"


def _stats_dict(stats: Stats) -> dict[str, Any]:
    return {
        "chapters": stats.chapters,
        "segments": stats.segments,
        "cached": stats.cached,
        "translated": stats.translated,
        "pending": stats.pending,
        "fallbacks": stats.fallbacks,
        "failed": stats.failed,
        "seconds": round(stats.seconds, 1),
        "prompt_tokens": stats.prompt_tokens,
        "eval_tokens": stats.eval_tokens,
        "issues": len(stats.issues),
        "cancelled": stats.cancelled,
    }


@dataclass
class Job:
    id: str
    kind: str
    book_id: str
    book_title: str
    created: float = field(default_factory=time.time)
    status: str = "queued"
    started: float | None = None
    finished: float | None = None
    lines: list[dict[str, Any]] = field(default_factory=list)
    seq: int = 0
    progress: dict[str, Any] = field(default_factory=dict)
    result: dict[str, Any] | None = None
    error: str | None = None
    cancel: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def emit(self, text: str) -> None:
        text = str(text).rstrip()
        if not text:
            return
        with self.lock:
            self.seq += 1
            self.lines.append({"i": self.seq, "t": text, "tone": _tone(text)})
            if len(self.lines) > 5000:
                del self.lines[:1000]

    def update(self, **values: Any) -> None:
        with self.lock:
            self.progress.update(values)
            self.progress["updated"] = time.time()

    def snapshot(self, after: int = 0) -> dict[str, Any]:
        with self.lock:
            lines = [line for line in self.lines if line["i"] > after]
            return {
                "id": self.id,
                "kind": self.kind,
                "book_id": self.book_id,
                "book_title": self.book_title,
                "status": self.status,
                "created": self.created,
                "started": self.started,
                "finished": self.finished,
                "elapsed": (self.finished or time.time()) - (self.started or self.created),
                "progress": dict(self.progress),
                "result": self.result,
                "error": self.error,
                "lines": lines,
                "next": self.seq,
            }


class JobManager:
    def __init__(self) -> None:
        self._jobs: "OrderedDict[str, Job]" = OrderedDict()
        self._active: Job | None = None
        self._lock = threading.Lock()
        self._counter = 0

    def _create(self, kind: str, entry: BookEntry) -> Job:
        # Caller holds self._lock.
        self._counter += 1
        job = Job(
            id=f"j{self._counter}-{int(time.time())}",
            kind=kind,
            book_id=entry.id,
            book_title=entry.title,
        )
        self._jobs[job.id] = job
        while len(self._jobs) > 20:
            old_id, old = self._jobs.popitem(last=False)
            if old.status in ("queued", "running", "stopping"):
                self._jobs[old_id] = old
                break
        return job

    def active(self) -> Job | None:
        with self._lock:
            job = self._active
            if job and job.status in ("queued", "running", "stopping"):
                return job
            return None

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def start(
        self,
        kind: str,
        entry: BookEntry,
        options: dict[str, Any],
        runner: Callable[[Job, BookEntry, dict[str, Any]], None],
    ) -> Job:
        with self._lock:
            if self._active and self._active.status in ("queued", "running", "stopping"):
                raise Busy("Уже выполняется другая задача — дождитесь её окончания.")
            job = self._create(kind, entry)
            self._active = job
        thread = threading.Thread(
            target=self._run, args=(job, runner, entry, options), daemon=True
        )
        thread.start()
        return job

    def _run(
        self,
        job: Job,
        runner: Callable[[Job, BookEntry, dict[str, Any]], None],
        entry: BookEntry,
        options: dict[str, Any],
    ) -> None:
        job.status = "running"
        job.started = time.time()
        try:
            runner(job, entry, options)
            job.status = "cancelled" if job.cancel.is_set() else "done"
        except Exception as exc:  # noqa: BLE001 - surfaced in the UI log
            job.status = "error"
            job.error = f"{type(exc).__name__}: {exc}" if not isinstance(exc, RuntimeError) else str(exc)
            job.emit(f"Ошибка: {exc}")
            if not isinstance(exc, (RuntimeError, ValueError, FileNotFoundError, OllamaError)):
                job.emit(traceback.format_exc())
        finally:
            job.finished = time.time()
            library.invalidate(entry.id)
            with self._lock:
                if self._active is job:
                    self._active = None

    def stop(self, job_id: str) -> bool:
        job = self.get(job_id)
        if job is None or job.status not in ("queued", "running"):
            return False
        job.cancel.set()
        job.status = "stopping"
        job.emit("Останавливаю: текущий чанк будет дописан, прогресс сохранится в TM")
        return True


MANAGER = JobManager()


# ------------------------------------------------------------------ helpers
def _output_path(entry: BookEntry, lang: str) -> Path:
    return DATA / "output" / f"{Path(entry.path).stem}.{lang}.epub"


def _audit_path(entry: BookEntry) -> Path:
    return DATA / "audit" / f"{Path(entry.path).stem}.json"


def _last_jsonl(path: Path) -> dict[str, Any]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return {}
    for line in reversed(lines):
        if not line.strip():
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            return {}
        return data if isinstance(data, dict) else {}
    return {}


def _audit(job: Job, entry: BookEntry, chapters: int | None = None) -> dict[str, Any]:
    output_path = Path(entry.output) if entry.output else _output_path(entry, entry.target_lang)
    if not output_path.exists():
        raise ValueError(f"Нет переведённого файла: {output_path}")
    memory_path = default_memory_path(entry.path)
    memory = load_memory(memory_path) if memory_path.exists() else None
    job.emit("Проверяю блоки, числа и inline-разметку…")
    report = audit_books(entry.path, output_path, memory=memory, chapter_limit=chapters)
    path = _audit_path(entry)
    write_json(path, report.to_dict())
    job.emit(
        f"Аудит: ошибок {len(report.errors)}, предупреждений {len(report.warnings)}, "
        f"блоков {report.checked_blocks}, глоссарий {report.glossary_coverage:.1%}"
    )
    if report.errors:
        for finding in report.errors[:10]:
            job.emit(f"  ! {finding.format()}")
        if len(report.errors) > 10:
            job.emit(f"  … ещё {len(report.errors) - 10} ошибок")
    summary = {
        "errors": len(report.errors),
        "warnings": len(report.warnings),
        "checked_blocks": report.checked_blocks,
        "source_blocks": report.source_blocks,
        "output_blocks": report.output_blocks,
        "source_chapters": report.source_chapters,
        "glossary_coverage": round(report.glossary_coverage, 4),
    }
    return {"path": str(path), "summary": summary}


def _save_atomic(document: EpubDocument, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp.epub")
    document.save(temporary)
    os.replace(temporary, output)


def _run_cli(job: Job, args: list[str]) -> int:
    command = [sys.executable, "-m", "translator", *args]
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    src = str(PROJECT_ROOT / "src")
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    process = subprocess.Popen(
        command,
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=env,
        creationflags=flags,
    )
    assert process.stdout is not None
    for line in process.stdout:
        job.emit(line.rstrip())
        if job.cancel.is_set():
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
            job.emit("Процесс остановлен, контрольная точка сохранена")
            break
    code = process.wait()
    if code != 0 and not job.cancel.is_set():
        raise RuntimeError(f"Команда translator завершилась с кодом {code}")
    return code


# ------------------------------------------------------------------ runners
def translate(job: Job, entry: BookEntry, options: dict[str, Any]) -> None:
    cfg = load_config()
    model = (options.get("model") or cfg.model).strip()
    cfg.model = model
    think = options.get("think")
    think = None if think is None else bool(think)
    chapters = options.get("chapters") or None
    chapters = int(chapters) if chapters else None
    auto_audit = bool(options.get("auto_audit", True))

    document = EpubDocument(entry.path)
    if not document.chapters:
        raise ValueError("В EPUB не найдено текстовых глав")
    job.emit(f"EPUB: {Path(entry.path).name} — глав с текстом: {len(document.chapters)}")
    if chapters:
        job.emit(f"Ограничение: первые {chapters} глав")

    tm_path = resolve_path(cfg.tm_path)
    from ..tm.store import TranslationMemory

    tm = TranslationMemory(tm_path, model=cfg.model)
    job.emit(f"Память переводов: {tm_path} (записей: {tm.count()})")

    glossary_path = PROJECT_ROOT / "glossary" / "names.yaml"
    glossary = load_glossary(glossary_path) if glossary_path.exists() else None
    if glossary:
        job.emit(f"Глоссарий: {len(glossary.terms)} терминов, {len(glossary.keep)} имён")

    memory_path = default_memory_path(entry.path)
    memory = None
    if memory_path.exists():
        try:
            memory = load_memory(memory_path)
        except ValueError as exc:
            job.emit(f"Внимание: память книги не прочитана: {exc}")
        if memory:
            job.emit(
                f"Память книги: персонажей {len(memory.characters)}, "
                f"терминов {len(memory.terms)}"
            )

    client = OllamaClient(
        base_url=cfg.ollama_url,
        model=cfg.model,
        num_ctx=cfg.num_ctx,
        temperature=cfg.temperature,
        timeout=cfg.timeout,
        think=think,
    )
    try:
        available = client.list_models()
    except OllamaError as exc:
        tm.close()
        raise RuntimeError(str(exc)) from exc
    if cfg.model not in available and f"{cfg.model}:latest" not in available:
        tm.close()
        raise RuntimeError(
            f"Модель «{cfg.model}» не найдена в Ollama. Скачайте её: ollama pull {cfg.model}"
        )

    issue_log = IssueLog(issues_log_path(entry.path), document.chapters, progress=job.emit)
    started = now_iso()
    started_at = time.perf_counter()
    baseline: dict[str, int] = {}

    def on_progress(done: int, total: int, chunk: int, chunks: int) -> None:
        if chunk == 0:
            baseline["done"] = done
            job.update(
                done=done, total=total, chunk=0, chunks=chunks, eta=None, elapsed=0, base=done
            )
            return
        elapsed = time.perf_counter() - started_at
        worked = max(done - baseline.get("done", 0), 0)
        eta = (elapsed / worked * (total - done)) if worked > 8 else None
        job.update(
            done=done,
            total=total,
            chunk=chunk,
            chunks=chunks,
            eta=eta,
            elapsed=elapsed,
            base=baseline.get("done", 0),
        )

    job.emit("Перевод запущен")
    try:
        stats, chapter_targets = translate_chapters(
            document.chapters,
            cfg,
            client=client,
            tm=tm,
            glossary=glossary,
            memory=memory,
            limit_chapters=chapters,
            progress=job.emit,
            on_issue=issue_log,
            should_stop=job.cancel.is_set,
            on_progress=on_progress,
        )
    finally:
        tm.close()

    selected = document.chapters[:chapters] if chapters else document.chapters
    run_record = {
        "command": "translate",
        "studio": True,
        "source": str(entry.path),
        "source_sha256": file_sha256(entry.path),
        "output": str(_output_path(entry, cfg.target_lang)),
        "model": cfg.model,
        "think": think,
        "source_lang": cfg.source_lang,
        "target_lang": cfg.target_lang,
        "tm": str(tm_path),
        "memory": str(memory_path) if memory else None,
        "glossary": str(glossary_path) if glossary else None,
        "limit_chapters": chapters,
        "started": started,
        "stats": _stats_dict(stats),
        "issues_file": str(issue_log.path),
        "cancelled": stats.cancelled,
    }

    if stats.cancelled:
        write_json(run_log_path(entry.path), {**run_record, "finished": now_iso()})
        job.result = {
            "cancelled": True,
            "stats": _stats_dict(stats),
            "note": "Перевод остановлен, готовые блоки сохранены в памяти переводов",
        }
        job.emit(
            f"Остановлено: готово {stats.cached + stats.translated} из {stats.segments}, "
            "повторный запуск продолжит с этого места"
        )
        return

    for chapter, translations in zip(selected, chapter_targets):
        chapter.apply(translations)
    output = _output_path(entry, cfg.target_lang)
    _save_atomic(document, output)
    run_record["finished"] = now_iso()
    write_json(run_log_path(entry.path), run_record)
    job.emit(f"Файл: {output}")
    job.emit(
        f"Готово: переведено {stats.translated}, из памяти {stats.cached}, "
        f"fallback {stats.fallbacks}, ошибок {stats.failed}, "
        f"{stats.seconds:.0f} c, {stats.tokens_per_second:.1f} tok/s"
    )
    job.update(done=stats.segments, total=stats.segments, eta=0)
    if stats.failed:
        job.emit(
            f"Внимание: {stats.failed} блоков не переведены — в книге остался исходный "
            "текст, повторный запуск попробует их снова"
        )

    audit = None
    if auto_audit:
        try:
            audit = _audit(job, entry, chapters)
        except Exception as exc:  # noqa: BLE001 - audit must not fail the translation
            job.emit(f"Внимание: аудит не выполнен: {exc}")

    job.result = {
        "output": str(output),
        "stats": _stats_dict(stats),
        "failed": stats.failed,
        "warning": (
            f"{stats.failed} блоков не переведены — в книге остался исходный текст"
            if stats.failed
            else None
        ),
        "audit": (audit or {}).get("summary"),
    }


def audit(job: Job, entry: BookEntry, options: dict[str, Any]) -> None:
    chapters = options.get("chapters") or None
    result = _audit(job, entry, int(chapters) if chapters else None)
    job.result = result
    job.emit("Проверка завершена")


def fix(job: Job, entry: BookEntry, options: dict[str, Any]) -> None:
    if not entry.output or not Path(entry.output).exists():
        raise ValueError("Нет переведённого файла — сначала выполните перевод")
    report_path = _audit_path(entry)
    if not report_path.exists():
        _audit(job, entry)
    keys = set(options.get("keys") or [])
    severity = options.get("severity") or "all"
    kinds = set(options.get("kinds") or [])
    report = library.audit_report(entry.id) or {}
    findings = report.get("findings") or []
    selected = []
    for finding in findings:
        if finding.get("kind") == "структура":
            continue
        if finding.get("severity") != "error" and severity == "error":
            continue
        if kinds and finding.get("kind") not in kinds:
            continue
        if keys and f"{finding.get('chapter')}:{finding.get('block')}" not in keys:
            continue
        selected.append(finding)
    if not selected:
        raise ValueError("Нет замечаний для исправления")
    blocks = {(finding.get("chapter"), finding.get("block")) for finding in selected}
    before = {
        "errors": int(report.get("errors") or 0),
        "warnings": int(report.get("warnings") or 0),
    }
    job.emit(f"К исправлению: {len(blocks)} блоков ({len(selected)} замечаний)")
    STUDIO_DIR.mkdir(parents=True, exist_ok=True)
    selected_path = STUDIO_DIR / f"{Path(entry.path).stem}.selected.json"
    write_json(
        selected_path,
        {
            "source": entry.path,
            "output": entry.output,
            "findings": selected,
            "errors": sum(1 for f in selected if f.get("severity") == "error"),
            "warnings": sum(1 for f in selected if f.get("severity") == "warning"),
        },
    )

    cfg = load_config()
    model = (options.get("model") or (entry.run or {}).get("model") or cfg.model).strip()
    think = options.get("think")
    args = [
        "fix",
        entry.path,
        "--output",
        entry.output,
        "--report",
        str(selected_path),
        "--model",
        model,
        "--severity",
        "all",
        "--max-examples",
        "20",
    ]
    if think is True:
        args.append("--think")
    elif think is False:
        args.append("--no-think")
    if options.get("dry_run"):
        args.append("--dry-run")
    if options.get("force"):
        args.append("--force")

    job.emit(f"Точечная правка моделью {model}")
    _run_cli(job, args)
    if job.cancel.is_set():
        job.result = {"cancelled": True}
        return
    if options.get("dry_run"):
        job.result = {"dry_run": True}
        return
    job.emit("Проверяю результат после правки")
    try:
        result = _audit(job, entry)
        after = result.get("summary") or {}
        record = _last_jsonl(fixes_log_path(entry.path))
        last_fix = {
            "time": now_iso(),
            "keys": sorted(keys)
            or sorted(
                f"{finding.get('chapter')}:{finding.get('block')}" for finding in selected
            ),
            "findings": len(selected),
            "blocks": len(blocks),
            "translated": record.get("translated"),
            "changed": record.get("changed"),
            "unchanged_blocks": record.get("unchanged_blocks") or [],
            "before": before,
            "after": {
                "errors": int(after.get("errors") or 0),
                "warnings": int(after.get("warnings") or 0),
            },
        }
        write_json(STUDIO_DIR / f"{Path(entry.path).stem}.last-fix.json", last_fix)
        job.result = {"audit": after, "last_fix": last_fix}
    except Exception as exc:  # noqa: BLE001
        job.emit(f"Внимание: повторный аудит не выполнен: {exc}")
        job.result = {"audit": None}


def build_memory(job: Job, entry: BookEntry, options: dict[str, Any]) -> None:
    cfg = load_config()
    model = (options.get("model") or cfg.glossary_model or cfg.model).strip()
    args = ["glossary", entry.path, "--model", model]
    if options.get("fresh"):
        args.append("--fresh")
    if options.get("think"):
        args.append("--think")
    job.emit(f"Построение памяти книги моделью {model}")
    job.emit("Это долгий этап: индексатор + батчи по 40 кандидатов")
    _run_cli(job, args)
    if job.cancel.is_set():
        job.result = {"cancelled": True}
        return
    summary = library.memory_summary(entry.id)
    job.result = {"memory": summary}
    if summary:
        job.emit(
            f"Память готова: персонажей {summary['characters']}, "
            f"терминов {summary['terms']}"
        )
