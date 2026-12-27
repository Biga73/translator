"""Background jobs for the Studio.

Only one heavy job runs at a time: a single RTX 3090 is shared by the
translation and the glossary model, so a second LLM run would only thrash
VRAM. Everything else waits in a queue — that is what makes an overnight run
of several books possible: the books go to the queue, the worker takes them
one by one in the order the user chose.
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
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from ..config import (
    Config,
    PROJECT_ROOT,
    load_config,
    model_profile,
    note_adoption,
    resolve_path,
    server_spec,
    serving_record,
)
from ..cli import run_fix
from ..documents.loader import load_document, output_suffix
from ..glossary.loader import default_glossary_path, load_glossary, load_pair_glossary
from ..llm.client import LlamaClient, connect
from ..llm.server import LlamaError, ServerManager, get_manager
from ..llm.prompts import ensure_lang
from ..memory.analyzer import load_book_memory, memory_file
from ..memory.book import load_memory
from ..pipeline.runner import translate_chapters
from ..quality.audit import audit_books
from ..quality.runlog import (
    IssueLog,
    artifact_key,
    audit_report_path,
    file_sha256,
    issues_log_path,
    load_json,
    log_file,
    now_iso,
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
    meta: dict[str, Any] = field(default_factory=dict)
    cancel: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def emit(self, text: str = "") -> None:
        # `emit` подставляют вместо `print` в `progress`/`error`, а пайплайн печатает
        # пустую строку вызовом без аргументов: на этом автоправка студии спотыкалась
        # о TypeError и молча возвращала «не выполнено».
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

    def snapshot(self, after: int = 0, *, log: bool = True) -> dict[str, Any]:
        """Снимок задачи; `log=False` — без строк журнала.

        Список задач опрашивается каждые несколько секунд, и тянуть за ним до
        5000 строк живого журнала — семь миллионов строк в час: строки отдаёт
        только курсорный `/api/jobs/{id}` и баг-репорт.
        """
        with self.lock:
            lines = [line for line in self.lines if line["i"] > after] if log else []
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
                "meta": dict(self.meta),
                "lines": lines,
                "next": self.seq,
            }


@dataclass
class _Pending:
    job: Job
    entry: BookEntry
    options: dict[str, Any]
    runner: Callable[[Job, BookEntry, dict[str, Any]], None]


class JobManager:
    def __init__(self) -> None:
        self._jobs: "OrderedDict[str, Job]" = OrderedDict()
        self._active: Job | None = None
        self._waiting: list[_Pending] = []
        self._worker: threading.Thread | None = None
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
        while len(self._jobs) > 60:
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

    def queue(self) -> list[Job]:
        """Ждущие задачи в том порядке, в котором они будут запущены."""
        with self._lock:
            return [item.job for item in self._waiting]

    def busy_books(self) -> set[str]:
        """Книги, которые уже заняты: переводятся или ждут своей очереди."""
        with self._lock:
            ids = {item.job.book_id for item in self._waiting}
            if self._active and self._active.status in ("queued", "running", "stopping"):
                ids.add(self._active.book_id)
            return ids

    def start(
        self,
        kind: str,
        entry: BookEntry,
        options: dict[str, Any],
        runner: Callable[[Job, BookEntry, dict[str, Any]], None],
        *,
        enqueue: bool = False,
        meta: dict[str, Any] | None = None,
    ) -> Job:
        """Запускает задачу сразу или ставит в очередь.

        Модель одна и VRAM одна, поэтому одновременно работает только одна
        задача; `enqueue` говорит, что ждать незачем — книга постоит в очереди.
        """
        with self._lock:
            # Занят не только тот, кто уже в _active: заявка, которую worker
            # ещё не забрал, живёт в _waiting — без неё два мгновенных start
            # подряд проходили бы оба, и второй вставал в очередь молча.
            busy = bool(self._waiting) or bool(
                self._active and self._active.status in ("queued", "running", "stopping")
            )
            if busy and not enqueue:
                raise Busy(
                    "Модель уже занята другой книгой — поставьте эту в очередь."
                )
            job = self._create(kind, entry)
            job.meta = dict(meta or {})
            self._waiting.append(_Pending(job, entry, options, runner))
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(target=self._work, daemon=True)
                self._worker.start()
        return job

    def _work(self) -> None:
        while True:
            with self._lock:
                if not self._waiting:
                    self._active = None
                    self._worker = None
                    return
                item = self._waiting.pop(0)
                item.job.status = "running"
                self._active = item.job
            self._execute(item)

    def _finish(self, job: Job, status: str) -> None:
        """Терминальный статус: пишется под замком и поверх terminal не пишется.

        Стоп мог прочитать «running» и в этот момент задача успела завершиться —
        запись «stopping» поверх «done» оставляла задачу навсегда останавливающейся.
        """
        with self._lock:
            if job.status in ("done", "error", "cancelled"):
                return
            job.status = status

    def _execute(self, item: _Pending) -> None:
        job = item.job
        if job.cancel.is_set():
            self._finish(job, "cancelled")
            job.finished = time.time()
            job.emit("Задача снята из очереди до запуска")
            return
        job.started = time.time()
        try:
            item.runner(job, item.entry, item.options)
            self._finish(job, "cancelled" if job.cancel.is_set() else "done")
        except Exception as exc:  # noqa: BLE001 - surfaced in the UI log
            self._finish(job, "error")
            job.error = f"{type(exc).__name__}: {exc}" if not isinstance(exc, RuntimeError) else str(exc)
            job.emit(f"Ошибка: {exc}")
            if not isinstance(exc, (RuntimeError, ValueError, FileNotFoundError, LlamaError)):
                job.emit(traceback.format_exc())
        finally:
            job.finished = time.time()
            library.invalidate(item.entry.id)
            if job.status == "error":
                self._drop_book(item.job.book_id, f"из-за ошибки: {job.error}")

    def _drop_book(self, book_id: str, reason: str) -> None:
        """Убирает повторные задачи той же книги, если первая упала."""
        with self._lock:
            victims = [item for item in self._waiting if item.job.book_id == book_id]
            self._waiting = [item for item in self._waiting if item.job.book_id != book_id]
            for item in victims:
                item.job.cancel.set()
                item.job.status = "cancelled"
                item.job.finished = time.time()
        for item in victims:
            item.job.emit(f"Снята из очереди: {reason}")

    def _remove_locked(self, job: Job) -> bool:
        # Caller holds self._lock.
        for index, item in enumerate(self._waiting):
            if item.job is job:
                del self._waiting[index]
                job.cancel.set()
                job.status = "cancelled"
                job.finished = time.time()
                job.emit("Снята из очереди")
                return True
        return False

    def stop(self, job_id: str) -> bool:
        """Активную задачу останавливает мягко, ждущую — снимает из очереди."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return False
            if job.status == "queued":
                # Чтение статуса и снятие — под одним замком: между ними worker
                # успевал забрать задачу из очереди, и Стоп возвращал «нет»,
                # не поставив флаг отмены работающей задаче.
                return self._remove_locked(job)
            if job.status != "running":
                return False
            job.cancel.set()
            job.status = "stopping"
        job.emit("Останавливаю: текущий чанк будет дописан, прогресс сохранится в TM")
        return True

    def remove(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status != "queued":
                return False
            return self._remove_locked(job)

    def move(self, job_id: str, delta: int) -> bool:
        with self._lock:
            for index, item in enumerate(self._waiting):
                if item.job.id == job_id:
                    target = min(max(index + int(delta), 0), len(self._waiting) - 1)
                    if target == index:
                        return False
                    self._waiting.insert(target, self._waiting.pop(index))
                    return True
        return False

    def clear(self) -> int:
        """Снимает всё, что ещё не началось. Текущий перевод не трогает."""
        with self._lock:
            items, self._waiting = self._waiting, []
            for item in items:
                item.job.cancel.set()
                item.job.status = "cancelled"
                item.job.finished = time.time()
        for item in items:
            item.job.emit("Снята из очереди")
        return len(items)


MANAGER = JobManager()


# ------------------------------------------------------------------ helpers
def _output_path(entry: BookEntry, lang: str) -> Path:
    return (
        DATA / "output"
        / f"{Path(entry.path).stem}.{lang}{output_suffix(entry.path)}"
    )


def _audit_path(entry: BookEntry) -> Path:
    return audit_report_path(entry.path, entry.target_lang, DATA / "audit", suffix=".json")


def planned_seconds(entry: BookEntry) -> int | None:
    """Сколько займёт перевод книги — по прошлому прогону той же книги.

    Нужно, чтобы вечером понять, влезут ли 4–5 книг до утра. Если книга
    переводилась частично, время масштабируется по числу блоков.
    """
    stats = (entry.run or {}).get("stats") or {}
    seconds = float(stats.get("seconds") or 0)
    if seconds <= 0:
        return None
    segments = int(stats.get("segments") or 0)
    blocks = int(entry.blocks or 0)
    if segments and blocks and segments != blocks:
        seconds = seconds * blocks / segments
    return round(seconds)


def llama_log_path() -> str:
    """Журнал процесса llama-server — рядом с прочими логами прогона."""
    return str(resolve_path("data/reports/llama-server.log"))


def llama_manager() -> ServerManager:
    """Менеджер сервера: один процесс и один порт на всю студию.

    `get_manager` — синглтон на процесс, поэтому переключение моделей
    последовательное: под другой профиль сервер перезапускается, а не встает
    рядом, — две 24-гигабайтные модели в VRAM не помещаются.
    """
    return get_manager(log_path=llama_log_path())


def server_status() -> dict[str, Any]:
    """Что студия знает о своём сервере. Ничего не запускает и никуда не пишет."""
    return llama_manager().status()


def check_model_profile(cfg: Config, model: str) -> Path:
    """Есть ли профиль и GGUF на диске — проверка файловой системы, без HTTP.

    Список моделей теперь живёт в конфиге, а не в реестре загрузок, поэтому
    «модель доступна» означает «профиль перечислен, файл найден». Сам сервер для
    этого не нужен: его поднимет задача.
    """
    profile = model_profile(cfg, model)
    file_value = str(profile.get("file") or "")
    if not file_value:
        raise ValueError(
            f"В профиле «{model}» не указан GGUF: добавьте models.{model}.file в configs/default.yaml"
        )
    path = resolve_path(file_value)
    if not path.is_file():
        raise FileNotFoundError(
            f"Не найден файл модели: {path}. Скачайте GGUF и проверьте профиль models.{model}."
        )
    return path


def start_client(job: Job, cfg: Config, model: str, *, think: bool | None) -> LlamaClient:
    """Поднять llama-server под профиль и вернуть клиента.

    Живой сервер с тем же профилем переиспользуется; под другую модель процесс
    перезапускается — две такие модели в VRAM не помещаются. На холодный старт
    менеджер ждёт до 10 минут, поэтому в журнал пишем отдельную строку заранее:
    иначе кажется, что задача зависла.
    """
    if think is None:
        # Как в CLI (_llm_client): явный флаг важнее профиля, профиль важнее
        # дефолта. Прямой вызов API с think=None не должен включать рассуждения
        # у модели, чей профиль их выключил (инвариант 9: gemma4-31b дороже впятеро).
        think = model_profile(cfg, model).get("think")
    # Разрешённый think — в meta: баг-репорт собирает команду только из meta.
    job.meta["think"] = think
    spec = server_spec(cfg, model)
    # Записываем именно тот режим, под который сервер поднят, а не пересчитываем
    # потом: иначе журнал правки и прогона расходятся при любой оверрайд-ветке.
    # Сервер может и не подняться — журнал правки обязан остаться сравнимым,
    # поэтому запись до connect, а пометка о подхвате добавляется после.
    job.meta["serving"] = serving_record(spec)
    # Свой процесс студия видит через менеджер, а сервер, оставшийся от прежнего
    # запуска или поднятый вручную, — нет: сначала честный вопрос к порту.
    if LlamaClient(base_url=spec.url).health() == "down":
        job.emit(f"Запускаю llama-server под модель «{model}»: GGUF грузится с диска")
    else:
        job.emit(
            f"На порту {spec.port} уже отвечает llama-server: подхвачу его, если совпадут"
            " веса, chat-шаблон и ёмкость"
        )
    client = connect(
        spec,
        llama_manager(),
        temperature=cfg.temperature,
        timeout=cfg.timeout,
        think=think,
    )
    state = server_status()
    # Чанков в полёте — ровно столько, сколько слотов у сервера (инвариант 16):
    # лишние клиенты просто ждали бы освобождения слота, а меньше слотов, чем нитей,
    # быть не может вовсе. Значение берёт профиль модели, как и в CLI.
    cfg.parallel = max(1, int(spec.parallel or 1))
    job.meta["serving"] = note_adoption(job.meta["serving"], state)
    if state.get("adopted"):
        job.emit(
            f"Подхвачен сервер «{state.get('alias')}», стоявший на порту "
            f"({state.get('build') or 'сборка неизвестна'}): слотов "
            f"{state.get('parallel')}, ctx на слот {state.get('ctx')}. Тюнинг профиля"
            " (KV-кэш, flash-attn, черновик) у чужого процесса не проверяется"
        )
    return client


def release_server(job: Job, cfg: Config, for_model: str | None = None) -> None:
    """Освободить порт перед дочерним процессом `translator`.

    Правка и глоссарий идут отдельным процессом, и он поднимает СВОЙ llama-server:
    два процесса на одном порту — это ошибка, а не второй слот. Подхваченный сервер
    (его подняла не эта студия) остаётся на порту, если дочерней задаче годится
    именно он; под другую модель порт освобождается — иначе вахта от прежнего
    запуска висела бы до ручного `scripts\\llama-stop.cmd`, а дочерняя задача
    отказывалась стартовать.
    """
    manager = llama_manager()
    status = manager.status()
    if not status.get("running"):
        return
    alias = str(status.get("alias") or "")
    spec = None
    if for_model:
        try:
            spec = server_spec(cfg, for_model)
        except ValueError:
            spec = None
    if spec is None:
        manager.stop()
        job.emit(
            f"Сервер остановлен: освобождаю порт {cfg.llama_port} — его поднимет дочерняя задача"
        )
        return
    outcome = manager.release_for(spec)
    if outcome == "reusable":
        job.emit(
            f"Порт {cfg.llama_port} остаётся за сервером «{alias}»: дочерняя задача под "
            f"модель «{for_model}» будет работать с ним"
        )
    elif outcome == "released":
        job.emit(
            f"Останавливаю сервер «{alias}», поднятый не этой студией: порт нужен модели "
            f"«{for_model}»"
        )
    else:
        job.emit(
            f"Сервер остановлен: освобождаю порт {cfg.llama_port} — его поднимет дочерняя задача"
        )


def _last_jsonl(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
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


def _write_last_fix(
    entry: BookEntry,
    keys: list[str],
    before: dict[str, int],
    after: dict[str, int],
    findings: int | None = None,
    blocks: int | None = None,
) -> dict[str, Any]:
    record = _last_jsonl(log_file(entry.path, entry.target_lang, "fixes"))
    last_fix = {
        "time": now_iso(),
        "keys": keys,
        "findings": record.get("findings", findings),
        "blocks": record.get("blocks", blocks),
        "translated": record.get("translated"),
        "changed": record.get("changed"),
        "unchanged_blocks": record.get("unchanged_blocks") or [],
        "before": before,
        "after": after,
    }
    write_json(library.last_fix_path(entry, STUDIO_DIR), last_fix)
    return last_fix


def _auto_fix_after_translate(
    job: Job,
    entry: BookEntry,
    output: Path,
    audit: dict[str, Any],
    cfg: Config,
    client,
    model: str,
    think: bool | None,
    chapters: int | None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Одна точечная правка ошибок свежего перевода.

    Предупреждения не трогаем: половина из них — легитимный текст. Ошибки
    чинятся по отчёту аудита, поэтому остальные блоки и ручные правки не
    перезаписываются. Правка идёт в этом же процессе с клиентом перевода:
    сервер под той же моделью уже тёплый, и остановка ради дочернего CLI
    стоила бы холодного старта на каждую книгу с ошибками.
    """
    summary = audit.get("summary") or {}
    errors = int(summary.get("errors") or 0)
    if not errors:
        return audit, None
    report = load_json(Path(audit["path"])) or {}
    keys = sorted(
        {
            f"{finding.get('chapter')}:{finding.get('block')}"
            for finding in report.get("findings") or []
            if finding.get("severity") == "error"
            and finding.get("kind") != "структура"
            and int(finding.get("chapter", -1)) >= 0
            and int(finding.get("block", -1)) >= 0
        }
    )
    if not keys:
        job.emit("Автоисправление: структурные ошибки переводом не чинятся")
        return audit, None

    before = {"errors": errors, "warnings": int(summary.get("warnings") or 0)}
    job.emit(f"Автоисправление: ошибок {errors} в {len(keys)} блоках")
    try:
        code = run_fix(
            entry.path,
            output,
            Path(audit["path"]),
            cfg,
            model=model,
            think=think,
            severity="error",
            chapters=chapters,
            max_examples=20,
            client=client,
            should_stop=job.cancel.is_set,
            progress=job.emit,
            error=job.emit,
        )
    except Exception as exc:  # noqa: BLE001 - перевод уже сохранён
        job.emit(f"Внимание: автоисправление не выполнено: {exc}")
        return audit, None
    if code != 0:
        job.emit(f"Внимание: автоисправление не выполнено: правка вернула код {code}")
        return audit, None
    if job.cancel.is_set():
        job.emit("Автоисправление остановлено")
        return audit, None

    job.emit("Проверяю результат после автоисправления")
    result = _audit(job, entry, chapters)
    after_summary = result.get("summary") or {}
    after = {
        "errors": int(after_summary.get("errors") or 0),
        "warnings": int(after_summary.get("warnings") or 0),
    }
    last_fix = _write_last_fix(entry, keys, before, after)
    job.emit(f"Автоисправление: ошибок {before['errors']} → {after['errors']}")
    if after["errors"]:
        job.emit(f"Осталось ошибок: {after['errors']} — проверьте вкладку «Качество»")
    return result, {
        "before": before,
        "after": after,
        "changed": last_fix.get("changed"),
        "blocks": last_fix.get("blocks"),
    }


def _audit(
    job: Job,
    entry: BookEntry,
    chapters: int | None = None,
    keep: tuple[str, ...] | None = None,
    terms: dict[str, str] | None = None,
) -> dict[str, Any]:
    output_path = Path(entry.output) if entry.output else _output_path(entry, entry.target_lang)
    if not output_path.exists():
        raise ValueError(f"Нет переведённого файла: {output_path}")
    terms = None
    if keep is None:
        # Имена и термины берутся из журнала прогона: без них аудит зовёт
        # непереведённым то, что перевод оставил дословно по глоссарию, и правка
        # гоняет блок к модели повторно, а термин без перевода проходит молча.
        journal = load_json(run_log_path(entry.path, entry.target_lang))
        glossary = load_pair_glossary(
            entry.source_lang, entry.target_lang, journal.get("glossary")
        )
        keep = tuple(glossary.keep) if glossary else ()
        terms = glossary.terms if glossary else None
    memory_path = memory_file(entry.path, entry.target_lang)
    memory = (
        load_book_memory(
            memory_path,
            entry.path,
            progress=job.emit,
            source_lang=entry.source_lang,
            target_lang=entry.target_lang,
        )
        if memory_path.exists()
        else None
    )
    job.emit("Проверяю блоки, числа и inline-разметку…")
    report = audit_books(
        entry.path,
        output_path,
        memory=memory,
        chapter_limit=chapters,
        keep=keep,
        terms=terms,
    )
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


def _save_atomic(document, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.stem}.tmp{output.suffix}")
    try:
        document.save(temporary)
        os.replace(temporary, output)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _kill_tree(process: subprocess.Popen) -> None:
    """Убить процесс вместе с потомками.

    У дочернего `translator` свой llama-server: TerminateProcess берёт только
    самого ребёнка, его atexit не выполняется, и сервер остался бы держать
    VRAM и порт — следующая книга не поднялась бы. taskkill идёт по дереву
    процессов от PID, поэтому чужой llama-server с тем же именем не трогает.
    """
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(process.pid)],
            capture_output=True,
            check=False,
        )
        return
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()


def _cli_model(args: list[str]) -> str | None:
    """Модель из аргументов дочерней команды: тот же профиль увидит `translator`.

    Порт освобождается под неё, а не под то, на чём сидит студия, — иначе этап
    памяти с gemma4-31b встал бы из-за оставленного translategemma-27b.
    """
    if "--model" not in args:
        return None
    index = args.index("--model") + 1
    return args[index] if index < len(args) else None


def _run_cli(job: Job, args: list[str]) -> int:
    command = [sys.executable, "-m", "translator", *args]
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    # Дочерний `translator` сам поднимает llama-server, и порт у него один.
    release_server(job, load_config(), _cli_model(args))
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

    def pump() -> None:
        # Вывод в журнале — отдельно от отмены: ребёнок может молчать минутами
        # (прогрев модели, долгий запрос), и Стоп не обязан ждать его строку.
        with process.stdout:
            for line in process.stdout:
                job.emit(line.rstrip())

    reader = threading.Thread(target=pump, daemon=True)
    reader.start()
    while process.poll() is None:
        if job.cancel.is_set():
            _kill_tree(process)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
            job.emit("Процесс остановлен, контрольная точка сохранена")
            break
        time.sleep(0.3)
    reader.join(timeout=2)
    code = process.wait()
    if code != 0 and not job.cancel.is_set():
        raise RuntimeError(f"Команда translator завершилась с кодом {code}")
    return code


# ------------------------------------------------------------------ runners
def translate(job: Job, entry: BookEntry, options: dict[str, Any]) -> None:
    cfg = load_config()
    model = (options.get("model") or cfg.model).strip()
    cfg.model = model
    cfg.source_lang = ensure_lang(
        str(options.get("source_lang") or entry.source_lang or cfg.source_lang),
        "язык источника",
    )
    cfg.target_lang = ensure_lang(
        str(options.get("target_lang") or entry.target_lang or cfg.target_lang),
        "язык перевода",
    )
    if cfg.source_lang == cfg.target_lang:
        raise ValueError("Язык источника и перевода совпадают")
    think = options.get("think")
    think = None if think is None else bool(think)
    chapters = options.get("chapters") or None
    chapters = int(chapters) if chapters else None
    auto_audit = bool(options.get("auto_audit", True))
    auto_fix = bool(options.get("auto_fix", True))
    want_memory = bool(options.get("build_memory", True))

    document = load_document(entry.path)
    if not document.chapters:
        raise ValueError("В книге не найдено текстовых глав")
    job.emit(f"Книга: {Path(entry.path).name} — глав с текстом: {len(document.chapters)}")
    if chapters:
        job.emit(f"Ограничение: первые {chapters} глав")

    tm_path = resolve_path(cfg.tm_path)
    from ..tm.store import TranslationMemory

    tm = TranslationMemory(tm_path, model=cfg.model)
    job.emit(f"Память переводов: {tm_path} (записей: {tm.count()})")

    glossary_path = default_glossary_path(cfg.source_lang, cfg.target_lang)
    glossary = load_glossary(glossary_path) if glossary_path else None
    if glossary:
        job.emit(
            f"Глоссарий {Path(glossary_path).name}: {len(glossary.terms)} терминов, "
            f"{len(glossary.keep)} имён"
        )

    # Модель проверяем по реестру конфига и по диску: сервер для этого не нужен,
    # а ночной прогон не должен спотыкаться через полчаса о недочитанный GGUF.
    gguf = check_model_profile(cfg, model)
    job.emit(f"Модель: {model} — GGUF {gguf.name}")

    # Память строится до перевода: иначе первые главы идут без единых имён,
    # и их потом приходится переводить заново. Сбой этапа не останавливает
    # перевод — книга выйдет без памяти, но выйдет.
    memory_path = memory_file(entry.path, cfg.target_lang)
    memory = None
    if want_memory and not _memory_stage(job, entry, cfg, options, memory_path):
        tm.close()
        job.result = {"cancelled": True, "stage": "memory"}
        return
    job.update(stage="translate")
    # Этап памяти пишет под новый ключ — читаем то, что получилось, а не старое имя.
    memory_path = memory_file(entry.path, cfg.target_lang)

    if memory_path.exists():
        try:
            memory = load_book_memory(
                memory_path,
                entry.path,
                progress=job.emit,
                source_lang=cfg.source_lang,
                target_lang=cfg.target_lang,
            )
        except ValueError as exc:
            job.emit(f"Внимание: память книги не прочитана: {exc}")
        if memory:
            job.emit(
                f"Память книги: персонажей {len(memory.characters)}, "
                f"терминов {len(memory.terms)}"
            )
            if memory.sha256 and memory.sha256 != file_sha256(entry.path):
                job.emit(
                    "  Внимание: память построена для другой версии файла, "
                    "проверьте имена и термины"
                )

    try:
        client = start_client(job, cfg, model, think=think)
    except LlamaError:
        # Сообщение уже по-русски и без стектрейса: пусть уходит в журнал задачи.
        tm.close()
        raise
    if job.cancel.is_set():
        tm.close()
        job.result = {"cancelled": True, "stage": "translate"}
        job.emit("Остановлено до обращения к модели")
        return

    issue_log = IssueLog(
        issues_log_path(entry.path, cfg.target_lang), document.chapters, progress=job.emit
    )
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
        "serving": job.meta.get("serving") or {},
        "stats": stats.as_dict(),
        "issues_file": str(issue_log.path),
        "cancelled": stats.cancelled,
    }

    # Стоп мог прийти после выхода пайплайна, но до публикации: пайплайн видит
    # флаг только на своих границах, публикация проверяет его сама.
    if stats.cancelled or job.cancel.is_set():
        write_json(
            run_log_path(entry.path, cfg.target_lang),
            {**run_record, "cancelled": True, "finished": now_iso()},
        )
        job.result = {
            "cancelled": True,
            "stats": stats.as_dict(),
            "note": "Перевод остановлен, готовые блоки сохранены в памяти переводов",
        }
        job.emit(
            f"Остановлено: готово {stats.cached + stats.translated + stats.verbatim} "
            f"из {stats.segments}, "
            "повторный запуск продолжит с этого места"
        )
        return

    for chapter, translations in zip(selected, chapter_targets):
        chapter.apply(translations)
    output = _output_path(entry, cfg.target_lang)
    _save_atomic(document, output)
    run_record["finished"] = now_iso()
    write_json(run_log_path(entry.path, cfg.target_lang), run_record)
    job.emit(f"Файл: {output}")
    if stats.inline_restored or stats.tm_degraded:
        job.emit(
            f"Маркеры inline: по шаблону возвращены на {stats.inline_restored} блоках, "
            f"без них приняты из памяти {stats.tm_degraded}"
        )
    if stats.inline_retried:
        job.emit(
            f"Маркеры inline: модель потеряла их на {stats.inline_retried} блоках, "
            f"с повтора вернулась на {stats.inline_kept}"
        )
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
    auto_fix_result = None
    if auto_audit:
        fresh = replace(
            entry,
            source_lang=cfg.source_lang,
            target_lang=cfg.target_lang,
            output=str(output),
        )
        try:
            audit = _audit(
                job,
                fresh,
                chapters,
                keep=tuple(glossary.keep) if glossary else (),
                terms=glossary.terms if glossary else None,
            )
        except Exception as exc:  # noqa: BLE001 - audit must not fail the translation
            job.emit(f"Внимание: аудит не выполнен: {exc}")
        else:
            if auto_fix:
                try:
                    audit, auto_fix_result = _auto_fix_after_translate(
                        job, fresh, output, audit, cfg, client, model, think, chapters
                    )
                except Exception as exc:  # noqa: BLE001 - перевод уже сохранён
                    job.emit(f"Внимание: автоисправление не выполнено: {exc}")

    job.result = {
        "output": str(output),
        "stats": stats.as_dict(),
        "failed": stats.failed,
        "warning": (
            f"{stats.failed} блоков не переведены — в книге остался исходный текст"
            if stats.failed
            else None
        ),
        "audit": (audit or {}).get("summary"),
        "auto_fix": auto_fix_result,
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
    selected_path = STUDIO_DIR / f"{artifact_key(entry.path, entry.target_lang)}.selected.json"
    write_json(
        selected_path,
        {
            "source": entry.path,
            "output": entry.output,
            # Следы книг из отчёта: `fix` по этому JSON сверяет редакции, а не верит
            # номерам главы и абзаца на слово.
            "source_sha256": report.get("source_sha256") or "",
            "output_sha256": report.get("output_sha256") or "",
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

    # Разрешённые факты — в meta: баг-репорт собирает команду только из meta,
    # и она обязана совпасть с той, что реально пойдёт в дочерний CLI.
    job.meta.update(
        model=model,
        think=think,
        dry_run=bool(options.get("dry_run")),
        report=selected_path.relative_to(PROJECT_ROOT).as_posix(),
    )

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
        last_fix = _write_last_fix(
            entry,
            sorted(keys)
            or sorted(
                f"{finding.get('chapter')}:{finding.get('block')}" for finding in selected
            ),
            before,
            {
                "errors": int(after.get("errors") or 0),
                "warnings": int(after.get("warnings") or 0),
            },
            findings=len(selected),
            blocks=len(blocks),
        )
        job.result = {"audit": after, "last_fix": last_fix}
    except Exception as exc:  # noqa: BLE001
        job.emit(f"Внимание: повторный аудит не выполнен: {exc}")
        job.result = {"audit": None}


def _build_book_memory(
    job: Job,
    entry: BookEntry,
    options: dict[str, Any],
    source_lang: str | None = None,
    target_lang: str | None = None,
) -> dict | None:
    """Тот же путь, что и `translator glossary`: кандидаты + батчи классификации."""
    cfg = load_config()
    model = (options.get("model") or cfg.glossary_model or cfg.model).strip()
    # Память строится под ту пару, под которую пойдёт перевод: языки этапа — один
    # фактический контекст. Иначе EN→UK из карточки с RU-языками писал RU-файл,
    # а перевод шёл без памяти.
    source = str(source_lang or entry.source_lang or cfg.source_lang)
    target = str(target_lang or entry.target_lang or cfg.target_lang)
    args = [
        "glossary",
        entry.path,
        "--model",
        model,
        "--from",
        source,
        "--to",
        target,
    ]
    if options.get("fresh"):
        args.append("--fresh")
    if options.get("think"):
        args.append("--think")
    if job.kind == "memory":
        # Память строит дочерний `translator glossary`: разрешённые факты — в meta,
        # баг-репорт собирает команду только из meta. На этапе памяти перевода meta
        # не трогаем — там уже лежат факты самого перевода, а не вспомогательной модели.
        job.meta.update(
            model=model,
            source_lang=source,
            target_lang=target,
            fresh=bool(options.get("fresh")),
            think=bool(options.get("think")),
        )
    job.emit(f"Построение памяти книги моделью {model}")
    job.emit("Это долгий этап: индексатор + батчи по 40 кандидатов")
    _run_cli(job, args)
    if job.cancel.is_set():
        return None
    summary = library.memory_summary(entry.id, target_lang=target)
    if summary:
        job.emit(
            f"Память готова: персонажей {summary['characters']}, "
            f"терминов {summary['terms']}"
        )
    return summary


def build_memory(job: Job, entry: BookEntry, options: dict[str, Any]) -> None:
    summary = _build_book_memory(job, entry, options)
    if job.cancel.is_set():
        job.result = {"cancelled": True}
        return
    job.result = {"memory": summary}


def memory_reason(
    entry: BookEntry,
    *,
    exists: bool,
    options: dict[str, Any],
    source_changed: bool = False,
) -> str | None:
    """Зачем строить память книги перед переводом (None — строить не нужно)."""
    if options.get("memory_fresh"):
        return "пересборка по запросу"
    if not exists:
        return "памяти ещё нет"
    # SHA сверяется с самой памятью, а не с флагом открытой карточки: заменённый
    # файл по тому же пути обязан пересобрать память и без UI.
    if source_changed or (entry.memory or {}).get("source_changed"):
        return "исходник книги изменился"
    return None


def _memory_source_changed(memory_path: Path, document_path: str | Path) -> bool:
    """Память собрана по другой версии книги — видно без открытой карточки."""
    if not memory_path.exists():
        return False
    try:
        memory = load_memory(memory_path)
    except (OSError, ValueError):
        return False
    if not memory or not memory.sha256:
        return False
    return memory.sha256 != file_sha256(document_path)


def _memory_stage(
    job: Job,
    entry: BookEntry,
    cfg: Config,
    options: dict[str, Any],
    memory_path: Path,
) -> bool:
    """Этап памяти внутри перевода. False — задача отменена, перевод не начинается."""
    reason = memory_reason(
        entry,
        exists=memory_path.exists(),
        options=options,
        source_changed=_memory_source_changed(memory_path, entry.path),
    )
    if not reason:
        job.emit("Память книги уже собрана — этап памяти пропущен")
        return True
    job.emit(f"Этап 1 из 2: память книги ({reason})")
    analyst = str(options.get("memory_model") or cfg.glossary_model or cfg.model)
    problem: str | None = None
    try:
        check_model_profile(cfg, analyst)
    except (ValueError, FileNotFoundError) as exc:
        # Память — этап вспомогательный: запускать ради неё дочерний процесс,
        # который обязан упасть, незачем. Перевод выйдет без памяти.
        problem = str(exc)
    if problem is None:
        job.update(stage="memory", done=0, total=0, eta=None)
        try:
            _build_book_memory(
                job,
                entry,
                {
                    "model": analyst,
                    "fresh": bool(options.get("memory_fresh")),
                },
                source_lang=cfg.source_lang,
                target_lang=cfg.target_lang,
            )
        except Exception as exc:  # noqa: BLE001 - перевод важнее памяти
            problem = str(exc)
    if problem:
        job.emit(f"Внимание: память не собрана: {problem}")
        job.emit("Продолжаю перевод без неё — имена могут расходиться между главами")
    if job.cancel.is_set():
        job.emit("Остановлено на этапе памяти: перевод не начинался")
        return False
    job.emit("Этап 2 из 2: перевод")
    return True
