from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time

import pytest

from translator.config import Config
from translator.studio import jobs
from translator.studio.jobs import Busy, JobManager
from translator.studio.library import BookEntry


@pytest.fixture(autouse=True)
def _no_library_scan(monkeypatch):
    monkeypatch.setattr(jobs.library, "invalidate", lambda identifier: None)


def _entry(book_id: str, **kwargs) -> BookEntry:
    values: dict = {
        "id": book_id,
        "path": f"D:/input/{book_id}.epub",
        "title": book_id.title(),
        "author": "",
        "size": 1024,
        "target_lang": "ru",
    }
    values.update(kwargs)
    return BookEntry(**values)


def _log(job) -> str:
    lines = [line["t"] for line in job.snapshot(0)["lines"]]
    return " / ".join(lines)


def _wait_until(predicate, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def test_queue_runs_books_one_by_one_in_order():
    manager = JobManager()
    gate = threading.Event()
    order: list[str] = []
    lock = threading.Lock()

    def runner(job, entry, options):
        if entry.id == "first":
            assert gate.wait(5.0), "первая книга не дождалась разблокировки"
        with lock:
            order.append(entry.id)
        job.result = {"ok": True}

    first = manager.start("translate", _entry("first"), {}, runner)
    second = manager.start("translate", _entry("second"), {}, runner, enqueue=True)
    third = manager.start("translate", _entry("third"), {}, runner, enqueue=True)

    assert first.status in ("queued", "running")
    assert _wait_until(lambda: first.status == "running")
    assert [job.book_id for job in manager.queue()] == ["second", "third"]

    gate.set()
    assert _wait_until(lambda: manager.active() is None and manager.queue() == [])

    assert order == ["first", "second", "third"]
    assert [manager.get(job.id).status for job in (first, second, third)] == ["done"] * 3


def test_second_immediate_start_is_busy_before_the_worker_pops():
    """Две мгновенные заявки не проходят обе: busy видит очередь, а не только _active.

    Между start и первым pop worker'а есть окно, когда _active ещё пуст —
    раньше второй start проходил проверку и вставал в очередь молча.
    """
    manager = JobManager()
    gate = threading.Event()

    def runner(job, entry, options):
        gate.wait(5.0)

    manager.start("translate", _entry("first"), {}, runner)
    with pytest.raises(Busy):
        manager.start("translate", _entry("second"), {}, runner)

    gate.set()
    assert _wait_until(lambda: manager.active() is None and manager.queue() == [])


def test_stop_of_finished_job_returns_false_and_keeps_status():
    """Стоп поверх terminal запрещён: завершившаяся задача не становится stopping."""
    manager = JobManager()
    job = manager.start("translate", _entry("book"), {}, lambda j, e, o: None)
    assert _wait_until(lambda: job.status == "done")

    assert manager.stop(job.id) is False
    assert manager.get(job.id).status == "done"
    assert manager.remove(job.id) is False
    assert manager.clear() == 0


def test_stop_racing_completion_never_leaves_a_non_terminal_status():
    """Стоп, пришедший одновременно с завершением, не перезаписывает terminal.

    Раньше стоп читал «running», worker успевал поставить «done», и запись
    «stopping» оставалась навсегда. После опустения менеджера у задач не
    бывает ничего, кроме terminal-статусов.
    """
    for _ in range(40):
        manager = JobManager()
        job = manager.start("translate", _entry("book"), {}, lambda j, e, o: None)
        manager.stop(job.id)
        assert _wait_until(
            lambda: manager._worker is None or not manager._worker.is_alive()
        )
        assert job.status in ("done", "cancelled"), f"незавершённый статус: {job.status}"


def test_busy_model_rejects_immediate_start_but_accepts_queue():
    manager = JobManager()
    gate = threading.Event()

    def runner(job, entry, options):
        gate.wait(5.0)

    first = manager.start("translate", _entry("first"), {}, runner)
    assert _wait_until(lambda: first.status == "running"), "первая книга не начала выполняться"
    with pytest.raises(Busy):
        manager.start("translate", _entry("second"), {}, runner)

    queued = manager.start("translate", _entry("second"), {}, runner, enqueue=True)
    assert queued.status == "queued"
    assert manager.busy_books() == {"first", "second"}

    gate.set()
    assert _wait_until(lambda: manager.active() is None and manager.queue() == [])


def test_remove_from_queue_cancels_only_that_job():
    manager = JobManager()
    gate = threading.Event()
    done: list[str] = []

    def runner(job, entry, options):
        if entry.id == "first":
            assert gate.wait(5.0)
        done.append(entry.id)

    first = manager.start("translate", _entry("first"), {}, runner)
    dropped = manager.start("translate", _entry("second"), {}, runner, enqueue=True)
    keeper = manager.start("translate", _entry("third"), {}, runner, enqueue=True)

    assert _wait_until(lambda: first.status == "running"), "первая книга не начала выполняться"
    assert manager.remove(dropped.id) is True
    assert dropped.status == "cancelled"
    assert [job.book_id for job in manager.queue()] == ["third"]
    assert manager.remove("нет-такой") is False

    gate.set()
    assert _wait_until(lambda: manager.active() is None and manager.queue() == [])
    assert done == ["first", "third"]


def test_move_changes_launch_order():
    manager = JobManager()
    gate = threading.Event()

    def runner(job, entry, options):
        gate.wait(5.0)

    manager.start("translate", _entry("first"), {}, runner)
    second = manager.start("translate", _entry("second"), {}, runner, enqueue=True)
    manager.start("translate", _entry("third"), {}, runner, enqueue=True)
    assert _wait_until(lambda: [job.book_id for job in manager.queue()] == ["second", "third"])

    assert manager.move(second.id, 1) is True
    assert [job.book_id for job in manager.queue()] == ["third", "second"]
    assert manager.move(second.id, -5) is True
    assert [job.book_id for job in manager.queue()] == ["second", "third"]
    assert manager.move(second.id, 0) is False

    gate.set()
    assert _wait_until(lambda: manager.active() is None)


def test_clear_removes_waiting_and_leaves_active_running():
    manager = JobManager()
    gate = threading.Event()
    started: list[str] = []

    def runner(job, entry, options):
        started.append(entry.id)
        if entry.id == "first":
            assert gate.wait(5.0)

    active = manager.start("translate", _entry("first"), {}, runner)
    assert _wait_until(lambda: active.status == "running")
    manager.start("translate", _entry("second"), {}, runner, enqueue=True)
    third = manager.start("translate", _entry("third"), {}, runner, enqueue=True)

    assert manager.clear() == 2
    assert manager.queue() == []
    assert third.status == "cancelled"
    assert active.status == "running"

    gate.set()
    assert _wait_until(lambda: manager.active() is None)
    assert started == ["first"]


def test_stop_queued_job_does_not_touch_the_active_one():
    manager = JobManager()
    gate = threading.Event()

    def runner(job, entry, options):
        gate.wait(5.0)

    active = manager.start("translate", _entry("first"), {}, runner)
    assert _wait_until(lambda: active.status == "running")
    queued = manager.start("translate", _entry("second"), {}, runner, enqueue=True)

    assert manager.stop(queued.id) is True
    assert queued.status == "cancelled"
    assert manager.queue() == []
    assert active.status == "running"

    assert manager.stop(active.id) is True
    assert active.status == "stopping"
    gate.set()
    assert _wait_until(lambda: manager.active() is None)
    assert active.status == "cancelled"


def test_failure_drops_later_jobs_of_the_same_book_only():
    manager = JobManager()
    ran: list[str] = []

    def runner(job, entry, options):
        if entry.id == "broken":
            raise RuntimeError("модель не найдена")
        ran.append(entry.id)

    broken = manager.start("translate", _entry("broken"), {}, runner)
    again = manager.start("translate", _entry("broken"), {}, runner, enqueue=True)
    other = manager.start("translate", _entry("other"), {}, runner, enqueue=True)

    assert _wait_until(lambda: manager.active() is None and manager.queue() == [])
    assert broken.status == "error"
    assert broken.error == "модель не найдена"
    assert again.status == "cancelled"
    assert other.status == "done"
    assert ran == ["other"]


def test_snapshot_carries_meta_for_the_queue_view():
    manager = JobManager()
    gate = threading.Event()

    def runner(job, entry, options):
        gate.wait(5.0)

    job = manager.start(
        "translate", _entry("first"), {}, runner, enqueue=True, meta={"estimate_seconds": 120}
    )
    assert job.snapshot(0)["meta"] == {"estimate_seconds": 120}
    gate.set()
    assert _wait_until(lambda: manager.active() is None)


def test_queue_snapshot_does_not_carry_the_whole_log():
    """Список задач опрашивается каждые пару секунд и не должен тянуть журнал.

    Строки отдаёт курсорный /api/jobs/{id}: до 5000 строк активной задачи каждые
    2.5 с — до семи миллионов строк в час.
    """
    manager = JobManager()
    gate = threading.Event()

    def runner(job, entry, options):
        for index in range(60):
            job.emit(f"строка {index}")
        gate.wait(5.0)

    job = manager.start("translate", _entry("first"), {}, runner, enqueue=True)
    assert _wait_until(lambda: len(job.snapshot(0)["lines"]) == 60)
    compact = job.snapshot(0, log=False)
    assert compact["lines"] == [], "списку задач журнал не нужен"
    assert compact["next"] == 60, "курсор сохраняется — строки достанет /api/jobs/{id}"
    assert len(job.snapshot(0)["lines"]) == 60, "полный снапшот журнал продолжает отдавать"
    gate.set()
    assert _wait_until(lambda: manager.active() is None)


def test_history_keeps_the_latest_jobs():
    manager = JobManager()
    for index in range(70):
        job = manager._create("audit", _entry(f"book{index}"))
        job.status = "done"
    assert len(manager._jobs) == 60


def test_history_never_drops_a_live_job():
    manager = JobManager()
    live = manager._create("translate", _entry("live"))
    live.status = "running"
    for index in range(70):
        job = manager._create("audit", _entry(f"book{index}"))
        job.status = "done"
    assert manager.get(live.id) is live


def test_planned_seconds_prefers_the_last_real_run():
    assert jobs.planned_seconds(_entry("fresh")) is None
    slow = _entry("slow", run={"stats": {"seconds": 600, "segments": 100}}, blocks=100)
    assert jobs.planned_seconds(slow) == 600
    # Прошлый прогон был только по части книги — время масштабируется по блокам.
    part = _entry("part", run={"stats": {"seconds": 100, "segments": 40}}, blocks=200)
    assert jobs.planned_seconds(part) == 500


def test_memory_reason_explains_the_stage():
    entry = _entry("book")
    assert jobs.memory_reason(entry, exists=False, options={}) == "памяти ещё нет"
    assert jobs.memory_reason(entry, exists=True, options={}) is None
    assert jobs.memory_reason(entry, exists=True, options={"memory_fresh": True}) == (
        "пересборка по запросу"
    )
    changed = _entry("book", memory={"source_changed": True})
    assert jobs.memory_reason(changed, exists=True, options={}) == "исходник книги изменился"


def _existing(path: str) -> str:
    """GGUF для проверки профиля: студия сверяет файл, а не качает веса."""
    return path


class _FakeConfig:
    model = "translategemma-27b"
    glossary_model = "gemma4-31b"
    llama_url = "http://127.0.0.1:8081"
    llama_bin = _existing(__file__)
    # check_model_profile сверяет files в models — реальных весов в тесте нет.
    models = {
        "translategemma-27b": {"file": _existing(__file__), "ctx": 4096, "parallel": 3},
        "gemma4-31b": {"file": _existing(__file__), "ctx": 8192, "parallel": 1},
    }
    num_ctx = 8192
    temperature = 0.1
    timeout = 600
    source_lang = "en"
    target_lang = "ru"
    tm_path = "data/tm.sqlite"


def test_memory_stage_failure_does_not_stop_the_translate(tmp_path, monkeypatch):
    calls: list[dict] = []

    def build(job, entry, options, source_lang=None, target_lang=None):
        calls.append(
            {"options": options, "source_lang": source_lang, "target_lang": target_lang}
        )
        raise RuntimeError("Сервер не отвечает")

    monkeypatch.setattr(jobs, "_build_book_memory", build)
    job = jobs.Job(id="j1", kind="translate", book_id="book", book_title="Book")

    assert jobs._memory_stage(job, _entry("book"), _FakeConfig(), {}, tmp_path / "memory.yaml")
    assert calls == [
        {
            "options": {"model": "gemma4-31b", "fresh": False},
            "source_lang": "en",
            "target_lang": "ru",
        }
    ], "этап памяти строит под ту пару, под которую пойдёт перевод"
    text = _log(job)
    assert "память не собрана" in text
    assert "Продолжаю перевод без неё" in text


def test_memory_stage_skipped_when_memory_is_fresh(tmp_path, monkeypatch):
    monkeypatch.setattr(
        jobs,
        "_build_book_memory",
        lambda job, entry, options, **kwargs: pytest.fail("строить не нужно"),
    )
    job = jobs.Job(id="j2", kind="translate", book_id="book", book_title="Book")
    (tmp_path / "memory.yaml").write_text("book: {}\n", encoding="utf-8")

    assert jobs._memory_stage(job, _entry("book"), _FakeConfig(), {}, tmp_path / "memory.yaml")
    assert "этап памяти пропущен" in _log(job)


def test_memory_stage_honours_stop_before_translate(tmp_path, monkeypatch):
    def build(job, entry, options, **kwargs):
        job.cancel.set()

    monkeypatch.setattr(jobs, "_build_book_memory", build)
    job = jobs.Job(id="j3", kind="translate", book_id="book", book_title="Book")

    assert jobs._memory_stage(job, _entry("book"), _FakeConfig(), {}, tmp_path / "memory.yaml") is False
    assert "перевод не начинался" in _log(job)


def test_memory_build_serves_the_same_pair_as_the_translation(monkeypatch):
    """Память строится под пару перевода, а не под языки карточки.

    EN→UK из карточки, у которой в полях остался RU, иначе писал RU-файл:
    этап памяти отрабатывал, а перевод шёл без памяти.
    """
    commands: list[list[str]] = []
    summaries: list[str | None] = []
    monkeypatch.setattr(jobs, "_run_cli", lambda job, args: commands.append(args))
    monkeypatch.setattr(
        jobs.library,
        "memory_summary",
        lambda book_id, target_lang=None: summaries.append(target_lang) or None,
    )
    job = jobs.Job(id="j-memory", kind="memory", book_id="book", book_title="Book")

    jobs._build_book_memory(job, _entry("book"), {}, source_lang="en", target_lang="uk")

    args = commands[0]
    assert args[0] == "glossary"
    assert args[args.index("--from") + 1] == "en"
    assert args[args.index("--to") + 1] == "uk", "память строится под пару перевода"
    assert summaries == ["uk"], "итог сборки читается из файла той же пары"
    cfg = jobs.load_config()
    assert job.meta == {
        "model": (cfg.glossary_model or cfg.model).strip(),
        "source_lang": "en",
        "target_lang": "uk",
        "fresh": False,
        "think": False,
    }, "факты сборки памяти попадают в meta до запуска дочернего CLI"


def test_memory_stage_leaves_the_translate_meta_alone(tmp_path, monkeypatch):
    """Этап памяти перевода не пишет свою модель в meta задачи перевода.

    Память строит вспомогательный глоссарий-аналитик: перезапиши он meta,
    баг-репорт перевода советовал бы `--model gemma4-31b` вместо модели перевода.
    """
    monkeypatch.setattr(jobs, "_run_cli", lambda job, args: 0)
    monkeypatch.setattr(
        jobs.library, "memory_summary", lambda book_id, target_lang=None: None
    )
    job = jobs.Job(id="j-meta", kind="translate", book_id="book", book_title="Book")
    job.meta["model"] = "translategemma-27b"

    assert jobs._memory_stage(job, _entry("book"), _FakeConfig(), {}, tmp_path / "memory.yaml")
    assert job.meta["model"] == "translategemma-27b"
    assert "think" not in job.meta and "fresh" not in job.meta


def test_memory_stage_rebuilds_when_the_source_changed_without_the_card(tmp_path, monkeypatch):
    """Замена файла по тому же пути — повод пересобрать память даже без открытой
    карточки: SHA сверяется с самой памятью, а не с флагом интерфейса.
    """
    book = tmp_path / "book.epub"
    book.write_bytes(b"new version")
    memory_path = tmp_path / "memory.yaml"
    memory_path.write_text(
        "sha256: stale\ncharacters:\n  - name: John\n    translation: Джон\n",
        encoding="utf-8",
    )
    calls: list[dict] = []
    monkeypatch.setattr(jobs, "_build_book_memory", lambda job, entry, options, **kw: calls.append(kw))
    job = jobs.Job(id="j-sha", kind="translate", book_id="book", book_title="Book")
    entry = _entry("book", path=str(book))

    assert jobs._memory_stage(job, entry, _FakeConfig(), {}, memory_path)
    assert "исходник книги изменился" in _log(job)
    assert calls, "изменившийся исходник обязан пересобрать память"


def test_start_client_records_the_serving_mode_it_launched(tmp_path, monkeypatch):
    """Сервинг пишется в мета задачи в момент старта, а не пересчитывается в конце.

    Правка идёт отдельным процессом и позже; если пересчитывать профиль при записи
    журнала, профиль, поправленный между этапами, припишет прогону чужую команду.
    """
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"gguf")
    draft = tmp_path / "draft.gguf"
    draft.write_bytes(b"gguf")
    specs: list = []
    monkeypatch.setattr(jobs, "server_status", lambda: {"running": False})
    monkeypatch.setattr(jobs, "llama_manager", lambda: object())
    monkeypatch.setattr(
        jobs, "connect", lambda spec, manager=None, **kwargs: specs.append(spec) or object()
    )
    cfg = Config(
        models={
            "m": {
                "file": str(gguf),
                "draft": str(draft),
                "ctx": 8192,
                "parallel": 1,
                "draft_n_max": 5,
                "kv_type": "f16",
            }
        },
        num_ctx=4096,
        parallel=3,
    )
    job = jobs.Job(id="j4", kind="translate", book_id="m", book_title="M")

    jobs.start_client(job, cfg, "m", think=None)

    assert (specs[0].ctx, specs[0].parallel) == (8192, 1), "сервер поднимается по профилю"
    assert cfg.parallel == 1, "нитей раннера столько же, сколько слотов (инвариант 16)"
    assert job.meta["serving"] == {
        "ctx": 8192,
        "parallel": 1,
        "kv_type": "f16",
        "flash_attn": "on",
        "gpu_layers": "all",
        "load_mode": "mlock",
        "draft": "draft.gguf",
        "draft_n_max": 5,
        "template": None,
        "extra_args": [],
    }
    assert "F:" not in str(job.meta["serving"]) and ":\\" not in str(job.meta["serving"])
    assert job.meta["think"] is None, "профиль без think не навязывает рассуждения"


def test_start_client_takes_think_from_the_profile_when_flag_is_unset(tmp_path, monkeypatch):
    """think=None у прямого вызова API не означал «как в профиле».

    Профиль выключенного think (инвариант 9: рассуждения дороже впятеро) должен
    доходить до клиента так же, как в CLI, и падать в meta — иначе баг-репорт
    собирал команду без флага, а прогон шёл с ним.
    """
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"gguf")
    kwargs: list[dict] = []
    monkeypatch.setattr(jobs, "server_status", lambda: {"running": False})
    monkeypatch.setattr(jobs, "llama_manager", lambda: object())
    monkeypatch.setattr(
        jobs, "connect", lambda spec, manager=None, **kw: kwargs.append(kw) or object()
    )
    cfg = Config(
        models={"m": {"file": str(gguf), "ctx": 4096, "parallel": 1, "think": False}},
        num_ctx=4096,
        parallel=1,
    )
    job = jobs.Job(id="j-think", kind="translate", book_id="m", book_title="M")

    jobs.start_client(job, cfg, "m", think=None)
    assert kwargs[0]["think"] is False, "профиль выключенного think важнее дефолта"
    assert job.meta["think"] is False

    jobs.start_client(job, cfg, "m", think=True)
    assert kwargs[1]["think"] is True, "явный флаг важнее профиля"
    assert job.meta["think"] is True


def _stub_health(monkeypatch, state: str) -> None:
    """Единственный сетевой вызов start_client — вопрос порту до connect."""

    class FakeClient:
        def __init__(self, base_url: str, **kwargs):
            self.base_url = base_url

        def health(self) -> str:
            return state

    monkeypatch.setattr(jobs, "LlamaClient", FakeClient)


def _warm_cfg(tmp_path) -> Config:
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"gguf")
    return Config(
        models={"m": {"file": str(gguf), "ctx": 4096, "parallel": 3}},
        num_ctx=4096,
        parallel=3,
    )


@pytest.mark.parametrize(
    "state, needle, absent",
    [
        ("down", "Запускаю llama-server", "уже отвечает"),
        ("loading", "уже отвечает llama-server", "GGUF грузится с диска"),
        ("ok", "уже отвечает llama-server", "GGUF грузится с диска"),
    ],
)
def test_start_client_says_who_holds_the_port_before_connecting(
    tmp_path, monkeypatch, state, needle, absent
):
    """Вчера задача молча вставала на занятом порту: в журнале не было ни строки про вахту.

    Строка пишется до connect — при отказе менеджера это единственное, что человек
    увидит в журнале правки или этапа памяти.
    """
    job = jobs.Job(id="warm", kind="translate", book_id="b", book_title="B")
    lines_at_connect: list[int] = []

    def fake_connect(spec, manager=None, **kwargs):
        lines_at_connect.append(len(job.lines))
        return object()

    _stub_health(monkeypatch, state)
    monkeypatch.setattr(jobs, "server_status", lambda: {"running": False})
    monkeypatch.setattr(jobs, "llama_manager", lambda: object())
    monkeypatch.setattr(jobs, "connect", fake_connect)

    jobs.start_client(job, _warm_cfg(tmp_path), "m", think=None)

    journal = _log(job)
    assert needle in journal, journal
    assert absent not in journal, journal
    assert lines_at_connect == [1], "строка о порте обязана опередить connect"


def test_start_client_records_an_adopted_server(tmp_path, monkeypatch):
    """Подхваченный сервер — отдельная запись в meta: тюнинг профиля не проверен.

    Иначе chrF прогона на чужом процессе сравнивался бы с замером того режима,
    который студия запросила, но не получила.
    """
    _stub_health(monkeypatch, "ok")
    monkeypatch.setattr(jobs, "server_status", lambda: {
        "running": True,
        "adopted": True,
        "alias": "m",
        "build": "b12974-72a780e6a",
        "ctx": 8192,
        "parallel": 5,
    })
    monkeypatch.setattr(jobs, "llama_manager", lambda: object())
    monkeypatch.setattr(jobs, "connect", lambda spec, manager=None, **kw: object())
    job = jobs.Job(id="adopt", kind="translate", book_id="b", book_title="B")

    jobs.start_client(job, _warm_cfg(tmp_path), "m", think=None)

    assert job.meta["serving"]["adopted"] == {
        "alias": "m",
        "build": "b12974-72a780e6a",
        "ctx": 8192,
        "slots": 5,
    }
    assert job.meta["serving"]["ctx"] == 4096, "профиль в журнале остаётся профилем"
    journal = _log(job)
    assert "Подхвачен сервер" in journal and "ctx на слот 8192" in journal
    assert "не проверяется" in journal, "журнал обязан честно сказать про KV-кэш и черновик"


def test_start_client_keeps_a_self_started_run_clean(tmp_path, monkeypatch):
    """Свой сервер: в meta нет пометки о подхвате, в журнале — строчки про чужой процесс."""
    _stub_health(monkeypatch, "down")
    monkeypatch.setattr(jobs, "server_status", lambda: {"running": True, "adopted": False})
    monkeypatch.setattr(jobs, "llama_manager", lambda: object())
    monkeypatch.setattr(jobs, "connect", lambda spec, manager=None, **kw: object())
    job = jobs.Job(id="own", kind="translate", book_id="b", book_title="B")

    jobs.start_client(job, _warm_cfg(tmp_path), "m", think=None)

    assert "adopted" not in job.meta["serving"]
    assert "Подхвачен сервер" not in _log(job)


class _ReleaseManager:
    """Менеджер порта для release_server: видно, что именно просили сделать."""

    def __init__(self, status: dict, outcome: str | None = None):
        self.status_value = status
        self.outcome = outcome
        self.stops = 0
        self.specs: list = []

    def status(self) -> dict:
        return dict(self.status_value)

    def stop(self, *, force: bool = False) -> None:
        self.stops += 1

    def release_for(self, spec) -> str | None:
        self.specs.append(spec)
        return self.outcome


def _release_case(monkeypatch, manager):
    monkeypatch.setattr(jobs, "llama_manager", lambda: manager)
    job = jobs.Job(id="rel", kind="fix", book_id="b", book_title="B")
    return job


def test_release_server_leaves_a_quiet_port_alone(monkeypatch):
    manager = _ReleaseManager({"running": False})
    job = _release_case(monkeypatch, manager)

    jobs.release_server(job, Config(models={"m": {"file": "m.gguf"}}), "m")

    assert manager.stops == 0 and manager.specs == [] and job.lines == []


def test_release_server_stops_its_own_server_for_a_child_task(monkeypatch):
    """Дочерний `translator` поднимает СВОЙ сервер: порт нужно освободить заранее."""
    manager = _ReleaseManager({"running": True, "alias": "m"}, outcome="stopped")
    job = _release_case(monkeypatch, manager)

    jobs.release_server(job, Config(llama_port=8081, models={"m": {"file": "m.gguf"}}))

    assert manager.stops == 1 and manager.specs == []
    assert "Сервер остановлен" in _log(job) and "8081" in _log(job)


def test_release_server_keeps_a_foreign_server_the_child_can_reuse(monkeypatch):
    manager = _ReleaseManager({"running": True, "adopted": True, "alias": "m"}, outcome="reusable")
    job = _release_case(monkeypatch, manager)

    jobs.release_server(
        job, Config(models={"m": {"file": "m.gguf", "ctx": 4096, "parallel": 3}}), "m"
    )

    assert manager.stops == 0, "чужой процесс без нужды не останавливается"
    assert manager.specs[0].alias == "m"
    assert "остаётся за сервером" in _log(job)


def test_release_server_frees_the_port_for_another_model(monkeypatch):
    """Этап памяти идёт другой моделью: оставленный сервер встал бы между процессами."""
    manager = _ReleaseManager(
        {"running": True, "adopted": True, "alias": "m"}, outcome="released"
    )
    job = _release_case(monkeypatch, manager)

    jobs.release_server(
        job,
        Config(models={"m": {"file": "m.gguf"}, "child": {"file": "child.gguf"}}),
        "child",
    )

    assert manager.stops == 0, "освобождение адресное — внутри release_for"
    assert "поднятый не этой студией" in _log(job) and "child" in _log(job)


def test_release_server_of_an_unknown_profile_stops_the_server_anyway(monkeypatch):
    """Опечатка в --model не должна оставить порт занятым: освобождаем под дочернюю задачу."""
    manager = _ReleaseManager({"running": True, "alias": "m"}, outcome="stopped")
    job = _release_case(monkeypatch, manager)

    jobs.release_server(job, Config(models={"m": {"file": "m.gguf"}}), "nope")

    assert manager.specs == [] and manager.stops == 1


def test_manual_fix_forwards_the_report_identity(tmp_path, monkeypatch):
    """Свой JSON выбранных замечаний несёт и следы книг: правка сверяет редакции."""
    entry = _entry("fixme", output=str(tmp_path / "fixme.ru.epub"))
    (tmp_path / "fixme.ru.epub").write_bytes(b"docx")
    report = {
        "findings": [
            {"chapter": 0, "block": 1, "kind": "числа", "severity": "error", "source": "One"}
        ],
        "errors": 1,
        "warnings": 0,
        "source_sha256": "a" * 64,
        "output_sha256": "b" * 64,
    }
    monkeypatch.setattr(jobs.library, "audit_report", lambda book_id: report)
    monkeypatch.setattr(jobs, "_audit_path", lambda _entry: tmp_path / "audit.json")
    monkeypatch.setattr(
        jobs,
        "_audit",
        lambda *args, **kwargs: {"path": str(tmp_path / "audit.json"), "summary": {}},
    )
    monkeypatch.setattr(jobs, "STUDIO_DIR", tmp_path)
    monkeypatch.setattr(jobs, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        jobs, "log_file", lambda path, lang, kind, owner=None: tmp_path / "fixes.jsonl"
    )
    calls: list[list[str]] = []
    monkeypatch.setattr(jobs, "_run_cli", lambda job, args: calls.append(args) or 0)

    job = jobs.Job(id="j", kind="fix", book_id="b", book_title="t")
    jobs.fix(job, entry, {"severity": "error", "model": "gemma4-31b", "think": False})

    selected = json.loads(next(tmp_path.glob("*.selected.json")).read_text(encoding="utf-8"))
    assert selected["source_sha256"] == "a" * 64
    assert selected["output_sha256"] == "b" * 64
    assert "--trust-addressing" not in calls[0]
    assert job.meta["model"] == "gemma4-31b"
    assert job.meta["think"] is False
    assert job.meta["dry_run"] is False
    report = job.meta["report"]
    assert report.endswith(".selected.json") and "\\" not in report
    assert not os.path.isabs(report), "репорт правки живёт в репозитории — путь относительный"


def test_auto_fix_reuses_the_warm_client_instead_of_a_child(tmp_path, monkeypatch):
    """Auto-fix той же модели не останавливает тёплый сервер: правка идёт в этом
    же процессе с клиентом перевода. Прежний путь гасил сервер ради дочернего
    `translator fix`, и модель грузилась с диска заново на каждой книге."""
    released: list[str] = []
    monkeypatch.setattr(jobs, "release_server", lambda job, cfg: released.append("stop"))
    monkeypatch.setattr(
        jobs,
        "_run_cli",
        lambda job, args: pytest.fail("auto-fix не должен рождать дочерний CLI"),
    )
    monkeypatch.setattr(
        jobs,
        "_audit",
        lambda *args, **kwargs: {"path": str(tmp_path / "audit.json"), "summary": {}},
    )
    monkeypatch.setattr(jobs, "STUDIO_DIR", tmp_path)

    captured: dict = {}
    fake_client = object()

    def fake_run_fix(source, output, report, cfg, **kwargs):
        captured.update(kwargs, source=source, output=output, report=report)
        # Пустая строка — часть контракта `print`: и `_report`, и `run_fix` печатают
        # разделитель вызовом без аргументов. Заглушка обязана это воспроизводить,
        # иначе подмена `progress=job.emit` проверяется только на непустых строках.
        kwargs["progress"]()
        kwargs["progress"]("  правка блока 0:1")
        kwargs["error"]("предупреждение правки")
        return 0

    monkeypatch.setattr(jobs, "run_fix", fake_run_fix)
    job = jobs.Job(id="af", kind="translate", book_id="book", book_title="Book")
    audit_path = tmp_path / "audit.json"
    audit_path.write_text(
        json.dumps(
            {
                "findings": [
                    {"chapter": 0, "block": 1, "kind": "числа", "severity": "error", "source": "One"}
                ]
            }
        ),
        encoding="utf-8",
    )
    audit = {"path": str(audit_path), "summary": {"errors": 2, "warnings": 1}}

    _result, fix = jobs._auto_fix_after_translate(
        job,
        _entry("book", output=str(tmp_path / "book.ru.epub")),
        tmp_path / "book.ru.epub",
        audit,
        _FakeConfig(),
        fake_client,
        "translategemma-27b",
        None,
        None,
    )

    assert released == [], "тёплый сервер обязан остаться работать"
    assert captured["client"] is fake_client, "правка переиспользует клиента перевода"
    assert captured["model"] == "translategemma-27b"
    assert captured["severity"] == "error"
    assert captured["should_stop"] == job.cancel.is_set, "мягкая остановка доезжает до правки"
    assert fix is not None
    journal = [line["t"] for line in job.lines]
    assert not any("автоисправление не выполнено" in line for line in journal), journal
    assert "  правка блока 0:1" in journal and "предупреждение правки" in journal


class _FakeStdout:
    def __init__(self, lines):
        self._lines = lines

    def __iter__(self):
        return iter(self._lines)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _stub_cli(monkeypatch, lines, poll_value=None, wait_code=0):
    """Подменяет Popen и тяжёлые зависимости _run_cli: реальный процесс не нужен."""
    monkeypatch.setattr(jobs, "load_config", lambda: None)
    released: list = []
    monkeypatch.setattr(
        jobs, "release_server", lambda job, cfg, for_model=None: released.append(for_model)
    )

    sink = released

    class FakeProcess:
        pid = 4242
        stdout = _FakeStdout(lines)
        # Тело класса не читает объёмлющую функцию через собственное имя:
        # `released = released` выглядело бы новым полем, а не тем же списком.
        released = sink

        def poll(self):
            return poll_value

        def wait(self, timeout=None):
            return wait_code

    monkeypatch.setattr(jobs.subprocess, "Popen", lambda *args, **kwargs: FakeProcess())
    return FakeProcess


def test_run_cli_stops_silent_child_and_kills_its_tree(monkeypatch):
    """Стоп замечается без единой строки вывода: ребёнок может молчать минутами,
    а у него самого — свой llama-server, которого TerminateProcess не берёт."""
    _stub_cli(monkeypatch, lines=[], wait_code=1)
    killed: list[int] = []
    monkeypatch.setattr(jobs, "_kill_tree", lambda process: killed.append(process.pid))
    job = jobs.Job(id="cli1", kind="fix", book_id="book", book_title="Book")
    job.cancel.set()

    code = jobs._run_cli(job, ["fix", "book.epub"])

    assert code == 1
    assert killed == [4242], "дерево процессов должно уйти под taskkill, а не terminate"
    assert "Процесс остановлен" in _log(job)


def test_run_cli_streams_output_without_stop(monkeypatch):
    _stub_cli(monkeypatch, lines=["line one\n", "line two\n"], poll_value=0, wait_code=0)
    job = jobs.Job(id="cli2", kind="fix", book_id="book", book_title="Book")

    code = jobs._run_cli(job, ["fix", "book.epub"])

    assert code == 0
    text = _log(job)
    assert "line one" in text and "line two" in text


def test_run_cli_frees_the_port_for_the_child_model(monkeypatch):
    """Дочерняя команда поднимает свой сервер — освобождаем порт под её профиль.

    Этап памяти идёт gemma4-31b, а студия сидит на translategemma-27b: без этого
    ребёнок падал на занятом порту, и книга останавливалась на середине этапа.
    """
    FakeProcess = _stub_cli(monkeypatch, lines=["ok\n"], poll_value=0, wait_code=0)

    jobs._run_cli(jobs.Job(id="cli3", kind="memory", book_id="b", book_title="B"),
                  ["memory", "book.epub", "--model", "gemma4-31b"])

    assert FakeProcess.released == ["gemma4-31b"]


def test_run_cli_without_a_model_flag_still_frees_the_port(monkeypatch):
    """Без --model ребёнок возьмёт `model` из конфига — порт всё равно нужен ему."""
    FakeProcess = _stub_cli(monkeypatch, lines=["ok\n"], poll_value=0, wait_code=0)

    jobs._run_cli(jobs.Job(id="cli4", kind="fix", book_id="b", book_title="B"),
                  ["fix", "book.epub", "--severity", "error"])

    assert FakeProcess.released == [None]


def test_cli_model_reads_the_flag_of_a_child_command():
    assert jobs._cli_model(["memory", "b.epub", "--model", "gemma4-31b"]) == "gemma4-31b"
    assert jobs._cli_model(["fix", "b.epub"]) is None
    assert jobs._cli_model(["fix", "b.epub", "--model"]) is None, "флаг без значения — не модель"


@pytest.mark.skipif(os.name != "nt", reason="дерево процессов проверяется на Windows")
def test_kill_tree_ends_a_real_child():
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import subprocess, sys, time\n"
            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            "time.sleep(60)",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        time.sleep(1.0)
        assert process.poll() is None
        jobs._kill_tree(process)
        assert process.wait(timeout=10) != 0
    finally:
        if process.poll() is None:
            process.kill()
