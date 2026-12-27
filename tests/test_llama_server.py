from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from translator.config import Config, server_spec
from translator.llm import server as srv
from translator.llm.server import (
    LlamaError,
    ServerManager,
    ServerSpec,
    _probe_health,
    _probe_props,
    adoption_problem,
    get_manager,
    live_from_props,
)

GGUF_NAME = "main.gguf"
LOG_NAME = "llama-server.log"
_UNSET = object()

# Всё, с чем сервер обязан подняться: без --parallel и нужного --ctx-size сыпется
# инвариант 16 (чанки в полёте), без mlock первый прогон после простоя идёт по диску.
SPEC_FIELDS = (
    "binary",
    "file",
    "alias",
    "port",
    "ctx",
    "parallel",
    "draft",
    "template_file",
    "kv_type",
    "load_mode",
    "flash_attn",
    "gpu_layers",
    "extra_args",
)


def touch(path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("placeholder", encoding="utf-8")
    return str(path)


def engine_paths(tmp_path) -> dict[str, str]:
    """Файлы движка: command() проверяет только их существование."""
    return {
        "binary": touch(tmp_path / "bin" / "llama-server.exe"),
        "file": touch(tmp_path / "models" / GGUF_NAME),
        "template": touch(tmp_path / "templates" / "translategemma.jinja"),
        "draft": touch(tmp_path / "models" / "draft.gguf"),
    }


def make_spec(tmp_path, **overrides) -> ServerSpec:
    paths = engine_paths(tmp_path)
    kwargs: dict = {
        "binary": paths["binary"],
        "file": paths["file"],
        "alias": "translategemma-27b",
        "port": 8081,
        "ctx": 4096,
        "parallel": 3,
    }
    kwargs.update(overrides)
    return ServerSpec(**kwargs)


def value_after(args: list[str], flag: str) -> str:
    """Значение флага: он обязан встречаться ровно раз и стоять перед значением."""
    positions = [index for index, item in enumerate(args) if item == flag]
    assert len(positions) == 1, f"флаг {flag} встречается {len(positions)} раз: {args}"
    return args[positions[0] + 1]


def position(args: list[str], flag: str) -> int:
    assert flag in args, f"нет флага {flag}: {args}"
    return args.index(flag)


class FakeResponse:
    def __init__(self, body: bytes):
        self.body = body
        self.closed = False

    def read(self) -> bytes:
        return self.body

    def close(self) -> None:
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def http_error(url: str, code: int, body: bytes = b'{"error":"boom"}') -> urllib.error.HTTPError:
    return urllib.error.HTTPError(url, code, "server error", {}, io.BytesIO(body))


class HttpStub:
    """urllib.request.urlopen на замену: скрипт ответов по пути запроса.

    Ответы скрипта расходуются по одному, последний остаётся действующим: цикл
    ожидания готовности крутится много раз, прописывать каждый шаг не нужно.
    Путь без скрипта и без default — ошибка теста, а не запрос в сеть.
    """

    def __init__(self, routes: dict[str, list] | None = None, default=None):
        self.routes = {path: list(items) for path, items in (routes or {}).items()}
        self.default = default
        self.paths: list[str] = []

    def __call__(self, request, timeout=None):
        url = getattr(request, "full_url", str(request))
        path = urlsplit(url).path
        self.paths.append(path)
        script = self.routes.get(path)
        if script:
            item = script.pop(0) if len(script) > 1 else script[0]
        elif self.default is not None:
            item = self.default
        else:
            raise AssertionError(f"нет ответа на {path}; запланированы {sorted(self.routes)}")
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, int):
            raise http_error(url, item)
        if isinstance(item, FakeResponse):
            return item
        body = item if isinstance(item, bytes) else json.dumps(item).encode("utf-8")
        return FakeResponse(body)

    def count(self, path: str) -> int:
        return self.paths.count(path)


REFUSED = urllib.error.URLError(ConnectionRefusedError(10061, "отказ в подключении"))


def install_http(monkeypatch, routes: dict[str, list] | None = None, default=REFUSED) -> HttpStub:
    stub = HttpStub(routes, default=default)
    monkeypatch.setattr(urllib.request, "urlopen", stub)
    return stub


class FakeClock:
    """Время для циклов ожидания: sleep переводит стрелки, но не задерживает тест."""

    def __init__(self, start: float = 1000.0):
        self.now = start
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class FakeProcess:
    def __init__(self, args, events: list[str], *, stubborn: bool = False, exit_code: int | None = None):
        self.args = list(args)
        self.events = events
        self.returncode = exit_code
        self.stubborn = stubborn
        self.log = None

    def poll(self):
        return self.returncode

    def terminate(self) -> None:
        self.events.append("terminate")
        if not self.stubborn:
            self.returncode = 0

    def kill(self) -> None:
        self.events.append("kill")
        self.returncode = -15

    def wait(self, timeout=None):
        self.events.append(f"wait:{timeout}")
        if self.returncode is None:
            raise subprocess.TimeoutExpired(self.args[0], timeout)
        return self.returncode


class ManagerHarness:
    """Менеджер без процессов и сети: Popen, HTTP-пробы и часы подменены."""

    def __init__(
        self,
        monkeypatch,
        tmp_path,
        *,
        health=("ok",),
        dead_state: str = "down",
        props=None,
        stubborn: bool = False,
        exit_code: int | None = None,
        log_path=_UNSET,
    ):
        self.events: list[str] = []
        self.processes: list[FakeProcess] = []
        self.commands: list[list[str]] = []
        self.health_states = list(health)
        self.dead_state = dead_state
        self.props_value = props
        self.stubborn = stubborn
        self.exit_code = exit_code
        self.log_path = str(tmp_path / "logs" / LOG_NAME) if log_path is _UNSET else log_path
        self.clock = FakeClock()
        self.manager = ServerManager(log_path=self.log_path)
        monkeypatch.setattr(srv.subprocess, "Popen", self._popen)
        monkeypatch.setattr(srv, "_probe_health", self._health)
        monkeypatch.setattr(srv, "_probe_props", lambda url: self.props_value)
        monkeypatch.setattr(srv, "time", self.clock)

    def _popen(self, args, **kwargs):
        self.events.append("start")
        self.commands.append(list(args))
        process = FakeProcess(args, self.events, stubborn=self.stubborn, exit_code=self.exit_code)
        process.log = kwargs.get("stdout")
        self.processes.append(process)
        return process

    def _health(self, url: str) -> str:
        # Мёртвый процесс больше не отвечает: иначе _stop_locked ждал бы порта вечно.
        if self.processes and self.processes[-1].poll() is not None:
            self.events.append("port-check")
            return self.dead_state
        if len(self.health_states) > 1:
            return self.health_states.pop(0)
        return self.health_states[0] if self.health_states else "ok"


# --- ServerSpec.command -------------------------------------------------------


def test_command_carries_the_engine_flags(tmp_path):
    spec = make_spec(tmp_path)
    args = spec.command()

    assert args[0] == spec.binary, "первый аргумент — сам бинарник"
    assert value_after(args, "--model") == spec.file
    assert value_after(args, "--alias") == spec.alias
    assert value_after(args, "--host") == "127.0.0.1", "сервер не должен смотреть наружу"
    assert value_after(args, "--port") == str(spec.port)
    assert value_after(args, "--parallel") == str(spec.parallel)
    assert value_after(args, "--flash-attn") == "on", "q8 KV работает только с flash-attn"
    assert value_after(args, "--cache-type-k") == "q8_0"
    assert value_after(args, "--cache-type-v") == "q8_0"
    assert value_after(args, "--load-mode") == "mlock"
    assert "--no-webui" in args


def test_ctx_size_is_split_between_slots(tmp_path):
    # llama.cpp делит общий контекст между слотами: 3 слота по 4096 = 12288.
    for ctx, parallel, expected in [(4096, 3, 12288), (8192, 1, 8192), (4096, 5, 20480)]:
        args = make_spec(tmp_path, ctx=ctx, parallel=parallel).command()
        assert value_after(args, "--ctx-size") == str(expected)


def test_zero_slots_never_shrink_the_context_to_zero(tmp_path):
    args = make_spec(tmp_path, ctx=4096, parallel=0).command()
    assert value_after(args, "--ctx-size") == "4096"


def test_kv_and_attention_follow_the_spec(tmp_path):
    spec = make_spec(tmp_path, kv_type="f16", flash_attn="off", load_mode="mmap", gpu_layers="20")
    args = spec.command()
    assert value_after(args, "--cache-type-k") == value_after(args, "--cache-type-v") == "f16"
    assert value_after(args, "--flash-attn") == "off"
    assert value_after(args, "--load-mode") == "mmap"
    assert value_after(args, "--n-gpu-layers") == "20"


def test_draft_adds_speculative_decoding_flags(tmp_path):
    draft = engine_paths(tmp_path)["draft"]
    spec = make_spec(tmp_path, draft=draft, draft_n_max=4)
    args = spec.command()
    assert value_after(args, "--spec-draft-model") == draft
    assert value_after(args, "--spec-type") == "draft-simple"
    assert value_after(args, "--spec-draft-n-max") == "4"


def test_no_draft_flags_without_a_draft(tmp_path):
    args = make_spec(tmp_path).command()
    assert not [flag for flag in args if flag.startswith("--spec-")]


def test_jinja_flag_stands_before_the_template_file(tmp_path):
    # Порядок значим: без --jinja сервер допускает только встроенные шаблоны
    # и отклоняет наш перенос из Modelfile.
    template = engine_paths(tmp_path)["template"]
    spec = make_spec(tmp_path, template_file=template)
    args = spec.command()
    assert position(args, "--jinja") < position(args, "--chat-template-file")
    assert value_after(args, "--chat-template-file") == template


def test_no_jinja_without_a_template(tmp_path):
    args = make_spec(tmp_path).command()
    assert "--jinja" not in args
    assert "--chat-template-file" not in args


def test_extra_args_go_last(tmp_path):
    args = make_spec(tmp_path, extra_args=["--no-mmap", "--threads", "16"]).command()
    assert args[-3:] == ["--no-mmap", "--threads", "16"]


def test_a_tuned_profile_key_reaches_the_command_line(tmp_path):
    """Ключ YAML → аргумент llama-server одним сквозным прогодом.

    На этом разъезде ServerSpec уже умел флаги, а резолвер профиля их не читал:
    «померить глубину спекуляции» давало прежнюю команду и прежний chrF.
    """
    paths = engine_paths(tmp_path)
    cfg = Config(
        llama_bin=paths["binary"],
        models={
            "tuned": {
                "file": paths["file"],
                "draft": paths["draft"],
                "template": paths["template"],
                "ctx": 8192,
                "parallel": 1,
                "draft_n_max": 6,
                "kv_type": "f16",
                "flash_attn": "off",
                "gpu_layers": "12",
                "load_mode": "mmap",
                "extra_args": ["--no-mmap"],
            }
        },
    )
    args = server_spec(cfg, "tuned").command()

    assert value_after(args, "--spec-draft-n-max") == "6"
    assert value_after(args, "--cache-type-k") == "f16"
    assert value_after(args, "--flash-attn") == "off"
    assert value_after(args, "--n-gpu-layers") == "12"
    assert value_after(args, "--load-mode") == "mmap"
    assert value_after(args, "--ctx-size") == "8192"
    assert args[-1] == "--no-mmap", "ручные аргументы идут после движковых флагов"


def test_a_profile_without_tuning_launches_the_untouched_command(tmp_path):
    """Обратная сторона: пока ключей нет, команда не меняется — старые замеры в силе."""
    paths = engine_paths(tmp_path)
    cfg = Config(
        llama_bin=paths["binary"],
        models={"plain": {"file": paths["file"], "ctx": 4096, "parallel": 3}},
    )
    tuned = server_spec(cfg, "plain")
    assert tuned.command() == make_spec(
        tmp_path, binary=paths["binary"], file=paths["file"], alias="plain", ctx=4096, parallel=3
    ).command()


def test_missing_binary_names_path_and_config_key(tmp_path):
    spec = make_spec(tmp_path, binary=str(tmp_path / "bin" / "absent.exe"))
    with pytest.raises(LlamaError) as excinfo:
        spec.command()
    message = str(excinfo.value)
    assert "absent.exe" in message, "в сообщении обязан быть путь, который не нашли"
    assert "llama_bin" in message, "сообщение обязано говорить, какой ключ конфига править"


def test_missing_gguf_names_path_and_profile_key(tmp_path):
    spec = make_spec(tmp_path, file=str(tmp_path / "models" / "absent.gguf"), alias="gemma4-31b")
    with pytest.raises(LlamaError) as excinfo:
        spec.command()
    message = str(excinfo.value)
    assert "absent.gguf" in message
    assert "gemma4-31b" in message and "models" in message, "подсказка ведёт в секцию models конфига"


def test_missing_template_names_its_path(tmp_path):
    spec = make_spec(tmp_path, template_file=str(tmp_path / "templates" / "absent.jinja"))
    with pytest.raises(LlamaError) as excinfo:
        spec.command()
    assert "absent.jinja" in str(excinfo.value)


def test_missing_draft_names_its_path(tmp_path):
    spec = make_spec(tmp_path, draft=str(tmp_path / "models" / "absent-draft.gguf"))
    with pytest.raises(LlamaError) as excinfo:
        spec.command()
    assert "absent-draft.gguf" in str(excinfo.value)


def test_broken_profile_never_starts_a_process(tmp_path, monkeypatch):
    # Нерабочий профиль обязан отваливаться до Popen: иначе за ночь студия
    # наплодит процессов, которые мгновенно умирают.
    harness = ManagerHarness(monkeypatch, tmp_path)
    spec = make_spec(tmp_path, file=str(tmp_path / "models" / "absent.gguf"))
    with pytest.raises(LlamaError):
        harness.manager.ensure(spec)
    assert harness.processes == []


# --- ServerSpec.signature -----------------------------------------------------


@pytest.fixture
def variant_values(tmp_path) -> dict:
    return {
        "binary": touch(tmp_path / "bin" / "llama-server-next.exe"),
        "file": touch(tmp_path / "models" / "other.gguf"),
        "alias": "gemma4-31b",
        "port": 9099,
        "ctx": 8192,
        "parallel": 1,
        "draft": touch(tmp_path / "models" / "other-draft.gguf"),
        "template_file": touch(tmp_path / "templates" / "other.jinja"),
        "kv_type": "f16",
        "load_mode": "mmap",
        "flash_attn": "off",
        "gpu_layers": "0",
        "extra_args": ["--no-mmap"],
    }


@pytest.mark.parametrize("field", SPEC_FIELDS)
def test_signature_follows_every_argument_of_the_command(tmp_path, variant_values, field):
    paths = engine_paths(tmp_path)
    base = make_spec(tmp_path, template_file=paths["template"], draft=paths["draft"])
    variant = replace(base, **{field: variant_values[field]})

    assert variant.command() != base.command(), f"{field} не попадает в команду запуска"
    assert variant.signature != base.signature, (
        f"{field} меняет команду, но не signature: ensure переиспользует старый процесс"
    )


def test_signature_ignores_only_the_waiting_budget(tmp_path):
    paths = engine_paths(tmp_path)
    base = make_spec(tmp_path, template_file=paths["template"], draft=paths["draft"])
    # Таймаут ожидания — это поведение клиента, а не аргумент сервера: менять его
    # не должно приводить к перезапуску 17-гигабайтной модели.
    assert replace(base, startup_timeout=30).signature == base.signature


def test_draft_n_max_belongs_to_the_signature(tmp_path):
    base = make_spec(tmp_path, draft=engine_paths(tmp_path)["draft"])
    variant = replace(base, draft_n_max=6)
    assert variant.command() != base.command()
    assert variant.signature != base.signature


# --- ServerManager.ensure / stop / status -------------------------------------


def test_ensure_reuses_the_live_server_of_the_same_profile(tmp_path, monkeypatch):
    harness = ManagerHarness(monkeypatch, tmp_path)
    spec = make_spec(tmp_path)
    first = harness.manager.ensure(spec)
    assert first.reused is False, "свежий запуск переиспользованием не считается"
    second = harness.manager.ensure(make_spec(tmp_path, ctx=4096))

    assert second is first, "живой сервер того же профиля переиспользуется"
    assert first.reused is True, "переиспользование должно быть видно вызывающему коду"
    assert len(harness.processes) == 1, "второй процесс поднимать нельзя: 24 ГБ VRAM"
    assert harness.commands[0] == spec.command()
    assert harness.events.count("terminate") == 0


def test_ensure_stops_the_old_process_before_starting_another_profile(tmp_path, monkeypatch):
    harness = ManagerHarness(monkeypatch, tmp_path)
    other_gguf = touch(tmp_path / "models" / "gemma.gguf")
    harness.manager.ensure(make_spec(tmp_path))
    harness.manager.ensure(make_spec(tmp_path, alias="gemma4-31b", file=other_gguf, parallel=1))

    starts = [index for index, event in enumerate(harness.events) if event == "start"]
    assert len(starts) == 2 == len(harness.processes)
    stop_index = harness.events.index("terminate")
    assert starts[0] < stop_index < starts[1], "старый сервер обязан уйти до старта нового"
    assert harness.processes[0].returncode == 0
    assert any(event.startswith("wait:") for event in harness.events), "остановка обязана дождаться процесса"


def test_ensure_replaces_a_process_that_died_between_jobs(tmp_path, monkeypatch):
    harness = ManagerHarness(monkeypatch, tmp_path)
    spec = make_spec(tmp_path)
    handle = harness.manager.ensure(spec)
    harness.processes[0].returncode = 1  # процесс упал уже после готовности

    assert harness.manager.status()["running"] is False, "мёртвый процесс не считается живым"

    fresh = harness.manager.ensure(spec)
    assert len(harness.processes) == 2
    assert harness.manager.status()["running"] is True
    assert fresh is not handle
    assert fresh.process is harness.processes[1]


def test_ensure_does_not_reuse_a_live_process_with_a_dead_port(tmp_path, monkeypatch):
    """Живой по poll(), но молчащий по /health сервер — зомби: он пересоздаётся.

    Poll ещё не означает готовность: процесс может висеть с мёртвым HTTP-потоком.
    Переиспользование вернуло бы клиенту порт, на котором никто не отвечает, и
    каждый чанк книги уходил бы в добивку.
    """
    harness = ManagerHarness(monkeypatch, tmp_path, health=("ok", "down", "ok"))
    spec = make_spec(tmp_path)
    harness.manager.ensure(spec)
    second = harness.manager.ensure(spec)

    assert second.reused is False, "молчащий сервер переиспользованием не считается"
    assert len(harness.processes) == 2, "зомби пересоздаётся, а не переиспользуется"
    assert harness.processes[0].returncode == 0, "старый процесс обязан быть остановлен"
    assert harness.events.index("terminate") < harness.events.index("start", 1), (
        "новый сервер поднимается после остановки зомби"
    )


def test_reuse_waits_through_the_loading_state(tmp_path, monkeypatch):
    """Сервер того же профиля ещё греется (его подняли секунду назад): дождаться
    готовности честнее, чем отдать переводчику неготовый процесс.
    """
    harness = ManagerHarness(monkeypatch, tmp_path, health=("ok", "loading", "loading", "ok"))
    spec = make_spec(tmp_path)
    harness.manager.ensure(spec)
    handle = harness.manager.ensure(spec)

    assert handle.reused is True, "после готовности сервер переиспользуется как обычно"
    assert len(harness.processes) == 1, "второй процесс поднимать нельзя: 24 ГБ VRAM"
    assert harness.events.count("terminate") == 0


def test_status_reports_the_live_server(tmp_path, monkeypatch):
    harness = ManagerHarness(monkeypatch, tmp_path)
    spec = make_spec(tmp_path, ctx=8192, parallel=1, draft=engine_paths(tmp_path)["draft"])
    harness.manager.ensure(spec)
    status = harness.manager.status()

    assert status["running"] is True
    assert status["alias"] == spec.alias
    assert status["file"] == spec.file
    assert status["port"] == spec.port
    assert status["ctx"] == 8192
    assert status["parallel"] == 1
    assert status["draft"] is True, "в статусе — признак драфта, а не путь к нему"
    assert isinstance(status["uptime"], int)


def test_status_without_a_started_server(tmp_path):
    assert ServerManager().status() == {"running": False}


def test_stop_terminates_the_process_and_forgets_it(tmp_path, monkeypatch):
    harness = ManagerHarness(monkeypatch, tmp_path)
    harness.manager.ensure(make_spec(tmp_path))
    process = harness.processes[0]

    harness.manager.stop()

    assert "terminate" in harness.events
    assert "kill" not in harness.events, "kill — только для упрямого процесса"
    assert process.log.closed is True, "файл журнала нельзя оставлять открытым"
    assert harness.manager.status() == {"running": False}
    harness.manager.stop()
    assert harness.events.count("terminate") == 1, "повторный stop не трогает мёртвый процесс"


def test_stop_kills_only_after_the_grace_period(tmp_path, monkeypatch):
    harness = ManagerHarness(monkeypatch, tmp_path, stubborn=True)
    harness.manager.ensure(make_spec(tmp_path))
    harness.manager.stop()

    assert harness.events.count("terminate") == 1
    assert "kill" in harness.events
    assert harness.events.index("kill") > harness.events.index("terminate")
    waits = [event for event in harness.events if event.startswith("wait:")]
    assert len(waits) == 2
    assert all(event != "wait:None" for event in waits), "wait обязан быть с таймаутом: иначе студия виснет"


def test_stop_waits_for_the_port_to_be_released(tmp_path, monkeypatch):
    # CUDA освобождает память не в момент exit(): следующий процесс, поднятый сразу,
    # ловит OOM. Переход 27B → 31B внутри одной книги на этом и держится.
    harness = ManagerHarness(monkeypatch, tmp_path, dead_state="loading")
    harness.manager.ensure(make_spec(tmp_path))
    started = harness.clock.now
    harness.manager.stop()
    waited = harness.clock.now - started

    assert waited >= srv.RELEASE_FLOOR + srv.RELEASE_TIMEOUT - 0.5, (
        "после terminate менеджер обязан опросить порт"
    )
    assert waited <= srv.RELEASE_FLOOR + srv.RELEASE_TIMEOUT + 0.5, (
        "ожидание ограничено: студия не виснет вечно"
    )


def test_stop_waits_even_when_the_port_is_already_down(tmp_path, monkeypatch):
    """Процесс умер мгновенно — порт молчит ещё до начала освобождения CUDA.

    Без безусловной нижней паузы цикл опроса нулевой: память продолжает
    освобождаться, а следующий сервер уже ловит OOM.
    """
    harness = ManagerHarness(monkeypatch, tmp_path, dead_state="down")
    harness.manager.ensure(make_spec(tmp_path))
    started = harness.clock.now
    harness.manager.stop()
    waited = harness.clock.now - started

    assert waited >= srv.RELEASE_FLOOR, "нижняя пауза обязательна даже при молчащем порту"
    assert waited <= srv.RELEASE_FLOOR + srv.RELEASE_TIMEOUT + 0.5


def test_profile_switch_waits_before_starting_the_next_server(tmp_path, monkeypatch):
    harness = ManagerHarness(monkeypatch, tmp_path, dead_state="loading")
    harness.manager.ensure(make_spec(tmp_path))
    other_gguf = touch(tmp_path / "models" / "gemma.gguf")
    harness.manager.ensure(make_spec(tmp_path, alias="gemma4-31b", file=other_gguf, parallel=1))

    starts = [index for index, event in enumerate(harness.events) if event == "start"]
    terminate = harness.events.index("terminate")
    assert len(starts) == 2
    assert starts[0] < terminate < starts[1]
    checks = [index for index, event in enumerate(harness.events) if event == "port-check"]
    assert checks and terminate < checks[0] < starts[1], "новый сервер стартует только после освобождения порта"


def test_manager_without_log_path_writes_nothing(tmp_path, monkeypatch):
    harness = ManagerHarness(monkeypatch, tmp_path, log_path=None)
    harness.manager.ensure(make_spec(tmp_path))

    assert harness.processes[0].log is subprocess.DEVNULL
    assert not (tmp_path / "logs").exists()
    harness.manager.stop()


def test_log_path_without_a_directory_still_opens(tmp_path, monkeypatch):
    """Голое имя файла: `os.path.dirname` пуст — каталог создавать не из чего, но журнал писать можно."""
    monkeypatch.chdir(tmp_path)
    harness = ManagerHarness(monkeypatch, tmp_path, log_path=LOG_NAME)
    harness.manager.ensure(make_spec(tmp_path))

    assert (tmp_path / LOG_NAME).exists()
    harness.manager.stop()


def test_log_of_the_previous_session_survives_the_next_start(tmp_path, monkeypatch):
    """Малый журнал прошлой сессии не стирается: причина вчерашнего падения видна
    только в нём, а новый запуск может упасть по своей причине.
    """
    harness = ManagerHarness(monkeypatch, tmp_path)
    harness.manager.ensure(make_spec(tmp_path))
    harness.manager.stop()
    log = Path(harness.log_path)
    log.write_text("причина прошлого падения: CUDA out of memory\n", encoding="utf-8")

    harness.manager.ensure(make_spec(tmp_path))

    rotated = Path(f"{harness.log_path}.1")
    assert rotated.exists(), "журнал прошлой сессии обязан сохраниться рядом"
    assert "out of memory" in rotated.read_text(encoding="utf-8")
    assert log.exists(), "новый запуск пишет в пустой журнал того же пути"


# --- готовность ---------------------------------------------------------------


def test_ensure_waits_through_the_loading_state(tmp_path, monkeypatch):
    """503 — «модель грузится»: ждём. 200 с "ok" — сервер готов, можно переводить."""
    clock = FakeClock()
    http = install_http(
        monkeypatch,
        {"/health": [503, 503, FakeResponse(b'{"status": "ok"}')]},
    )
    processes: list[FakeProcess] = []

    def popen(args, **kwargs):
        processes.append(FakeProcess(args, []))
        return processes[-1]

    monkeypatch.setattr(srv, "time", clock)
    monkeypatch.setattr(srv.subprocess, "Popen", popen)
    manager = ServerManager(log_path=str(tmp_path / "logs" / LOG_NAME))

    handle = manager.ensure(make_spec(tmp_path, startup_timeout=20))

    assert handle.process is processes[0]
    assert http.count("/health") == 3, "на 503 сервер не считается готовым и не считается мёртвым"
    assert len(clock.sleeps) == 2, "между тремя пробами обязана быть пауза, а не занятый GIL"
    assert all(0 < pause <= 5 for pause in clock.sleeps), "пауза короткая, но не нулевая"
    assert handle.process.poll() is None, "ожидание не должно трогать процесс"


def test_dead_process_during_startup_reports_code_and_log(tmp_path, monkeypatch):
    harness = ManagerHarness(monkeypatch, tmp_path, health=("loading",), exit_code=137)
    with pytest.raises(LlamaError) as excinfo:
        harness.manager.ensure(make_spec(tmp_path, startup_timeout=10))

    message = str(excinfo.value)
    assert "137" in message, "код выхода — главное, что видно пользователю"
    assert LOG_NAME in message, "путь к журналу обязан быть в сообщении"
    assert harness.manager.status() == {"running": False}
    assert harness.processes[0].log.closed is True


@pytest.mark.parametrize("health_state", ["loading", "down"])
def test_startup_deadline_is_reported(tmp_path, monkeypatch, health_state):
    harness = ManagerHarness(monkeypatch, tmp_path, health=(health_state,))
    spec = make_spec(tmp_path, startup_timeout=3)
    started = harness.clock.now
    with pytest.raises(LlamaError) as excinfo:
        harness.manager.ensure(spec)

    waited = harness.clock.now - started
    assert GGUF_NAME in str(excinfo.value), "по названию модели понятно, какой профиль не поднялся"
    floor = srv.RELEASE_FLOOR  # сорванный запуск закрывается через _stop_locked: пауза там
    assert spec.startup_timeout + floor <= waited < spec.startup_timeout + floor + 1.0, (
        "ждём ровно дедлайн, не больше"
    )
    assert harness.clock.sleeps, "цикл обязан засыпать между пробами, а не долбить порт"
    assert harness.manager.status() == {"running": False}
    assert harness.processes[0].log.closed is True, "сорванный запуск не оставляет открытого журнала"


def test_failed_start_frees_the_manager_for_the_next_attempt(tmp_path, monkeypatch):
    harness = ManagerHarness(monkeypatch, tmp_path, health=("loading",), exit_code=1)
    spec = make_spec(tmp_path, startup_timeout=5)
    with pytest.raises(LlamaError):
        harness.manager.ensure(spec)

    harness.exit_code = None
    harness.health_states = ["ok"]
    harness.manager.ensure(spec)
    assert len(harness.processes) == 2, "после сорванного старта сервер поднимается заново"


# --- пробы порта --------------------------------------------------------------


def test_port_taken_by_other_server_is_reported(tmp_path, monkeypatch):
    harness = ManagerHarness(monkeypatch, tmp_path, props={"model_alias": "gemma4-31b"})
    with pytest.raises(LlamaError) as excinfo:
        harness.manager.ensure(make_spec(tmp_path))

    message = str(excinfo.value)
    assert "8081" in message, "порт — то, что пользователь поменяет"
    assert "llama_port" in message, "подсказка обязана называть ключ конфига"
    assert harness.processes == [], "на занятом порту процесс не поднимается"
    assert harness.manager.status() == {"running": False}


def test_free_port_does_not_block_the_start(tmp_path, monkeypatch):
    harness = ManagerHarness(monkeypatch, tmp_path, props=None)
    assert harness.manager.ensure(make_spec(tmp_path)) is not None


@pytest.mark.parametrize(
    "reply, expected",
    [
        (b'{"status": "ok"}', "ok"),
        ({"status": "ok"}, "ok"),
        (b'{"error": "model is loading"}', "loading"),
        (503, "loading"),
        (500, "down"),
        (404, "down"),
        (REFUSED, "down"),
        (TimeoutError(), "down"),
    ],
)
def test_probe_health_maps_the_server_state(monkeypatch, reply, expected):
    http = install_http(monkeypatch, {"/health": [reply]})
    assert _probe_health("http://127.0.0.1:8081") == expected
    assert http.count("/health") == 1


def test_probe_props_returns_the_loaded_model(monkeypatch):
    http = install_http(monkeypatch, {"/props": [{"model_alias": "translategemma-27b"}]})
    assert _probe_props("http://127.0.0.1:8081") == {"model_alias": "translategemma-27b"}
    assert http.count("/props") == 1


@pytest.mark.parametrize(
    "reply",
    [REFUSED, TimeoutError(), 500, b"<html>not json</html>", b"[1, 2, 3]"],
)
def test_probe_props_is_silent_when_the_port_is_not_ours(monkeypatch, reply):
    install_http(monkeypatch, {"/props": [reply]})
    assert _probe_props("http://127.0.0.1:8081") is None


# --- подхват живого сервера ---------------------------------------------------


def live_props(tmp_path, **overrides) -> dict:
    """`/props` живого b12974 ровно в том виде, в каком его отдаёт сервер.

    Ключи сняты с реального процесса: `model_path` — в прямых слэшах, контекст —
    внутри `default_generation_settings` на слот, `total_slots` — общее.
    """
    props = {
        "model_alias": "translategemma-27b",
        "model_path": (tmp_path / "models" / GGUF_NAME).as_posix(),
        "total_slots": 3,
        "default_generation_settings": {"n_ctx": 4096},
        "chat_template": "placeholder",
        "build_info": "b12974-72a780e6a",
    }
    props.update(overrides)
    return props


def adoptable_spec(tmp_path, **overrides) -> ServerSpec:
    """Профиль, под который `live_props` годится: со своим chat-шаблоном."""
    return make_spec(tmp_path, template_file=engine_paths(tmp_path)["template"], **overrides)


def test_live_from_props_reads_what_b12974_reports(tmp_path):
    live = live_from_props(live_props(tmp_path))

    assert live.alias == "translategemma-27b"
    assert live.slots == 3 and live.ctx == 4096
    assert live.build == "b12974-72a780e6a"
    assert live.file.endswith(GGUF_NAME)


def test_live_from_props_of_an_empty_reply_is_all_zeros(tmp_path):
    live = live_from_props({})

    assert (live.alias, live.file, live.build, live.template) == ("", "", "", "")
    assert live.slots == 0 and live.ctx == 0, "молчание сервера — ноль, а не «вместит всё»"


def test_a_leftover_server_of_the_same_profile_is_adopted(tmp_path, monkeypatch):
    """Вчерашняя блокировка: порт держит процесс из умершей студии.

    Отказывать задаче из-за этого было главной причиной застоя — сервер тот же
    самый, GGUF уже в VRAM, а перевод вставал и ждал ручного llama-stop.
    """
    harness = ManagerHarness(monkeypatch, tmp_path, props=live_props(tmp_path))

    handle = harness.manager.ensure(adoptable_spec(tmp_path))

    assert harness.processes == [] and "start" not in harness.events, "GGUF не перечитывается"
    assert handle.process is None and handle.adopted is True and handle.reused is True
    state = harness.manager.status()
    assert state["adopted"] is True and state["running"] is True
    assert state["build"] == "b12974-72a780e6a"
    harness.manager.stop()


def test_adopting_never_terminates_a_process_we_did_not_start(tmp_path, monkeypatch):
    harness = ManagerHarness(monkeypatch, tmp_path, props=live_props(tmp_path))
    harness.manager.ensure(adoptable_spec(tmp_path))

    harness.manager.stop()

    assert "terminate" not in harness.events and "kill" not in harness.events
    assert harness.manager.status() == {"running": False}, "мы лишь отпустили ссылку"


def test_capacity_in_the_journal_comes_from_the_live_server(tmp_path, monkeypatch):
    """Цифры прогона — те, на чём реально ехал перевод, а не те, что в YAML.

    Иначе chrF с 5 слотов подписывался бы профилем на 3, а сравнение скоростей
    сравнивало бы команду, которой не было.
    """
    harness = ManagerHarness(
        monkeypatch,
        tmp_path,
        props=live_props(tmp_path, total_slots=5, default_generation_settings={"n_ctx": 8192}),
    )
    harness.manager.ensure(adoptable_spec(tmp_path))

    state = harness.manager.status()
    assert (state["ctx"], state["parallel"]) == (8192, 5)
    assert state["draft"] is None, "/props не сообщает спекуляцию — честнее «неизвестно», чем «нет»"
    harness.manager.stop()


def test_an_adopted_server_is_reused_by_the_next_task(tmp_path, monkeypatch):
    harness = ManagerHarness(monkeypatch, tmp_path, props=live_props(tmp_path))
    first = harness.manager.ensure(adoptable_spec(tmp_path))

    second = harness.manager.ensure(adoptable_spec(tmp_path))

    assert second is first and "start" not in harness.events
    assert harness.clock.sleeps == [], "переиспользование не ждёт порт заново"
    harness.manager.stop()


@pytest.mark.parametrize(
    "overrides, needle",
    [
        ({"model_alias": "gemma4-31b"}, "«gemma4-31b»"),
        ({"model_path": "F:/llama/models/other.gguf"}, "другой GGUF"),
        ({"total_slots": 2}, "слотов 2"),
        ({"total_slots": 0}, "не сообщает число слотов"),
        ({"default_generation_settings": {"n_ctx": 2048}}, "ctx на слот 2048"),
        ({"default_generation_settings": {}}, "ctx на слот неизвестно"),
        ({"model_alias": "", "model_path": ""}, "не сообщает, какая модель"),
    ],
)
def test_a_server_that_changes_the_translation_is_refused(tmp_path, monkeypatch, overrides, needle):
    harness = ManagerHarness(monkeypatch, tmp_path, props=live_props(tmp_path, **overrides))

    with pytest.raises(LlamaError) as excinfo:
        harness.manager.ensure(adoptable_spec(tmp_path))

    message = str(excinfo.value)
    assert needle in message, f"отказ обязан называть причину «{needle}»: {message}"
    assert "8081" in message and "llama-stop.cmd" in message, "в отказе — порт и как его освободить"
    assert harness.processes == [], "под чужим профилем второй процесс на порт не ставится"
    assert harness.manager.status() == {"running": False}


def test_a_foreign_chat_template_is_refused(tmp_path, monkeypatch):
    """Тот же GGUF, но встроенный шаблон: разбор `[[n]]` поехал бы по чужому формату."""
    harness = ManagerHarness(monkeypatch, tmp_path, props=live_props(tmp_path, chat_template="{{ old }}"))

    with pytest.raises(LlamaError) as excinfo:
        harness.manager.ensure(adoptable_spec(tmp_path))

    assert "chat-шаблон" in str(excinfo.value)


def test_an_unreadable_template_refuses_instead_of_crashing(tmp_path, monkeypatch):
    harness = ManagerHarness(monkeypatch, tmp_path, props=live_props(tmp_path))
    missing = str(tmp_path / "templates" / "absent.jinja")

    with pytest.raises(LlamaError) as excinfo:
        harness.manager.ensure(make_spec(tmp_path, template_file=missing))

    assert "absent.jinja" in str(excinfo.value), "причина — в unreadable, а не в молчаливом отказе"
    assert harness.processes == []


def test_forward_slashes_in_props_are_the_same_gguf(tmp_path, monkeypatch):
    """Сервер отдаёт путь в прямых слэшах, конфиг — в обратных: это одни весы."""
    harness = ManagerHarness(monkeypatch, tmp_path, props=live_props(tmp_path))
    spec = make_spec(
        tmp_path, file=str(tmp_path / "models" / GGUF_NAME), template_file=None
    )

    assert harness.manager.ensure(spec).adopted is True


def test_a_bigger_server_needs_no_template_match_when_the_profile_has_none(tmp_path, monkeypatch):
    """Профиль без `template` едет на встроенном шаблоне — сверять не с чем."""
    harness = ManagerHarness(monkeypatch, tmp_path, props=live_props(tmp_path, chat_template=""))
    assert harness.manager.ensure(make_spec(tmp_path)).adopted is True


def test_props_while_the_model_loads_are_waited_out_then_adopted(tmp_path, monkeypatch):
    """Идёт загрузка GGUF: `/props` отвечает ошибкой — это «подожди», а не «чужой порт»."""
    replies = [{"error": "model is loading"}, live_props(tmp_path)]
    harness = ManagerHarness(
        monkeypatch, tmp_path, health=("loading", "loading", "ok"), props=replies[0]
    )
    monkeypatch.setattr(
        srv, "_probe_props", lambda url: replies.pop(0) if len(replies) > 1 else replies[0]
    )

    handle = harness.manager.ensure(adoptable_spec(tmp_path))

    assert handle.adopted is True and harness.processes == []
    assert harness.clock.sleeps, "ожидание загрузки обязано засыпать, а не долбить порт"
    harness.manager.stop()


def test_a_silent_port_is_still_a_free_port(tmp_path, monkeypatch):
    """`/props` с ошибкой, а `/health` молчит: сервер умер, не успев загрузиться.

    Такой порт нельзя считать занятым отказом — своё же и поднимем.
    """
    harness = ManagerHarness(
        monkeypatch,
        tmp_path,
        health=("down", "loading", "ok"),
        props={"error": "model is loading"},
    )

    handle = harness.manager.ensure(adoptable_spec(tmp_path))

    assert handle.process is harness.processes[0] and handle.adopted is False


# --- освобождение порта под другую модель -------------------------------------


def test_release_for_stops_the_server_the_studio_started(tmp_path, monkeypatch):
    harness = ManagerHarness(monkeypatch, tmp_path, props=None)
    harness.manager.ensure(make_spec(tmp_path))

    assert harness.manager.release_for(make_spec(tmp_path)) == "stopped"

    assert "terminate" in harness.events
    assert harness.manager.status() == {"running": False}


def test_release_for_keeps_a_foreign_server_the_child_can_use(tmp_path, monkeypatch):
    harness = ManagerHarness(monkeypatch, tmp_path, props=live_props(tmp_path))
    harness.manager.ensure(adoptable_spec(tmp_path))

    assert harness.manager.release_for(adoptable_spec(tmp_path)) == "reusable"

    assert "terminate" not in harness.events
    assert harness.manager.status()["adopted"] is True, "сервер остаётся держаться на порту"


def test_release_for_frees_the_port_for_another_model(tmp_path, monkeypatch):
    """Этап памяти идёт gemma4-31b: оставленный 27B встал бы между студией и ребёнком."""
    harness = ManagerHarness(monkeypatch, tmp_path, props=live_props(tmp_path))
    harness.manager.ensure(adoptable_spec(tmp_path))
    killed: list = []
    monkeypatch.setattr(
        srv, "terminate_port_owner", lambda port, binary: killed.append((port, binary)) or True
    )
    other = make_spec(
        tmp_path, alias="gemma4-31b", file=touch(tmp_path / "models" / "gemma.gguf")
    )

    assert harness.manager.release_for(other) == "released"

    assert killed == [(8081, other.binary)], "остановка адресная — по PID держателя порта"
    assert harness.manager.status() == {"running": False}


def test_a_foreign_server_that_refuses_to_die_is_reported(tmp_path, monkeypatch):
    harness = ManagerHarness(monkeypatch, tmp_path, props=live_props(tmp_path))
    harness.manager.ensure(adoptable_spec(tmp_path))
    monkeypatch.setattr(srv, "terminate_port_owner", lambda port, binary: False)
    other = make_spec(
        tmp_path, alias="gemma4-31b", file=touch(tmp_path / "models" / "gemma.gguf")
    )

    with pytest.raises(LlamaError) as excinfo:
        harness.manager.release_for(other)

    assert "llama-stop.cmd" in str(excinfo.value)


def test_release_for_without_a_server_changes_nothing(tmp_path, monkeypatch):
    harness = ManagerHarness(monkeypatch, tmp_path)
    assert harness.manager.release_for(make_spec(tmp_path)) is None
    assert harness.events == []


def test_stop_does_not_kill_an_ordinary_server_of_its_own(tmp_path, monkeypatch):
    """force нужен только подхваченному процессу: свой и так уходит terminate'ом."""
    harness = ManagerHarness(monkeypatch, tmp_path, props=None)
    harness.manager.ensure(make_spec(tmp_path))
    killed: list = []
    monkeypatch.setattr(srv, "terminate_port_owner", lambda port, binary: killed.append(port) or True)

    harness.manager.stop(force=True)

    assert killed == [] and "terminate" in harness.events


# --- кто держит порт ----------------------------------------------------------


NETSTAT = "\n".join(
    [
        "Active Connections",
        "  Proto  Local Address          Foreign Address        State           PID",
        "  TCP    127.0.0.1:8081          0.0.0.0:0              LISTENING       9996",
        "  TCP    0.0.0.0:135             0.0.0.0:0              LISTENING       1111",
        "  TCP    127.0.0.1:8081          127.0.0.1:54321        ESTABLISHED     5555",
        "  TCP    127.0.0.1:8765          0.0.0.0:0              LISTENING       7777",
    ]
)


def install_shell(
    monkeypatch, netstat: str = "", images: dict[str, str] | None = None
) -> list[list[str]]:
    """netstat/tasklist/taskkill на подставке: живые PID-ы тесту не нужны.

    Имя образа отдаётся по PID из фильтра `tasklist /FI`, иначе сосед по порту
    выглядел бы тем же процессом, что и держатель.
    """
    calls: list[list[str]] = []

    def run(command, **kwargs):
        calls.append(list(command))
        if command[0] == "netstat":
            output = netstat
        elif command[0] == "tasklist":
            pid = command[command.index("/FI") + 1].split()[-1]
            image = (images or {}).get(pid, "")
            output = f"{image}  {pid}  Console  1  1 234 K" if image else "INFO: No tasks running\n"
        else:
            output = ""
        return subprocess.CompletedProcess(command, 0, output, "")

    monkeypatch.setattr(srv.subprocess, "run", run)
    return calls


@pytest.mark.skipif(os.name != "nt", reason="netstat и tasklist — инструменты Windows")
def test_port_owner_lookup_reads_the_listening_pid(monkeypatch):
    install_shell(monkeypatch, netstat=NETSTAT)
    assert srv._port_listeners(8081) == [9996], "только LISTENING и только запрошенный порт"


def test_quiet_run_survives_a_console_of_another_codepage():
    """Заголовок netstat — в кодовой странице консоли, а не в UTF-8.

    В UTF-8 режиме интерпретатора (`studio.cmd`, `-X utf8`) декодирование падает
    внутри reader-потока, `stdout` становится `None` и порт выглядит свободным:
    снятие порта молча не происходит, а это ровно та причина вчерашней блокировки.
    """
    script = (
        "import sys\n"
        "sys.stdout.buffer.write(b'\\x80\\x8f\\x9f\\r\\n'\n"
        "                        + b'  TCP   127.0.0.1:8081   0.0.0.0:0   LISTENING   9996\\r\\n')\n"
    )

    out = srv._run_quiet([sys.executable, "-X", "utf8", "-c", script])

    assert "LISTENING" in out and "9996" in out, "без замены байт вывод теряется целиком"


@pytest.mark.skipif(os.name != "nt", reason="netstat и tasklist — инструменты Windows")
def test_a_foreign_process_on_the_port_is_not_killed(monkeypatch):
    """Сосед по порту — не llama-server: убивать его пайплайн не вправе."""
    calls = install_shell(
        monkeypatch,
        netstat="  TCP    127.0.0.1:8081          0.0.0.0:0              LISTENING       9996",
        images={"9996": "chrome.exe"},
    )

    assert srv.terminate_port_owner(8081, "F:\\llama\\bin\\llama-server.exe") is False

    assert [call[0] for call in calls] == ["netstat", "tasklist"], "taskkill не вызывался вообще"


@pytest.mark.skipif(os.name != "nt", reason="netstat и tasklist — инструменты Windows")
def test_only_the_llama_process_holding_the_port_is_killed(monkeypatch):
    """По PID, а не `taskkill /IM`: сервер на другом порту для другой работы остаётся."""
    calls = install_shell(
        monkeypatch,
        netstat=(
            "  TCP    127.0.0.1:8081          0.0.0.0:0              LISTENING       9996\n"
            "  TCP    127.0.0.1:8081          0.0.0.0:0              LISTENING       5555"
        ),
        images={"9996": "llama-server.exe", "5555": "python.exe"},
    )
    monkeypatch.setattr(srv, "_probe_health", lambda url: "down")

    assert srv.terminate_port_owner(8081, "F:\\llama\\bin\\llama-server.exe") is True

    killed = [call for call in calls if call[0] == "taskkill"]
    assert killed == [["taskkill", "/F", "/PID", "9996"]], "5555 — не llama-server, его не трогаем"


@pytest.mark.skipif(os.name != "nt", reason="tasklist — инструмент Windows")
def test_only_a_process_named_after_the_binary_counts_as_llama(monkeypatch):
    binary = "F:\\llama\\bin\\llama-server.exe"

    install_shell(monkeypatch, images={"9996": "python.exe"})
    assert srv._is_llama_process(9996, binary) is False

    install_shell(monkeypatch, images={"9996": "llama-server.exe"})
    assert srv._is_llama_process(9996, binary) is True

    install_shell(monkeypatch, images={})
    assert srv._is_llama_process(9996, binary) is False, "пустой вывод — не llama-server"


# --- синглтон менеджера -------------------------------------------------------


def test_get_manager_is_a_process_wide_singleton(monkeypatch, tmp_path):
    monkeypatch.setattr(srv, "_manager", None)
    first = get_manager(log_path=str(tmp_path / "a" / LOG_NAME))
    second = get_manager(log_path=str(tmp_path / "b" / LOG_NAME))

    assert second is first, "второй менеджер породил бы второй сервер на том же порту"
    assert isinstance(first, ServerManager)


def test_get_manager_keeps_the_log_path_of_the_first_call(monkeypatch, tmp_path):
    monkeypatch.setattr(srv, "_manager", None)
    manager = get_manager(log_path=str(tmp_path / "a" / LOG_NAME))
    assert get_manager() is manager
    assert manager._log_path == str(tmp_path / "a" / LOG_NAME)
