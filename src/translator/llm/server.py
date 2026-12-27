"""Запуск и остановка llama-server: один профиль на порту, свой или подхваченный."""

from __future__ import annotations

import atexit
import json
import os
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_PORT = 8081
# mlock читает весь GGUF при старте: 19 ГБ с диска плюс аллокация VRAM.
STARTUP_TIMEOUT = 600.0
STOP_TIMEOUT = 10.0
RELEASE_TIMEOUT = 2.0
# Порт молчит и до начала освобождения CUDA (процесс умер мгновенно), поэтому
# нижняя граница ожидания безусловна — иначе цикл нулевой, а OOM остаётся.
RELEASE_FLOOR = 1.0


class LlamaError(RuntimeError):
    pass


@dataclass
class ServerSpec:
    """Всё, что нужно, чтобы поднять сервер под одну модель."""

    binary: str
    file: str
    alias: str
    port: int = DEFAULT_PORT
    ctx: int = 4096
    parallel: int = 3
    draft: str | None = None
    draft_n_max: int = 3
    template_file: str | None = None
    kv_type: str = "q8_0"
    # mlock: веса читаются целиком при старте и не выгружаются. На mmap первый прогон
    # после простоя упирается в диск: предзаполнение шло по 104 ток/с вместо 900+.
    load_mode: str = "mlock"
    flash_attn: str = "on"
    gpu_layers: str = "all"
    startup_timeout: float = STARTUP_TIMEOUT
    extra_args: list[str] = field(default_factory=list)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def signature(self) -> tuple:
        return (
            self.binary,
            self.file,
            self.alias,
            self.port,
            self.ctx,
            self.parallel,
            self.draft,
            # Черновик без глубины спекуляции — тот же файл, но другой прогон:
            # иначе ensure переиспользует сервер со старым --spec-draft-n-max.
            self.draft_n_max,
            self.template_file,
            self.kv_type,
            self.load_mode,
            self.flash_attn,
            self.gpu_layers,
            tuple(self.extra_args),
        )

    def command(self) -> list[str]:
        if not os.path.isfile(self.binary):
            raise LlamaError(
                f"Не найден llama-server: {self.binary}. Укажите llama_bin в configs/default.yaml."
            )
        if not os.path.isfile(self.file):
            raise LlamaError(
                f"Не найден файл модели: {self.file}. Скачайте GGUF и проверьте профиль "
                f"models.{self.alias} в конфиге."
            )
        # -c — общий контекст сервера, слоты делят его поровну: 3 слота по 4096 = 12288.
        args = [
            self.binary,
            "--model",
            self.file,
            "--alias",
            self.alias,
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--ctx-size",
            str(self.ctx * max(self.parallel, 1)),
            "--parallel",
            str(self.parallel),
            "--n-gpu-layers",
            self.gpu_layers,
            "--flash-attn",
            self.flash_attn,
            "--cache-type-k",
            self.kv_type,
            "--cache-type-v",
            self.kv_type,
            "--no-webui",
            "--slots",
            "--load-mode",
            self.load_mode,
        ]
        if self.template_file:
            if not os.path.isfile(self.template_file):
                raise LlamaError(f"Не найден файл chat-шаблона: {self.template_file}")
            # --jinja обязан стоять до --chat-template-file: иначе сервер допускает только
            # встроенные шаблоны и наш отклоняет.
            args += ["--jinja", "--chat-template-file", self.template_file]
        if self.draft:
            if not os.path.isfile(self.draft):
                raise LlamaError(f"Не найден драфт для спекуляции: {self.draft}")
            args += ["--spec-draft-model", self.draft, "--spec-type", "draft-simple",
                     "--spec-draft-n-max", str(self.draft_n_max)]
        return args + list(self.extra_args)


@dataclass
class LiveServer:
    """Кто уже отвечает на порту — ровно то, что видно из `/props`."""

    alias: str
    file: str
    slots: int
    ctx: int
    template: str
    build: str


def _as_int(value) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _gguf_key(path: str) -> str:
    # llama-server отдаёт пути в прямых слэшах и не гарантирует ни регистра, ни
    # разделителя из конфига: сравниваем нормализованно, а не строкой.
    return os.path.normcase(path.replace("\\", "/")).rstrip("/")


def live_from_props(props: dict) -> LiveServer:
    gen = props.get("default_generation_settings") or {}
    return LiveServer(
        alias=str(props.get("model_alias") or ""),
        file=str(props.get("model_path") or ""),
        slots=_as_int(props.get("total_slots")),
        ctx=_as_int(gen.get("n_ctx")),
        template=str(props.get("chat_template") or ""),
        build=str(props.get("build_info") or ""),
    )


def adoption_problem(live: LiveServer, spec: ServerSpec) -> str | None:
    """Почему сервер, уже сидящий на порту, нельзя пустить под этот профиль; None — можно.

    Подхват оправдан только там, где перевод не заметит разницы: то же имя
    профиля (его носит каждый запрос), те же веса, тот же chat-шаблон и не меньшая
    ёмкость. Про KV-кэш, flash-attn и спекуляцию `/props` молчит, поэтому
    подхваченный сервер помечается в журнале — иначе chrF и tok/s сравнивались бы
    с прогоном, которого не было.
    """
    if live.alias and live.alias != spec.alias:
        return f"на порту модель «{live.alias}», а запрошен профиль «{spec.alias}»"
    if not live.alias and not live.file:
        return "сервер не сообщает, какая модель у него загружена"
    if live.file and _gguf_key(live.file) != _gguf_key(spec.file):
        return (
            f"на порту другой GGUF ({Path(live.file).name}), "
            f"а нужен {Path(spec.file).name}"
        )
    if spec.template_file:
        try:
            want = Path(spec.template_file).read_text(encoding="utf-8").strip()
        except OSError as exc:
            return f"не читается chat-шаблон профиля {spec.template_file}: {exc}"
        if want and live.template.strip() != want:
            return "chat-шаблон у живого сервера другой — перевод шёл бы по чужому формату"
    if live.slots <= 0:
        return "сервер не сообщает число слотов — поднимите его со --slots"
    if live.slots < max(spec.parallel, 1):
        return f"слотов {live.slots}, а профилю нужно {spec.parallel}"
    if live.ctx < spec.ctx:
        shown = live.ctx or "неизвестно"
        return f"ctx на слот {shown}, а профилю нужно {spec.ctx}"
    return None


class _Handle:
    def __init__(
        self, spec: ServerSpec, process: subprocess.Popen | None, log, *, adopted: bool = False
    ) -> None:
        self.spec = spec
        # None у подхваченного сервера: его поднял не мы, поэтому и останавливать
        # его молча не вправе.
        self.process = process
        self.log = log
        self.started_at = time.time()
        # Сервер мог быть поднят ранее — другой командой или другой книгой в очереди.
        self.reused = False
        self.adopted = adopted
        self.live: dict = {}


class ServerManager:
    """Держит не более одного процесса llama-server: две 24-гигабайтные модели не поместятся."""

    def __init__(self, log_path: str | None = None) -> None:
        self._lock = threading.Lock()
        self._handle: _Handle | None = None
        self._log_path = log_path

    def _open_log(self, spec: ServerSpec):
        if not self._log_path:
            return subprocess.DEVNULL
        parent = os.path.dirname(self._log_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        if os.path.exists(self._log_path):
            # Прошлая сессия сохраняется целиком: причина вчерашнего падения чаще
            # всего видна только в её журнале, а не в журнале нового запуска.
            os.replace(self._log_path, f"{self._log_path}.1")
        return open(self._log_path, "w", encoding="utf-8", errors="replace")

    def ensure(self, spec: ServerSpec) -> _Handle:
        with self._lock:
            handle = self._handle
            if (
                handle
                and handle.spec.signature == spec.signature
                and self._alive(handle)
            ):
                state = _probe_health(spec.url)
                if state == "ok":
                    handle.reused = True
                    return handle
                if state == "loading":
                    # Сервер под тем же профилем ещё греется: дождаться готовности
                    # честнее, чем отдать переводчику неготовый процесс.
                    self._wait_ready(handle)
                    handle.reused = True
                    return handle
                # Процесс жив по poll(), а порт молчит: верить ему нельзя —
                # зомби пересоздаётся, а не переиспользуется.
            if handle:
                self._stop_locked(handle)
                self._handle = None
            props = self._props_of_holder(spec)
            if props is not None:
                live = live_from_props(props)
                problem = adoption_problem(live, spec)
                if problem is None:
                    return self._adopt_locked(spec, live)
                raise LlamaError(self._busy_message(spec, live, problem))
            return self._start_locked(spec)

    @staticmethod
    def _alive(handle: _Handle) -> bool:
        """Подхваченный процесс нам не виден — живость решает только порт."""
        return handle.process is None or handle.process.poll() is None

    def _props_of_holder(self, spec: ServerSpec) -> dict | None:
        """`/props` того, кто держит порт, или None, если порт свободен.

        Пока чужая модель грузится, llama-server отвечает ошибкой и в `/health`, и
        в `/props`: без ожидания такой сервер выглядел бы «модель неизвестна», а
        отказ — просто занятым портом.
        """
        props = _probe_props(spec.url)
        if props is None or "error" not in props:
            return props
        if _probe_health(spec.url) == "down":
            return None
        if not self._wait_port(spec):
            return props
        return _probe_props(spec.url) or props

    def _wait_port(self, spec: ServerSpec) -> bool:
        deadline = time.monotonic() + spec.startup_timeout
        while time.monotonic() < deadline:
            if _probe_health(spec.url) == "ok":
                return True
            time.sleep(0.5)
        return False

    def _busy_message(self, spec: ServerSpec, live: LiveServer, problem: str) -> str:
        loaded = live.alias or Path(live.file).name or "модель неизвестна"
        return (
            f"На порту {spec.port} уже отвечает llama-server ({loaded}): {problem}. "
            f"Остановите тот процесс — scripts\\llama-stop.cmd — или поменяйте "
            f"llama_port: вторая модель в 24 ГБ не влезет."
        )

    def _adopt_locked(self, spec: ServerSpec, live: LiveServer) -> _Handle:
        handle = _Handle(spec, None, None, adopted=True)
        handle.reused = True
        handle.live = {
            "alias": live.alias or spec.alias,
            "slots": live.slots,
            "ctx": live.ctx,
            "build": live.build,
        }
        self._handle = handle
        return handle

    def release_for(self, spec: ServerSpec) -> str | None:
        """Освободить порт под другой профиль. Возвращает, что было на порту.

        Своё снимаем как всегда. Подхваченный сервер — не наш процесс: трогаем его
        только когда порт нужен другой модели и другого способа нет, иначе висит
        занятая VRAM, а дочерняя задача `translator` отказывается стартовать.
        """
        with self._lock:
            handle = self._handle
            if handle is None:
                return None
            if not handle.adopted:
                self._stop_locked(handle)
                self._handle = None
                return "stopped"
            props = _probe_props(spec.url)
            live = live_from_props(props) if props and "error" not in props else None
            if live is not None and adoption_problem(live, spec) is None:
                # Тот же сервер годится дочерней задаче: процесс чужой, трогать не надо.
                return "reusable"
            self._stop_locked(handle, force=True)
            self._handle = None
            return "released"

    def _start_locked(self, spec: ServerSpec) -> _Handle:
        command = spec.command()
        log = self._open_log(spec)
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        try:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
        except OSError as exc:
            if log is not subprocess.DEVNULL:
                log.close()
            raise LlamaError(f"Не удалось запустить {spec.binary}: {exc}") from exc
        handle = _Handle(spec, process, log)
        try:
            self._wait_ready(handle)
        except BaseException:
            self._stop_locked(handle)
            raise
        self._handle = handle
        return handle

    def _wait_ready(self, handle: _Handle) -> None:
        spec = handle.spec
        deadline = time.monotonic() + spec.startup_timeout
        last_state = "down"
        while time.monotonic() < deadline:
            if handle.process is not None and handle.process.poll() is not None:
                raise LlamaError(
                    f"llama-server завершился с кодом {handle.process.returncode} при запуске "
                    f"{os.path.basename(spec.file)}. Подробности в журнале: {self._log_path or 'не пишется'}"
                )
            last_state = _probe_health(spec.url)
            if last_state == "ok":
                return
            time.sleep(0.5)
        reason = "порт не отвечает" if last_state == "down" else "модель ещё грузится"
        raise LlamaError(
            f"llama-server не поднялся за {spec.startup_timeout:.0f} с "
            f"({os.path.basename(spec.file)}): {reason}. Проверьте свободную VRAM и путь к GGUF."
        )

    def _stop_locked(self, handle: _Handle, *, force: bool = False) -> None:
        if handle.process is None:
            # Подхваченный сервер поднял не мы: обычно просто отпускаем ссылку и
            # оставляем модель в VRAM. force — случай, когда порт нужен другой
            # модели и иначе перевод не продолжится вообще.
            if handle.adopted and force:
                if not terminate_port_owner(handle.spec.port, handle.spec.binary):
                    raise LlamaError(
                        f"На порту {handle.spec.port} висит чужой llama-server, который не "
                        f"удалось остановить. Снимите его: scripts\\llama-stop.cmd."
                    )
            return
        if handle.process.poll() is None:
            handle.process.terminate()
            try:
                handle.process.wait(timeout=STOP_TIMEOUT)
            except subprocess.TimeoutExpired:
                handle.process.kill()
                handle.process.wait(timeout=STOP_TIMEOUT)
        if handle.log not in (subprocess.DEVNULL, None):
            try:
                handle.log.close()
            except OSError:
                pass
        # CUDA освобождает память не в момент exit(): если сразу поднять следующий
        # процесс (переход 27B → 31B внутри одной книги), старт упрётся в OOM.
        # Порт может молчать и до начала освобождения (процесс умер мгновенно),
        # поэтому нижняя пауза безусловна — иначе цикл нулевой, а OOM остаётся.
        time.sleep(RELEASE_FLOOR)
        _wait_port_down(handle.spec.url)

    def stop(self, *, force: bool = False) -> None:
        with self._lock:
            if self._handle:
                self._stop_locked(self._handle, force=force)
                self._handle = None

    def status(self) -> dict:
        with self._lock:
            handle = self._handle
            if not handle:
                return {"running": False}
            live = handle.live
            return {
                "running": self._alive(handle),
                "alias": live.get("alias") or handle.spec.alias,
                "file": handle.spec.file,
                "port": handle.spec.port,
                # Если сервер был поднят не нами, ёмкость берём у него: журнал
                # обязан показывать, на чём реально ехал прогон, а не что значится
                # в конфиге.
                "ctx": live.get("ctx", handle.spec.ctx) if handle.adopted else handle.spec.ctx,
                "parallel": (
                    live.get("slots", handle.spec.parallel)
                    if handle.adopted
                    else handle.spec.parallel
                ),
                # Спекуляцию /props не отдаёт: про подхваченный сервер честнее
                # «неизвестно», чем правдивый на вид «нет».
                "draft": None if handle.adopted else bool(handle.spec.draft),
                "reused": handle.reused,
                "adopted": handle.adopted,
                "build": live.get("build", ""),
                "uptime": round(time.time() - handle.started_at),
            }


def _request_json(url: str, timeout: float) -> dict | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _probe_health(url: str) -> str:
    """'ok' — модель готова, 'loading' — сервер живой, 'down' — никто не слушает."""
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=3) as response:
            body = response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        if exc.code == 503:
            return "loading"
        return "down"
    except (urllib.error.URLError, TimeoutError, OSError):
        return "down"
    return "ok" if '"ok"' in body else "loading"


def _probe_props(url: str) -> dict | None:
    return _request_json(f"{url}/props", timeout=3)


def _wait_port_down(url: str) -> None:
    deadline = time.monotonic() + RELEASE_TIMEOUT
    while time.monotonic() < deadline and _probe_health(url) != "down":
        time.sleep(0.2)


def _run_quiet(command: list[str]) -> str:
    """Вывод консольной утилиты текстовым куском.

    `errors="replace"` обязателен: netstat и tasklist печатают локализованные
    заголовки в кодовой странице консоли, а интерпретатор в UTF-8 режиме
    (`studio.cmd`, `-X utf8`) на них падает внутри reader-потока — stdout становится
    None, порт кажется свободным, и снятие порта молча не происходит.
    """
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, errors="replace", timeout=10, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return result.stdout or ""


def _port_listeners(port: int) -> list[int]:
    """PID-ы, слушающие порт. Пусто — если инструмент не доступен (например, нет lsof)."""
    if os.name == "nt":
        pids: set[int] = set()
        for line in _run_quiet(["netstat", "-ano", "-p", "tcp"]).splitlines():
            bits = line.split()
            #   TCP    127.0.0.1:8081    0.0.0.0:0    LISTENING    9996
            if len(bits) < 5 or bits[0].upper() != "TCP" or bits[3].upper() != "LISTENING":
                continue
            host, _, shown = bits[1].rpartition(":")
            if host and shown == str(port):
                pid = _as_int(bits[4])
                if pid:
                    pids.add(pid)
        return sorted(pids)
    pids = {
        int(line)
        for line in _run_quiet(["lsof", "-ti", f"TCP:{port}", "-sTCP:LISTEN"]).split()
        if line.isdigit()
    }
    return sorted(pids)


def _is_llama_process(pid: int, binary: str) -> bool:
    """Убедиться, что порт держит именно llama-server, а не случайный сосед."""
    name = os.path.basename(binary).lower()
    if not name:
        return False
    if os.name == "nt":
        rows = _run_quiet(["tasklist", "/FI", f"PID eq {pid}", "/NH"]).lower()
    else:
        rows = _run_quiet(["ps", "-p", str(pid), "-o", "comm="]).lower()
    return name in rows or name.removesuffix(".exe") in rows


def terminate_port_owner(port: int, binary: str) -> bool:
    """Остановить процесс, держащий порт, — только если это llama-server.

    Нужно для чужого сервера, оставшегося от мёртвого процесса студии: порт один,
    и без освобождения дочерняя задача под другую модель не стартует. Убиваем по
    PID с проверяемым именем образа, а не `taskkill /IM`: иначе заденем сервер,
    поднятый для другой работы на другом порту.
    """
    killed = False
    for pid in _port_listeners(port):
        if not _is_llama_process(pid, binary):
            continue
        command = (
            ["taskkill", "/F", "/PID", str(pid)]
            if os.name == "nt"
            else ["kill", "-9", str(pid)]
        )
        _run_quiet(command)
        killed = True
    if killed:
        time.sleep(RELEASE_FLOOR)
        _wait_port_down(f"http://127.0.0.1:{port}")
    return killed


_manager: ServerManager | None = None
_manager_lock = threading.Lock()


def get_manager(log_path: str | None = None) -> ServerManager:
    """Один менеджер на процесс: студия и CLI не должны плодить серверы."""
    global _manager
    with _manager_lock:
        if _manager is None:
            _manager = ServerManager(log_path=log_path)
            atexit.register(_manager.stop)
        return _manager
