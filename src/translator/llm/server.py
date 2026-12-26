"""Запуск и остановка llama-server: один процесс на профиль модели."""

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


class _Handle:
    def __init__(self, spec: ServerSpec, process: subprocess.Popen, log) -> None:
        self.spec = spec
        self.process = process
        self.log = log
        self.started_at = time.time()
        # Сервер мог быть поднят ранее — другой командой или другой книгой в очереди.
        self.reused = False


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
                and handle.process.poll() is None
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
            self._raise_if_port_busy(spec)
            return self._start_locked(spec)

    def _raise_if_port_busy(self, spec: ServerSpec) -> None:
        props = _probe_props(spec.url)
        if props is None:
            return
        loaded = str(props.get("model_alias") or Path(props.get("model_path") or "").name)
        raise LlamaError(
            f"На порту {spec.port} уже отвечает llama-server ({loaded or 'модель неизвестна'}). "
            f"Остановите тот процесс или поменяйте llama_port — вторая модель в 24 ГБ не влезет."
        )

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
            if handle.process.poll() is not None:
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

    def _stop_locked(self, handle: _Handle) -> None:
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
        deadline = time.monotonic() + RELEASE_TIMEOUT
        while time.monotonic() < deadline and _probe_health(handle.spec.url) != "down":
            time.sleep(0.2)

    def stop(self) -> None:
        with self._lock:
            if self._handle:
                self._stop_locked(self._handle)
                self._handle = None

    def status(self) -> dict:
        with self._lock:
            handle = self._handle
            if not handle:
                return {"running": False}
            return {
                "running": handle.process.poll() is None,
                "alias": handle.spec.alias,
                "file": handle.spec.file,
                "port": handle.spec.port,
                "ctx": handle.spec.ctx,
                "parallel": handle.spec.parallel,
                "draft": bool(handle.spec.draft),
                "reused": handle.reused,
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
