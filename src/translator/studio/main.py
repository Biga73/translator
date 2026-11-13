"""Desktop shell: local API + native window (pywebview, browser fallback)."""

from __future__ import annotations

import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser

HOST = "127.0.0.1"
PORT = 8765
URL = f"http://{HOST}:{PORT}"
STARTUP_TIMEOUT = 30.0


def _healthy() -> bool:
    try:
        with urllib.request.urlopen(f"{URL}/api/health", timeout=1) as response:
            return response.status == 200
    except (urllib.error.URLError, OSError, TimeoutError):
        return False


def _serve() -> None:
    import uvicorn

    from .server import app

    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")


def _wait(timeout: float = STARTUP_TIMEOUT) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if _healthy():
            return True
        time.sleep(0.1)
    return False


def main() -> None:
    if _healthy():
        print(f"Studio уже запущена: {URL}")
        _open_window()
        return

    error: list[BaseException] = []

    def run() -> None:
        try:
            _serve()
        except BaseException as exc:  # noqa: BLE001 - reported below
            error.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()

    if not _wait():
        print(f"Ошибка: сервер не запустился за {STARTUP_TIMEOUT:.0f} с ({URL}).", file=sys.stderr)
        if error:
            print(f"{type(error[0]).__name__}: {error[0]}", file=sys.stderr)
        print("Проверьте, свободен ли порт 8765.", file=sys.stderr)
        sys.exit(1)

    _open_window()


def _open_window() -> None:
    try:
        import webview
    except ImportError:
        print(f"pywebview не установлен — открываю браузер: {URL}")
        webbrowser.open(URL)
        try:
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            return
    webview.create_window(
        "Translator Studio",
        URL,
        width=1440,
        height=920,
        min_size=(1120, 720),
        background_color="#070A12",
    )
    webview.start()


if __name__ == "__main__":
    main()
