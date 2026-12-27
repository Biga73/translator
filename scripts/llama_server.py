"""Ручной запуск llama-server по профилю из configs/default.yaml — только для отладки.

Перевод поднимает сервер сам (`translator.llm.server.ServerManager`); этот скрипт
нужен, чтобы увидеть команду и вывод сервера вживую: влезает ли модель в VRAM,
подходит ли драфт, грузится ли chat-шаблон. Поднятый здесь сервер перевод считает
чужим, но не препятствием: под тот же профиль он работает с ним, не перечитывая
GGUF, а под другую модель просит освободить порт. Аргументы собирает сам проект
через `translator.config.server_spec`, поэтому пути к GGUF и режимы сервинга не
дублируются: конфиг остаётся единственным источником этих значений.

  python scripts\\llama_server.py [serve] [профиль]  :: поднять, вывод в этом окне
  python scripts\\llama_server.py print [профиль]    :: только напечатать команду
  python scripts\\llama_server.py stop               :: снять llama-server с порта

Без профиля берётся `model` из configs/default.yaml. Окно занято сервером,
Ctrl+C его останавливает.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from translator.config import load_config, server_spec  # noqa: E402
from translator.llm.client import LlamaClient, LlamaError  # noqa: E402

LOG_PATH = str(ROOT / "data" / "reports" / "llama-server.log")


def _resolve(cfg, name: str | None):
    """ServerSpec по имени профиля; при опечатке — список доступных профилей."""
    try:
        return server_spec(cfg, name)
    except ValueError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        profiles = ", ".join(sorted(cfg.models))
        print(f"Профили в configs/default.yaml: {profiles or 'реестр пуст'}", file=sys.stderr)
        return None


def _line(command: list[str]) -> str:
    return " ".join(f'"{part}"' if " " in part else part for part in command)


def _loaded(url: str) -> dict | None:
    """Что сейчас отвечает на порту, если там кто-то есть."""
    try:
        return LlamaClient(base_url=url).props()
    except LlamaError:
        return None


def serve(name: str | None, *, run: bool = True) -> int:
    cfg = load_config()
    spec = _resolve(cfg, name)
    if spec is None:
        return 2
    try:
        command = spec.command()
    except LlamaError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    slots = max(spec.parallel, 1)
    print(f"Профиль: {spec.alias}")
    print(
        f"  GGUF: {spec.file}\n"
        f"  контекст: {spec.ctx} на слот, слотов: {slots}, всего у сервера: {spec.ctx * slots}; "
        f"драфт: {spec.draft or 'нет'}; загрузка весов: {spec.load_mode}; KV: {spec.kv_type}"
    )
    print(f"  шаблон: {spec.template_file or 'встроенный в GGUF'}")
    print(f"\n{_line(command)}\n")
    if not run:
        print("Команда не запущена (режим print).")
        return 0
    busy = _loaded(spec.url)
    if busy:
        loaded = (
            busy.get("model_alias")
            or os.path.basename(str(busy.get("model_path") or ""))
            or "модель неизвестна"
        )
        print(f"Ошибка: на порту {spec.port} уже отвечает llama-server ({loaded}).", file=sys.stderr)
        print(
            "Перевод такой сервер подхватит, если совпадут профиль, веса, chat-шаблон и "
            "ёмкость; вторым процессом на порт этот скрипт не встаёт. Освободить порт: "
            "scripts\\llama-stop.cmd.",
            file=sys.stderr,
        )
        return 1
    print(f"Журнал пайплайна: {LOG_PATH}. Первые строки появятся не сразу: ", end="", flush=True)
    print(f"{os.path.getsize(spec.file) / 1024**3:.0f} ГиБ весов читаются с диска.")
    try:
        return subprocess.call(command)
    except OSError as exc:
        print(f"Ошибка: не удалось запустить {spec.binary}: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nСервер остановлен (Ctrl+C).")
        return 0


def stop() -> int:
    cfg = load_config()
    binary = os.path.basename(str(cfg.llama_bin)) or "llama-server.exe"
    was = _loaded(cfg.llama_url)
    result = subprocess.run(["taskkill", "/IM", binary, "/F"], capture_output=True, check=False)
    if result.returncode == 0:
        loaded = (was or {}).get("model_alias") or os.path.basename(
            str((was or {}).get("model_path") or "")
        )
        print(f"Снят процесс {binary}" + (f" (модель {loaded})" if loaded else "") + ".")
        return 0
    print(f"{binary} не запущен — останавливать нечего.")
    return 0


def main(argv: list[str]) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    if argv and argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    action = "serve"
    if argv and argv[0] in ("serve", "print", "stop"):
        action, argv = argv[0], argv[1:]
    name = argv[0] if argv else None
    if action == "stop":
        return stop()
    return serve(name, run=action == "serve")


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
