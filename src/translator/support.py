"""Отчёт об ошибке: собираем окружение и отдаём ссылку на GitHub issue.

Пользователь публичного репозитория не может отправить issue от имени владельца,
поэтому программа готовит не запрос к API, а ссылку `issues/new` с уже
заполненными полями шаблона: остаётся прочитать и нажать «Submit».
"""

from __future__ import annotations

import json
import platform
import re
import subprocess
import sys
import urllib.parse
import urllib.request
import webbrowser
from importlib import metadata
from pathlib import Path

REPO = "Biga73/translator"
ISSUE_URL = f"https://github.com/{REPO}/issues/new"

# GitHub принимает длинные query, но браузеры обрезают URL примерно на 8 КБ,
# а половина уходит на %-экранирование кириллицы.
URL_LIMIT = 6000
DETAIL_LINES = 15


def package_version() -> str:
    try:
        return metadata.version("translator")
    except metadata.PackageNotFoundError:
        return "не определена"


def gpu_line() -> str:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=4,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "не определена (nvidia-smi не найден)"
    line = (result.stdout or "").strip().splitlines()
    if result.returncode != 0 or not line:
        return "не определена"
    parts = [part.strip() for part in line[0].split(",")]
    if len(parts) < 3:
        return line[0]
    return f"{parts[0]}, свободно {parts[2]} из {parts[1]} MiB"


def ollama_version(ollama_url: str) -> str:
    try:
        request = urllib.request.Request(ollama_url.rstrip("/") + "/api/version")
        with urllib.request.urlopen(request, timeout=2) as response:
            return str(json.load(response).get("version") or "не определена")
    except Exception:  # noqa: BLE001 - отчёт не должен падать из-за недоступной службы
        return "не отвечает"


def windows_build() -> int:
    """Номер сборки Windows: platform.release() на «одиннадцатой» по-прежнему даёт «10»."""
    try:
        info = getattr(sys, "getwindowsversion", lambda: None)()
        build = int(getattr(info, "build", 0) or 0)
    except (OSError, ValueError, TypeError):
        build = 0
    if not build:
        tail = (platform.version() or "").rsplit(".", 1)[-1]
        build = int(tail) if tail.isdigit() else 0
    return build


def os_line() -> str:
    system = platform.system() or "?"
    release = platform.release() or "?"
    if system != "Windows":
        return f"{system} {release}"
    build = windows_build()
    name = "Windows 11" if build >= 22000 else f"Windows {release}"
    return f"{name} (сборка {build})" if build else name


def environment(cfg=None, *, model: str = "", ollama: str = "") -> dict[str, str]:
    """Окружение одной строкой на поле. cfg — объект Config или None."""
    ollama_url = ollama or getattr(cfg, "ollama_url", "") or "http://127.0.0.1:11434"
    used_model = model or getattr(cfg, "model", "") or "не указана"
    ctx = getattr(cfg, "num_ctx", None)
    parallel = getattr(cfg, "parallel", None)
    extra = [f"num_ctx {ctx}" if ctx else "", f"parallel {parallel}" if parallel else ""]
    model_line = ", ".join(part for part in extra if part)
    return {
        "translator": package_version(),
        "Python": f"{platform.python_version()} ({platform.architecture()[0]})",
        "ОС": os_line(),
        "Модель": f"{used_model}{f' ({model_line})' if model_line else ''}",
        "Ollama": f"{ollama_version(ollama_url)} на {ollama_url}",
        "Видеокарта": gpu_line(),
    }


def _fence(text: str) -> str:
    """Блок кода, который не ломается на ``` внутри текста ошибки."""
    body = (text or "").strip()
    marker = "```"
    while marker in body:
        marker += "`"
    return f"{marker}\n{body}\n{marker}" if body else "—"


def _tail(lines: list[str], limit: int = DETAIL_LINES) -> str:
    kept = [line for line in lines if line.strip()][-limit:]
    return "\n".join(kept)


# Буква диска не должна быть последней буквой слова: иначе «http://» выглядит как путь.
_DRIVE = re.compile(r"(?<![A-Za-z0-9\\/:.])[A-Za-z]:[\\/]")
_WINDOWS_PATH = re.compile(_DRIVE.pattern + r"[^\s\"'<>|]*")
# Путь с расширением: здесь пробелы законны («Chris Carter - I Am Death.epub»),
# матчинг до первого разделителя их бы потерял и оставил имя папки в тексте.
_PATH_WITH_EXT = re.compile(
    _DRIVE.pattern
    + r"[^\n\"'<>|:]*?\."
    + r"(?:epub|docx|doc|odt|htm|html|xhtml|xml|json|jsonl|yaml|yml|sqlite|sqlite3|db|txt|md|png|jpg|jpeg)",
    re.IGNORECASE,
)


def scrub_paths(text: str) -> str:
    """Из абсолютных путей оставляем только имя файла: в публичный issue не должен
    попасть диск, профиль пользователя и структура его папок."""
    if not text:
        return text

    def replace(match: re.Match[str]) -> str:
        raw = match.group(0).rstrip("\\/")
        tail = re.split(r"[\\/]", raw)[-1]
        return tail or raw

    return _WINDOWS_PATH.sub(replace, _PATH_WITH_EXT.sub(replace, text))


def issue_body(
    *,
    command: str,
    error: str,
    detail: str = "",
    env: dict[str, str],
    book: str = "",
    what: str = "",
) -> str:
    """Тело issue по полям шаблона bug-report. Имя файла книги — без пути."""
    rows = "\n".join(f"| {key} | {scrub_paths(value)} |" for key, value in env.items())
    parts = [
        f"**Что произошло**\n\n{scrub_paths(what.strip() or error.strip()) or '—'}",
        f"**Команда целиком**\n\n{_fence(scrub_paths(command))}",
        f"**Вывод программы**\n\n{_fence(scrub_paths(detail or error))}",
        f"**Окружение**\n\n| | |\n|---|---|\n{rows}",
    ]
    if book:
        parts.append(f"**Книга**\n\n{Path(book).name}")
    parts.append(
        "<sub>Собрано `translator report`. Путь к файлам вырезан, "
        "текст книги не прикладывается.</sub>"
    )
    return "\n\n".join(parts)


def issue_url(*, title: str, body: str, labels: str = "bug") -> str:
    def build(body_text: str) -> str:
        query = urllib.parse.urlencode(
            {"labels": labels, "title": title.strip()[:100] or "Ошибка в translator",
             "body": body_text},
        )
        return f"{ISSUE_URL}?{query}"

    url = build(body)
    if len(url) <= URL_LIMIT:
        return url
    # Урезаем сначала детали, потом всё, кроме заголовка и окружения.
    head, marker, tail = body.partition("**Вывод программы**")
    detail, _, env = tail.partition("**Окружение**")
    env_block = "**Окружение**" + env
    for size in (1500, 600, 0):
        shrunk = head + marker + detail[:size] + "\n\n" + env_block
        if shrunk.count("```") % 2:  # обрезка попала внутрь блока кода
            shrunk = shrunk.replace(env_block, "```\n\n" + env_block, 1)
        url = build(shrunk)
        if len(url) <= URL_LIMIT:
            return url
    return build((head + marker)[:2000])


def open_in_browser(url: str) -> bool:
    try:
        return bool(webbrowser.open(url))
    except Exception:  # noqa: BLE001 - браузер может быть не настроен
        return False


# Поля формы «Качество перевода»: id -> значение из URL query.
QUALITY_TEMPLATE = "translation-quality.yml"
QUALITY_LABELS = "translation-quality"
LOCATION_LINES = 25
DETAIL_CHARS = 160


def findings_list(findings: list[dict], limit: int = LOCATION_LINES) -> str:
    """Замечания аудита списком «гл. N, абзац M · тип: формулировка».

    Поля `source`/`target` — это абзацы книги, в отчёт они не берутся.
    """
    rows: list[str] = []
    for item in findings[:limit]:
        try:
            chapter = int(item.get("chapter", 0)) + 1
            block = int(item.get("block", -1))
        except (TypeError, ValueError):
            continue
        where = f"гл. {chapter}" if block < 0 else f"гл. {chapter}, абзац {block + 1}"
        kind = str(item.get("kind") or "").strip()
        detail = " ".join(str(item.get("detail") or "").split())[:DETAIL_CHARS]
        head = f"{where} · {kind}" if kind else where
        rows.append(f"{head}: {detail}" if detail else head)
    if len(findings) > limit:
        rows.append(f"… и ещё {len(findings) - limit}")
    return "\n".join(rows)


def quality_url(*, book: str, model: str, stage: str, findings: str, title: str = "") -> str:
    """Ссылка на форму «Качество перевода». Фрагмент книги и «как правильно»
    остаются пустыми: их человек вставляет сам уже в браузере."""
    params = {
        "template": QUALITY_TEMPLATE,
        "labels": QUALITY_LABELS,
        "title": (title or f"Качество перевода: {Path(book).name}")[:100],
        "model": model,
        "stage": stage,
        "audit": findings,
    }

    def build(size: int) -> str:
        trimmed = {key: str(value) for key, value in params.items()}
        trimmed["audit"] = findings[:size]
        return f"{ISSUE_URL}?{urllib.parse.urlencode({k: scrub_paths(v) for k, v in trimmed.items()})}"

    for size in (len(findings), 2000, 800, 0):
        url = build(size)
        if len(url) <= URL_LIMIT:
            return url
    return build(0)


def report_command(text: str) -> str:
    """Готовая команда, которую можно вставить в терминал после сообщения об ошибке."""
    quoted = '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return f"translator report --text {quoted}"


def last_log_lines(job_lines: list[dict]) -> str:
    return _tail([str(item.get("t", "")) for item in job_lines])


def python_line() -> str:
    return sys.version.split()[0]
