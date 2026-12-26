"""Отчёт об ошибке: собираем окружение и отдаём ссылку на GitHub issue.

Пользователь публичного репозитория не может отправить issue от имени владельца,
поэтому программа готовит не запрос к API, а ссылку `issues/new` с уже
заполненными полями шаблона: остаётся прочитать и нажать «Submit».
"""

from __future__ import annotations

import platform
import re
import subprocess
import sys
import urllib.parse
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


def _parse_version(text: str) -> str:
    """Из вывода `llama-server --version` берём номер сборки и коммит.

    Строка выглядит так: `version: 1.1.0-dev (build 12974, commit 72a780e6a)`.
    Проект фиксирует сборку llama.cpp, а не семвер обёртки, поэтому «build 12974»
    важнее, чем «1.1.0-dev»; коммит позволяет опознать тот же бинарник. Сборкой
    считаем целое число (иногда его пишут без слова build), семвер остаётся как есть.
    """
    for line in (text or "").splitlines():
        if "version" not in line.lower():
            continue
        build = (
            re.search(r"\bbuild[ _-]?(\d{3,})", line, re.IGNORECASE)
            or re.search(r"\bb(\d{3,})\b", line)
            or re.search(r":\s*(\d{3,})\b", line)
        )
        if build:
            number = f"b{build.group(1)}"
        else:
            numbers = re.findall(r"\d+(?:\.\d+)+", line)
            number = numbers[0] if numbers else ""
        commit = re.search(r"\b([0-9a-f]{7,40})\b", line)
        return f"{number}{f' ({commit.group(1)[:8]})' if commit else ''}" if number else ""
    return ""


def llama_version(binary: str = "") -> str:
    """Версия llama.cpp у бинарника сервера.

    Живой сервер не спрашиваем: отчёт обязан собираться офлайн и при занятом GPU,
    а `--version` печатает строку и выходит, не поднимая модель.
    """
    path = Path(binary) if binary else None
    if path is None or not path.is_file():
        return "не определён (бинарник не найден)"
    try:
        result = subprocess.run(
            [str(path), "--version"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=6,
            check=False,
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return "не определён"
    return _parse_version(f"{result.stdout or ''}\n{result.stderr or ''}") or "не определён"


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


def environment(cfg=None, *, model: str = "", url: str = "") -> dict[str, str]:
    """Окружение одной строкой на поле. cfg — объект Config или None."""
    server_url = url or getattr(cfg, "llama_url", "") or "http://127.0.0.1:8081"
    used_model = model or getattr(cfg, "model", "") or "не указана"
    binary = str(getattr(cfg, "llama_bin", "") or "")
    models = getattr(cfg, "models", None)
    profile = models.get(used_model) if isinstance(models, dict) else None
    profile = profile if isinstance(profile, dict) else {}
    # ctx и parallel берём из профиля: именно с ними сервер поднимется под эту модель.
    ctx = profile.get("ctx") or getattr(cfg, "num_ctx", None)
    parallel = profile.get("parallel") or getattr(cfg, "parallel", None)
    extra = [f"ctx {ctx}" if ctx else "", f"parallel {parallel}" if parallel else ""]
    if profile.get("file"):
        extra.append(Path(str(profile["file"])).name)
    model_line = ", ".join(part for part in extra if part)
    return {
        "translator": package_version(),
        "Python": f"{platform.python_version()} ({platform.architecture()[0]})",
        "ОС": os_line(),
        "Модель": f"{used_model}{f' ({model_line})' if model_line else ''}",
        # Инвариант 17: из пути к бинарнику в отчёт попадает только имя файла.
        "llama.cpp": f"{llama_version(binary)} на {server_url}",
        "Бинарник": Path(binary).name if binary else "llama_bin не задан",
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
# Сетевые пути без буквы диска: \\NAS\books\… — в сообщениях об ошибках бывают.
_UNC = re.compile(r"\\\\[^\\/\s\"'<>|]+(?:\\[^\\/\s\"'<>|]+)+")
_WINDOWS_PATH = re.compile(_DRIVE.pattern + r"[^\s\"'<>|]*")
# Путь с расширением: здесь пробелы законны («Chris Carter - I Am Death.epub»),
# матчинг до первого разделителя их бы потерял и оставил имя папки в тексте.
_EXTS = (
    r"(?:epub|docx|doc|odt|htm|html|xhtml|xml|json|jsonl|yaml|yml|sqlite|sqlite3|db|txt|md"
    r"|png|jpg|jpeg|gguf|exe|log|part|bin|dll|cmd|bat|safetensors|zip|7z)"
)
_PATH_WITH_EXT = re.compile(
    _DRIVE.pattern + r"[^\n\"'<>|:]*?\." + _EXTS,
    re.IGNORECASE,
)
_UNC_PATH_WITH_EXT = re.compile(
    r"\\\\[^\n\"'<>|:]*?\." + _EXTS,
    re.IGNORECASE,
)


def scrub_paths(text: str) -> str:
    """Из абсолютных путей оставляем только имя файла: в публичный issue не должен
    попасть диск, профиль пользователя и структура его папок. UNC и машинные
    расширения (.gguf, .exe) обрабатываются наравне с книгами."""
    if not text:
        return text

    def replace(match: re.Match[str]) -> str:
        raw = match.group(0).rstrip("\\/")
        tail = re.split(r"[\\/]", raw)[-1]
        return tail or raw

    text = _PATH_WITH_EXT.sub(replace, text)
    text = _UNC_PATH_WITH_EXT.sub(replace, text)
    text = _WINDOWS_PATH.sub(replace, text)
    return _UNC.sub(replace, text)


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
            {
                "labels": labels,
                # Заголовок — из текста ошибки, где бывают пути: вычистить до
                # урезания, иначе разрезанный пополам путь не опознается.
                "title": scrub_paths(title.strip())[:100] or "Ошибка в translator",
                "body": body_text,
            },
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
    # «Что произошло» тоже бывает длинным: кириллица в query дорожает втрое,
    # поэтому меряем не символами текста, а длиной уже закодированного URL.
    for size in (1000, 300, 100, 0):
        shrunk = head[:size] + "\n\n" + env_block
        url = build(shrunk)
        if len(url) <= URL_LIMIT:
            return url
    return build("")  # заголовок и метка всегда влезают: ссылка не обязана ломаться


def open_in_browser(url: str) -> bool:
    try:
        return bool(webbrowser.open(url))
    except Exception:  # noqa: BLE001 - браузер может быть не настроен
        return False


# Поля формы «Качество перевода»: id -> значение из URL query.
QUALITY_TEMPLATE = "translation-quality.yml"
QUALITY_LABELS = "translation-quality"
LOCATION_LINES = 25

# Строки журнала, которые несут фрагменты книги, в публичный отчёт не идут.
_LOG_BOOK_LINES = (
    # Примеры аудит-отчёта: «      исходник: …», «      перевод: …» — абзацы целиком.
    re.compile(r"^\s{4,}(?:исходник|перевод):\s"),
    # Замечания («  ! гл. 8, абзац 7: пропали числа: 1945»): формулировка
    # повторяет фрагмент книги — числа, пару термина, адрес ссылки.
    re.compile(r"^\s*[!~]?\s*гл\. \d+"),
    # Худшие совпадения глоссария: «термин → «перевод»: 1/2».
    re.compile(r"→\s*«[^»]+»:\s*\d+/\d+\s*$"),
)


def findings_list(findings: list[dict], limit: int = LOCATION_LINES) -> str:
    """Замечания аудита списком «гл. N, абзац M · тип».

    `detail` в ссылку не идёт: в формулировках живут фрагменты книги —
    пропавшие числа, пары «оригинал → перевод» терминов и адреса ссылок.
    Конкретику человек добавляет в форме сам, глядя на вкладку «Качество».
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
        rows.append(f"{where} · {kind}" if kind else where)
    if len(findings) > limit:
        rows.append(f"… и ещё {len(findings) - limit}")
    return "\n".join(rows)


def quality_url(*, book: str, model: str, stage: str, findings: str, title: str = "") -> str:
    """Ссылка на форму «Качество перевода». Фрагмент книги и «как правильно»
    остаются пустыми: их человек вставляет сам уже в браузере."""
    params = {
        "template": QUALITY_TEMPLATE,
        "labels": QUALITY_LABELS,
        "title": scrub_paths(title or f"Качество перевода: {Path(book).name}")[:100],
        "model": model[:100],
        "stage": stage,
        "audit": findings,
    }

    def build(audit_size: int, stage_size: int | None = None) -> str:
        trimmed = {key: str(value) for key, value in params.items()}
        trimmed["audit"] = findings[:audit_size]
        if stage_size is not None:
            # Сводка этапа тоже бывает длинной: урезаем её следом за списком,
            # меряя по закодированной длине URL, а не по символам текста.
            trimmed["stage"] = stage[:stage_size]
        return f"{ISSUE_URL}?{urllib.parse.urlencode({k: scrub_paths(v) for k, v in trimmed.items()})}"

    for audit_size, stage_size in (
        (len(findings), None),
        (2000, None),
        (800, None),
        (0, None),
        (0, 400),
        (0, 100),
    ):
        url = build(audit_size, stage_size)
        if len(url) <= URL_LIMIT:
            return url
    return build(0, 0)  # заголовок, метка и имя модели всегда влезают


def report_command(text: str) -> str:
    """Готовая команда, которую можно вставить в терминал после сообщения об ошибке."""
    quoted = '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return f"translator report --text {quoted}"


def last_log_lines(job_lines: list[dict]) -> str:
    """Хвост журнала для публичного отчёта: строки с фрагментами книги вырезаются.

    Замечания, примеры аудит-отчёта и совпадения глоссария печатались для
    локального экрана; в issue они не идут — конкретику человек добавляет сам
    после просмотра ссылки. Операционные строки (сервер, модель, этапы) остаются.
    """
    kept: list[str] = []
    for item in job_lines:
        line = str(item.get("t", ""))
        if any(pattern.search(line) for pattern in _LOG_BOOK_LINES):
            continue
        kept.append(line)
    return _tail(kept)


def python_line() -> str:
    return sys.version.split()[0]
