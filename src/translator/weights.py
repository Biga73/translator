"""Каталог весов и загрузка файлов, на которые ссылается конфиг.

Программа качает только то, что использует: GGUF профилей (`file` и `draft`) и
бинарник llama-server. Источник GGUF — репозиторий Hugging Face из ключа `source`
профиля (`draft_source` — для черновика), бинарник — релиз ggml-org/llama.cpp.

Один последовательный поток: Hugging Face отдаёт один запрос на полной скорости,
а `hf download` через Xet-путь на Windows падал до 0.8 МБ/с. Обрыв добирается
Range-заголовком из файла `.part`, поэтому ночной разрыв соединения не начинает
закачку 16 ГБ заново.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

from .config import Config, PROJECT_ROOT, resolve_path, used_models

HF_RESOLVE = "https://huggingface.co/{repo}/resolve/main/{name}"
GH_RELEASE = "https://github.com/ggml-org/llama.cpp/releases/download/{tag}/{asset}"

# У CUDA-сборки без префикса `cudart-` имя ассета закреплено за тегом, а
# `cudart-llama-bin-*` — движущийся файл последнего релиза: побайтовую
# воспроизводимость сборки b12974 даёт только первый вариант.
LLAMA_ASSETS = {
    "cuda-12.4": "llama-{tag}-bin-win-cuda-12.4-x64.zip",
    "cuda-13.5": "llama-{tag}-bin-win-cuda-13.5-x64.zip",
    "cudart-12.4": "cudart-llama-bin-win-cuda-12.4-x64.zip",
    "cudart-13.5": "cudart-llama-bin-win-cuda-13.5-x64.zip",
    "cpu": "llama-{tag}-bin-win-cpu-x64.zip",
    "vulkan": "llama-{tag}-bin-win-vulkan-x64.zip",
}

BIN_DIR = PROJECT_ROOT / "bin"
CHUNK = 1024 * 1024
USER_AGENT = "translator-weights/1.0"
PROGRESS_EVERY = 5.0


class WeightsError(RuntimeError):
    """Файл не скачан или не сошёлся по размеру."""


@dataclass
class WeightItem:
    name: str  # профиль или 'llama-server'
    kind: str  # 'gguf' | 'binary'
    url: str
    source: str  # репозиторий HF или имя ассета релиза
    target: Path  # итоговый файл: GGUF или llama-server.exe
    artifact: Path  # что лежит на диске во время закачки (тот же файл или .zip)
    current: Path | None  # путь из конфига
    section: str | None  # имя профиля в models, либо None для llama_bin
    field: str  # 'file' | 'draft' | 'llama_bin'
    size: int | None = None  # обещанный размер; None — берём из HEAD

    @property
    def exists(self) -> bool:
        return bool(self.current and self.current.is_file())

    @property
    def label(self) -> str:
        """Профиль и ключ в нём: у 27B два файла, и без ключа они неотличимы."""
        return self.name if self.section is None else f"{self.name}.{self.field}"


def _head_size(url: str) -> int | None:
    request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        linked = response.headers.get("X-Linked-Size")
        if linked:
            return int(linked)
        length = response.headers.get("Content-Length")
        return int(length) if length else None


def llama_variant() -> str:
    """CUDA-сборка, если на машине есть NVIDIA, иначе CPU."""
    try:
        done = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return "cpu"
    if done.returncode == 0 and done.stdout.strip():
        return "cuda-12.4"
    return "cpu"


def llama_asset(tag: str, variant: str) -> tuple[str, str]:
    if variant not in LLAMA_ASSETS:
        known = ", ".join(sorted(LLAMA_ASSETS))
        raise WeightsError(f"Неизвестный вариант '{variant}'. Доступны: {known}")
    asset = LLAMA_ASSETS[variant].format(tag=tag)
    return asset, GH_RELEASE.format(tag=tag, asset=asset)


def collect(
    cfg: Config,
    *,
    names: list[str] | None = None,
    dir_override: str | None = None,
    variant: str | None = None,
    every: bool = False,
) -> list[WeightItem]:
    """Что конфиг обещает: GGUF профилей и бинарник сервера.

    `names` сужает список (имя профиля или 'llama-server'), `every` — весь реестр, а не
    только то, без чего программа не работает, `dir_override` — папка выгрузки вместо
    `models_dir` из конфига, `variant` — сборка llama.cpp вместо подобранной по
    nvidia-smi. Без имён и без `every` качаются профили `model` и `glossary_model`:
    запасные профили реестра на машине пользователя могут не поместиться.
    """
    target_dir = resolve_path(dir_override or cfg.models_dir)
    if names:
        wanted = set(names)
    elif every:
        wanted = set(cfg.models or {})
    else:
        wanted = set(used_models(cfg))
    items: list[WeightItem] = []

    for name, profile in (cfg.models or {}).items():
        if name not in wanted:
            continue
        if not isinstance(profile, dict):
            continue
        for field in ("file", "draft"):
            raw = profile.get(field)
            source = profile.get("draft_source" if field == "draft" else "source")
            if not raw or not source:
                continue
            items.append(
                WeightItem(
                    name=name,
                    kind="gguf",
                    url=HF_RESOLVE.format(repo=source, name=Path(str(raw)).name),
                    source=str(source),
                    target=target_dir / Path(str(raw)).name,
                    artifact=target_dir / Path(str(raw)).name,
                    current=resolve_path(raw),
                    section=name,
                    field=field,
                )
            )

    if not names or "llama-server" in names:
        tag = str(cfg.llama_release)
        asset, url = llama_asset(tag, variant or llama_variant())
        items.append(
            WeightItem(
                name="llama-server",
                kind="binary",
                url=url,
                source=asset,
                target=BIN_DIR / "llama-server.exe",
                artifact=target_dir / asset,
                current=resolve_path(cfg.llama_bin),
                section=None,
                field="llama_bin",
            )
        )
    return items


def download(item: WeightItem, *, log_path: Path | None = None, quiet: bool = False) -> Path:
    """Скачать один файл одним потоком, с добором из `.part` и проверкой размера."""
    item.artifact.parent.mkdir(parents=True, exist_ok=True)
    part = Path(str(item.artifact) + ".part")
    try:
        expected = item.size if item.size is not None else _head_size(item.url)
    except urllib.error.HTTPError as exc:
        raise WeightsError(f"{item.label}: сервер не отдал размер файла — HTTP {exc.code}") from exc
    except urllib.error.URLError as exc:
        raise WeightsError(f"{item.label}: сеть недоступна — {exc.reason}") from exc

    start = part.stat().st_size if part.is_file() else 0
    if start and expected is not None and start > expected:
        part.unlink()
        start = 0

    headers = {"User-Agent": USER_AGENT}
    if start:
        headers["Range"] = f"bytes={start}-"
    request = urllib.request.Request(item.url, headers=headers)

    written = start
    started = time.monotonic()
    last_report = started
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            if start and response.status != 206:
                # Сервер проигнорировал Range: добор начался бы с середины файла.
                written = 0
                part.write_bytes(b"")
            with open(part, "ab") as sink:
                for block in _iter_blocks(response):
                    sink.write(block)
                    written += len(block)
                    now = time.monotonic()
                    if not quiet and now - last_report >= PROGRESS_EVERY:
                        last_report = now
                        _report(item, written, expected, now - started)
    except urllib.error.HTTPError as exc:
        raise WeightsError(f"{item.label}: сервер отдал HTTP {exc.code}") from exc
    except urllib.error.URLError as exc:
        raise WeightsError(f"{item.label}: сеть недоступна — {exc.reason}") from exc

    if expected is not None and written != expected:
        raise WeightsError(
            f"{item.label}: скачано {_human(written)} вместо обещанных {_human(expected)}; "
            f"недобранный файл оставлен — повторная команда добирает его"
        )

    digest = _sha256(part)
    os.replace(part, item.artifact)
    _log(
        log_path,
        f"{time.strftime('%Y-%m-%d %H:%M:%S')} {item.label} {item.url} {written} Б sha256={digest}",
    )
    return item.artifact


def unpack_binary(item: WeightItem) -> Path:
    """Разложить архив llama.cpp в bin/ и убрать сам архив."""
    if not item.artifact.is_file():
        raise WeightsError(f"{item.label}: архив не скачан — {item.artifact}")
    item.target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(item.artifact) as bundle:
        members = [m for m in bundle.namelist() if not m.endswith("/")]
        if not members:
            raise WeightsError(f"{item.label}: в архиве пусто")
        with tempfile.TemporaryDirectory() as scratch:
            bundle.extractall(scratch)
            payload = Path(scratch) / Path(members[0]).parts[0]
            if not payload.is_dir():
                payload = Path(scratch)
            exe = payload / "llama-server.exe"
            if not exe.is_file():
                found = sorted(payload.rglob("llama-server.exe"))
                if not found:
                    raise WeightsError(f"{item.label}: в архиве нет llama-server.exe")
                exe = found[0]
            # У релиза файлы лежат в своей папке, а конфиг ждёт бинарник прямо в bin/.
            for entry in exe.parent.iterdir():
                destination = item.target.parent / entry.name
                if destination.is_dir():
                    shutil.rmtree(destination, ignore_errors=True)
                elif destination.exists():
                    destination.unlink()
                shutil.move(str(entry), str(destination))
    if not item.target.is_file():
        raise WeightsError(f"{item.label}: распаковка не дала llama-server.exe")
    item.artifact.unlink(missing_ok=True)
    return item.target


def _iter_blocks(response):
    while True:
        block = response.read(CHUNK)
        if not block:
            return
        yield block


def _report(item: WeightItem, written: int, expected: int | None, elapsed: float) -> None:
    rate = written / elapsed / 1024 / 1024 if elapsed else 0.0
    if expected:
        percent = written * 100 // expected
        print(
            f"  {item.label}: {_human(written)} / {_human(expected)} ({percent}%) — {rate:.0f} МБ/с",
            flush=True,
        )
    else:
        print(f"  {item.label}: {_human(written)} — {rate:.0f} МБ/с", flush=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        while True:
            block = source.read(CHUNK)
            if not block:
                return digest.hexdigest()
            digest.update(block)


def _log(log_path: Path | None, line: str) -> None:
    if not log_path:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as sink:
        sink.write(line + "\n")


def _human(size: int) -> str:
    gib = size / 1024 ** 3
    if gib >= 1:
        return f"{gib:.2f} ГиБ"
    return f"{size / 1024 ** 2:.0f} МБ"


def rewrite_config(config_path: Path, item: WeightItem) -> str | None:
    """Прописать скачанный путь в конфиг, не трогая комментарии.

    Меняется только тогда, когда прежний путь не существует: машина с весами на
    другом диске остаётся нетронутой. Правка построчная, поэтому порядок ключей,
    отступы, перевода строк и комментарии остаются как были.
    """
    if item.current and item.current.is_file():
        return None
    value = _config_value(item.target)
    # newline="": без него universal newlines съел бы CRLF рабочего дерева Windows.
    with config_path.open("r", encoding="utf-8", newline="") as source:
        lines = source.readlines()
    pattern = re.compile(r"^(\s*)" + re.escape(item.field) + r":\s*([^\s#]+)")
    depth = -1
    inside = item.section is None
    for index, line in enumerate(lines):
        body = line.rstrip("\r\n")
        if item.section is not None:
            indent = len(body) - len(body.lstrip(" "))
            if not inside:
                header = re.match(r"^(\s+)" + re.escape(item.section) + r":\s*$", body)
                if header:
                    inside = True
                    depth = len(header.group(1))
                continue
            # Конец профиля: следующий ключ того же уровня или выше — уже другой.
            if body.strip() and indent <= depth:
                inside = False
                continue
        match = pattern.match(line)
        if not match:
            continue
        indent = match.group(1)
        ending = "\r\n" if line.endswith("\r\n") else ("\n" if line.endswith("\n") else "")
        lines[index] = f"{indent}{item.field}: {value}{ending}"
        # newline="" — иначе Windows перевёл бы уже готовые переводы строк дважды.
        config_path.write_text("".join(lines), encoding="utf-8", newline="")
        return f"{item.field}: {value}"
    raise WeightsError(f"{item.label}: в конфиге не нашлась строка '{item.field}'")


def _config_value(target: Path) -> str:
    try:
        relative = target.resolve().relative_to(PROJECT_ROOT)
    except ValueError:
        return str(target).replace("\\", "/")
    return relative.as_posix()
