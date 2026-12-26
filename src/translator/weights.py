"""Каталог весов и загрузка файлов, на которые ссылается конфиг.

Программа качает только то, что использует: GGUF профилей (`file` и `draft`) и
бинарник llama-server. Источник GGUF — репозиторий Hugging Face из ключа `source`
профиля (`draft_source` — для черновика), бинарник — релиз ggml-org/llama.cpp.

Один последовательный поток: Hugging Face отдаёт один запрос на полной скорости,
а `hf download` через Xet-путь на Windows падал до 0.8 МБ/с. Обрыв добирается
Range-заголовком из файла `.part`, поэтому ночной разрыв соединения не начинает
закачку 16 ГБ заново. Добор подтверждается версией файла (If-Range/ETag и
Content-Range), а скачанное — sha256 из ETag: смена файла на сервере при том же
размере не даёт склеить байты двух версий.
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
GGUF_MAGIC = b"GGUF"
MIN_ARTIFACT_BYTES = 1024


class WeightsError(RuntimeError):
    """Файл не скачан, не сошёлся по размеру или не узнал своё имя."""


def is_serveable(path: Path | None, kind: str) -> bool:
    """Файл похож на своё назначение: заголовок GGUF/MZ и не огрызок.

    Существования пути мало: пустышка или усечённая копия на месте файла
    считалась готовой, и закачка никогда не чинила её. Заголовок читается
    без разбора гигабайтов; настоящую целостность уже дал sha256 при закачке.
    """
    if not path or not path.is_file():
        return False
    try:
        with open(path, "rb") as probe:
            head = probe.read(4)
    except OSError:
        return False
    if kind == "gguf":
        return head == GGUF_MAGIC and path.stat().st_size >= MIN_ARTIFACT_BYTES
    return head[:2] == b"MZ" and path.stat().st_size >= MIN_ARTIFACT_BYTES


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
    def usable(self) -> bool:
        """Файл на месте и похож на своё назначение; пустышку надо перекачать."""
        return is_serveable(self.current, self.kind)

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


def _weight_subdir(source: str) -> str:
    """Папка источника внутри каталога выгрузки.

    Разные репозитории умеют называть файл одинаково (`model.gguf`): без папки
    второй закачанный вес перезаписал бы первый, и оба пути в конфиге сошлись
    бы в один файл. Имя источника переносит эту разницу в путь.
    """
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", source)
    return slug.strip("._-") or "weights"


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
    Явно запрошенное имя обязано существовать и иметь источник закачки: опечатка,
    молча выпавшая из списка, утаила бы настоящую цель.
    """
    target_dir = resolve_path(dir_override or cfg.models_dir)
    if names:
        known = set(cfg.models or {}) | {"llama-server"}
        unknown = sorted(set(names) - known)
        if unknown:
            raise WeightsError(
                f"Неизвестное имя: {', '.join(unknown)}. Доступны: {', '.join(sorted(known))}"
            )
        for name in names:
            profile = (cfg.models or {}).get(name)
            if not isinstance(profile, dict):
                continue
            if not profile.get("file"):
                raise WeightsError(f"models.{name}.file — не задан путь к GGUF")
            if not profile.get("source"):
                raise WeightsError(
                    f"models.{name}.source — не задан репозиторий Hugging Face"
                )
            if profile.get("draft") and not profile.get("draft_source"):
                raise WeightsError(
                    f"models.{name}.draft_source — не задан репозиторий для черновика"
                )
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
            file_name = Path(str(raw)).name
            landed = target_dir / _weight_subdir(str(source)) / file_name
            items.append(
                WeightItem(
                    name=name,
                    kind="gguf",
                    url=HF_RESOLVE.format(repo=source, name=file_name),
                    source=str(source),
                    target=landed,
                    artifact=landed,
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


def _etag_of(headers) -> str | None:
    """ETag ответа: HF дублирует его в X-ETag на редиректе, CDN — в ETag."""
    etag = headers.get("ETag") or headers.get("X-ETag")
    return etag.strip() or None if etag else None


def _sha256_etag(etag: str | None) -> str | None:
    """sha256 из ETag, когда сервер обещает именно его (GGUF на Hugging Face — LFS)."""
    if not etag:
        return None
    value = etag.strip().strip('"')
    if re.fullmatch(r"[0-9a-f]{64}", value, re.IGNORECASE):
        return value.lower()
    return None


def _sidecar(part: Path) -> Path:
    """Файл-пометка рядом с `.part`: с какой версии сервера эти байты."""
    return Path(str(part) + ".etag")


def _discard(part: Path) -> None:
    part.unlink(missing_ok=True)
    _sidecar(part).unlink(missing_ok=True)


def _head_etag(url: str) -> str | None:
    request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        return _etag_of(response.headers)


def _content_range_start(header: str | None) -> int | None:
    """Первая позиция из «bytes 4096-1048575/1048576»; None, если заголовка нет или он кривой."""
    if not header:
        return None
    match = re.match(r"bytes\s+(\d+)-", header.strip())
    return int(match.group(1)) if match else None


def download(item: WeightItem, *, log_path: Path | None = None, quiet: bool = False) -> Path:
    """Скачать один файл одним потоком, с добором из `.part` и проверкой подлинности.

    Добор подтверждается дважды: сервер обязан вернуть 206 с Content-Range ровно
    от запрошенного смещения и тем же ETag, что был у обрыва (If-Range). Смена
    версии при том же размере — не молчаливая склейка, а закачка заново. GGUF на
    Hugging Face отдают в ETag sha256 содержимого, и скачанное сверяется с ним
    до публикации. Полный неопубликованный `.part` публикуется только после такой
    сверки, иначе закачка начинается с нуля: дальнего Range сервер отвечает 416.
    """
    item.artifact.parent.mkdir(parents=True, exist_ok=True)
    part = Path(str(item.artifact) + ".part")
    etag_file = _sidecar(part)
    try:
        expected = item.size if item.size is not None else _head_size(item.url)
    except urllib.error.HTTPError as exc:
        raise WeightsError(f"{item.label}: сервер не отдал размер файла — HTTP {exc.code}") from exc
    except urllib.error.URLError as exc:
        raise WeightsError(f"{item.label}: сеть недоступна — {exc.reason}") from exc

    start = part.stat().st_size if part.is_file() else 0
    if start and expected is not None and start > expected:
        _discard(part)
        start = 0

    if start and expected is not None and start == expected:
        published = _adopt_complete_part(item, part, expected, log_path, quiet)
        if published is not None:
            return published
        _discard(part)
        start = 0

    resume = start
    saved_etag = None
    if etag_file.is_file():
        saved_etag = etag_file.read_text(encoding="utf-8").strip() or None

    headers = {"User-Agent": USER_AGENT}
    if resume:
        headers["Range"] = f"bytes={resume}-"
        if saved_etag:
            headers["If-Range"] = saved_etag
    request = urllib.request.Request(item.url, headers=headers)

    written = resume
    started = time.monotonic()
    last_report = started
    etag = None
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            etag = _etag_of(response.headers)
            if resume and response.status == 206:
                first = _content_range_start(response.headers.get("Content-Range"))
                if first != resume or (etag and saved_etag and etag != saved_etag):
                    # Диапазон или версия не те: добор рассохся бы — начинаем одним куском.
                    response.close()
                    _discard(part)
                    return download(item, log_path=log_path, quiet=quiet)
                if etag and not saved_etag:
                    etag_file.write_text(etag, encoding="utf-8")
            else:
                if resume:
                    # If-Range не совпал или сервер проигнорировал Range: тело — полный файл.
                    written = 0
                    part.write_bytes(b"")
                if etag:
                    # Пометка версии до первого байта на диск: обрыв посреди потока
                    # оставит part и пометку согласанными.
                    etag_file.write_text(etag, encoding="utf-8")
            with open(part, "ab") as sink:
                for block in _iter_blocks(response):
                    sink.write(block)
                    written += len(block)
                    now = time.monotonic()
                    if not quiet and now - last_report >= PROGRESS_EVERY:
                        last_report = now
                        _report(item, written, expected, now - started)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and start:
            # Range за концом файла: эту часть не добрать — качаем заново с нуля.
            _discard(part)
            return download(item, log_path=log_path, quiet=quiet)
        raise WeightsError(f"{item.label}: сервер отдал HTTP {exc.code}") from exc
    except urllib.error.URLError as exc:
        raise WeightsError(f"{item.label}: сеть недоступна — {exc.reason}") from exc

    if expected is not None and written != expected:
        raise WeightsError(
            f"{item.label}: скачано {_human(written)} вместо обещанных {_human(expected)}; "
            f"недобранный файл оставлен — повторная команда добирает его"
        )

    digest = _sha256(part)
    trusted = _sha256_etag(etag)
    if trusted and digest != trusted:
        _discard(part)
        raise WeightsError(
            f"{item.label}: sha256 не совпал с обещанным сервером; "
            f"часть удалена — повторная команда скачает файл заново"
        )
    os.replace(part, item.artifact)
    etag_file.unlink(missing_ok=True)
    _log(
        log_path,
        f"{time.strftime('%Y-%m-%d %H:%M:%S')} {item.label} {item.url} {written} Б sha256={digest}",
    )
    return item.artifact


def _adopt_complete_part(
    item: WeightItem, part: Path, expected: int, log_path: Path | None, quiet: bool
) -> Path | None:
    """Полный неопубликованный `.part`: опубликовать только после проверки подлинности.

    Прошлый прогон дописал все байты и умер до публикации. Верить байтам на диске
    нельзя (версия при том же размере могла смениться), а дальнего Range сервер
    отвечает 416: сверяем sha256 с обещанием сервера или начинаем закачку заново.
    """
    sidecar = _sidecar(part)
    saved = None
    if sidecar.is_file():
        saved = sidecar.read_text(encoding="utf-8").strip() or None
    try:
        remote = _head_etag(item.url)
    except (urllib.error.HTTPError, urllib.error.URLError):
        remote = None
    trusted = _sha256_etag(remote) or _sha256_etag(saved)
    if trusted is None:
        if not quiet:
            print(f"  {item.label}: .part долит, но сверить его нечем — качаю заново", flush=True)
        return None
    if _sha256(part) != trusted:
        if not quiet:
            print(f"  {item.label}: .part долит, но sha256 не сошёлся — качаю заново", flush=True)
        return None
    os.replace(part, item.artifact)
    sidecar.unlink(missing_ok=True)
    _log(
        log_path,
        f"{time.strftime('%Y-%m-%d %H:%M:%S')} {item.label} {item.url} {expected} Б sha256={trusted}",
    )
    return item.artifact


def _rollback(moved: list[tuple[Path, Path | None]]) -> bool:
    """Вернуть bin/ к прежнему виду. False — откат не дошёл до конца."""
    for destination, saved in reversed(moved):
        try:
            if saved is None:
                if destination.is_dir():
                    shutil.rmtree(destination)
                else:
                    destination.unlink(missing_ok=True)
                continue
            if destination.is_dir():
                shutil.rmtree(destination)
            os.replace(saved, destination)
        except OSError:
            return False
    return True


def unpack_binary(item: WeightItem) -> Path:
    """Разложить архив llama.cpp в bin/ и убрать сам архив.

    Установка поэтапная: архив распаковывается в соседнюю папку внутри bin/
    (тот же том — переименования вместо копирования), и только затем файлы
    переезжают на место, причём прежние предварительно уезжают в бэкап. Сбой на
    занятом DLL откатывает всё сделанное: bin/ остаётся целиком старым или
    целиком новым, без смешанного пакета. Архив удаляется только после
    успешной установки.
    """
    if not item.artifact.is_file():
        raise WeightsError(f"{item.label}: архив не скачан — {item.artifact}")
    item.target.parent.mkdir(parents=True, exist_ok=True)
    keep_backup = False
    with zipfile.ZipFile(item.artifact) as bundle:
        members = [m for m in bundle.namelist() if not m.endswith("/")]
        if not members:
            raise WeightsError(f"{item.label}: в архиве пусто")
        stage = Path(tempfile.mkdtemp(prefix=".install-", dir=item.target.parent))
        backup = Path(tempfile.mkdtemp(prefix=".backup-", dir=item.target.parent))
        try:
            bundle.extractall(stage)
            payload = stage / Path(members[0]).parts[0]
            if not payload.is_dir():
                payload = stage
            exe = payload / "llama-server.exe"
            if not exe.is_file():
                found = sorted(payload.rglob("llama-server.exe"))
                if not found:
                    raise WeightsError(f"{item.label}: в архиве нет llama-server.exe")
                exe = found[0]
            try:
                moved: list[tuple[Path, Path | None]] = []
                for entry in sorted(exe.parent.iterdir()):
                    destination = item.target.parent / entry.name
                    saved = None
                    if destination.exists() or destination.is_symlink():
                        saved = backup / entry.name
                        os.replace(destination, saved)
                    # Запись до рискованного переноса: сорвавшийся шаг обязан
                    # попасть в откат, иначе прежний файл остаётся в бэкапе.
                    moved.append((destination, saved))
                    os.replace(entry, destination)
            except OSError as exc:
                if not _rollback(moved):
                    keep_backup = True
                    raise WeightsError(
                        f"{item.label}: установка сорвалась ({exc}), откат не дошёл "
                        f"до конца — прежние файлы остались в {backup}"
                    ) from exc
                raise WeightsError(
                    f"{item.label}: пакет не заменён ({exc}); закройте llama-server "
                    f"и повторите команду — архив сохранён"
                ) from exc
            # У релиза файлы лежат в своей папке, а конфиг ждёт бинарник прямо в bin/.
            if not item.target.is_file():
                raise WeightsError(f"{item.label}: распаковка не дала llama-server.exe")
        finally:
            shutil.rmtree(stage, ignore_errors=True)
            if not keep_backup:
                shutil.rmtree(backup, ignore_errors=True)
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


def _yaml_scalar(value: str) -> str:
    """YAML-скаляр без лишних кавычек: в одинарных, только когда без них нельзя."""
    if (
        value
        and value == value.strip()
        and "#" not in value
        and ": " not in value
        and not value.startswith(("!", "&", "*", "?", "|", ">", "%", "@", "`", "'", '"', "[", "]", "{", "}", ","))
    ):
        return value
    return "'" + value.replace("'", "''") + "'"


def rewrite_config(config_path: Path, item: WeightItem) -> str | None:
    """Прописать скачанный путь в конфиг, не трогая комментарии.

    Меняется только тогда, когда прежний путь не существует: машина с весами на
    другом диске остаётся нетронутой. Правка построчная, поэтому порядок ключей,
    отступы, переводы строк и комментарии остаются как были — в том числе
    inline-комментарий переписываемой строки. Запись идёт в соседний временный
    файл, и готовый результат переименованием подменяет оригинал: обрыв или
    переполнение диска не оставляют усечённый конфиг.
    """
    if item.current and item.current.is_file():
        return None
    value = _config_value(item.target)
    # newline="": без него universal newlines съел бы CRLF рабочего дерева Windows.
    with config_path.open("r", encoding="utf-8", newline="") as source:
        lines = source.readlines()
    pattern = re.compile(r"^(\s*)" + re.escape(item.field) + r":\s*[^\s#]+(\s*#.*)?$")
    depth = -1
    inside = item.section is None
    replaced = False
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
        match = pattern.match(body)
        if not match:
            continue
        ending = "\r\n" if line.endswith("\r\n") else ("\n" if line.endswith("\n") else "")
        comment = (match.group(2) or "").rstrip("\r\n")
        lines[index] = f"{match.group(1)}{item.field}: {_yaml_scalar(value)}{comment}{ending}"
        replaced = True
        break
    if not replaced:
        raise WeightsError(f"{item.label}: в конфиге не нашлась строка '{item.field}'")
    tmp = config_path.with_name(config_path.name + ".weights.tmp")
    try:
        # newline="" — иначе Windows перевёл бы уже готовые переводы строк дважды.
        with tmp.open("w", encoding="utf-8", newline="") as sink:
            sink.write("".join(lines))
        os.replace(tmp, config_path)
    except OSError:
        tmp.unlink(missing_ok=True)
        raise
    return f"{item.field}: {value}"


def _config_value(target: Path) -> str:
    try:
        relative = target.resolve().relative_to(PROJECT_ROOT)
    except ValueError:
        return str(target).replace("\\", "/")
    return relative.as_posix()
