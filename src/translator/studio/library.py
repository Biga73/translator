"""Library of source books and their local artifacts.

The Studio never owns a database: the library is a view over the files the
CLI already produces — sources in ``data/input``, outputs in ``data/output``,
audit reports in ``data/audit`` and run journals in ``data/reports``. Deleting
an artifact in the Studio therefore stays honest: the file is the state.
``testbooks/`` deliberately stays out of the library: those are evaluation
references, not books to translate.
"""

from __future__ import annotations

import hashlib
import os
import posixpath
import re
import shutil
import threading
import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable
from urllib.parse import unquote, urlsplit

import yaml
from bs4 import XMLParsedAsHTMLWarning
from ebooklib import ITEM_COVER, ITEM_DOCUMENT, ITEM_IMAGE, epub

from ..config import PROJECT_ROOT, load_config, resolve_path
from ..documents.loader import is_supported, load_document, output_suffix, read_metadata
from ..glossary.loader import default_glossary_path
from ..memory.analyzer import memory_file, source_matches
from ..quality.runlog import (
    artifact_key,
    file_sha256,
    load_json,
    log_file,
    read_audit_report,
    read_run_log,
    record_file,
)
from ..tm.store import TranslationMemory

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

DATA = PROJECT_ROOT / "data"
STUDIO_DIR = DATA / "studio"
COVERS_DIR = STUDIO_DIR / "covers"

# Артефакты книги (память, аудит, журналы) читаются на каждый запрос. Разбор
# YAML на 28 книгах занимал почти всё время сканирования, поэтому держим
# разобранные файлы в памяти, пока не изменились mtime и размер.
_json_cache: dict[str, tuple[tuple[int, int], Any]] = {}
_yaml_cache: dict[str, tuple[tuple[int, int], dict[str, Any] | None]] = {}
_jsonl_cache: dict[str, tuple[tuple[int, int], list[dict[str, Any]]]] = {}
_index_cache: tuple[float, list["BookEntry"]] | None = None
_index_lock = threading.Lock()
INDEX_TTL = 1.5
_YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


def _stamp(path: Path) -> tuple[int, int] | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return (stat.st_mtime_ns, stat.st_size)


def _cached(
    path: Path,
    cache: dict[str, tuple[tuple[int, int], Any]],
    read: Callable[[Path], Any],
) -> Any:
    stamp = _stamp(path)
    key = str(path)
    if stamp is None:
        cache.pop(key, None)
        return None
    cached = cache.get(key)
    if cached is not None and cached[0] == stamp:
        return cached[1]
    value = read(path)
    cache[key] = (stamp, value)
    return value


def _json(path: Path) -> dict[str, Any] | None:
    return _cached(path, _json_cache, load_json)


def _yaml(path: Path) -> dict[str, Any] | None:
    def read(candidate: Path) -> dict[str, Any] | None:
        try:
            data = yaml.load(candidate.read_text(encoding="utf-8"), Loader=_YAML_LOADER) or {}
        except (OSError, yaml.YAMLError):
            return None
        return data if isinstance(data, dict) else None

    return _cached(path, _yaml_cache, read)


def book_id(path: str | Path) -> str:
    resolved = str(Path(path).resolve()).lower()
    return hashlib.sha1(resolved.encode("utf-8")).hexdigest()[:12]


@dataclass
class BookEntry:
    id: str
    path: str
    title: str
    author: str
    size: int
    target_lang: str
    source_lang: str = "en"
    mtime: float = 0.0
    output: str | None = None
    output_size: int = 0
    output_time: float | None = None
    audit: dict[str, Any] | None = None
    run: dict[str, Any] | None = None
    memory: dict[str, Any] | None = None
    fixes: list[dict[str, Any]] = field(default_factory=list)
    status: str = "new"
    chapters: int | None = None
    blocks: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "path": self.path,
            "title": self.title,
            "author": self.author,
            "size": self.size,
            "source_lang": self.source_lang,
            "target_lang": self.target_lang,
            "output": self.output,
            "output_size": self.output_size,
            "output_time": self.output_time,
            "audit": self.audit,
            "run": self.run,
            "memory": self.memory,
            "fixes": self.fixes,
            "status": self.status,
            "chapters": self.chapters,
            "blocks": self.blocks,
            # Версия обложки в URL: без неё браузер сутки отдаёт старую картинку
            # после того, как книгу заменили тем же файлом.
            "cover_tag": cover_tag(self),
        }


# ------------------------------------------------------------------ scanning
INPUT_DIR = DATA / "input"


def _iter_sources():
    if not INPUT_DIR.is_dir():
        return
    for path in sorted(INPUT_DIR.iterdir()):
        if path.is_file() and is_supported(path):
            yield path


_meta_cache: dict[str, tuple[int, int, tuple[str, str]]] = {}


def _metadata(path: Path) -> tuple[str, str]:
    key = str(path.resolve()).lower()
    stamp = _stamp(path)
    if stamp is None:
        return path.stem, ""
    cached = _meta_cache.get(key)
    if cached and cached[:2] == stamp:
        return cached[2]
    try:
        title, author = read_metadata(path)
    except Exception:
        try:
            document = load_document(path)
            title = document.metadata("title").strip()
            author = document.metadata("creator").strip()
        except Exception:
            return path.stem, ""
    if len(title.strip()) < 4:
        # Some retail EPUBs carry a series marker in DC:title (e.g. "D").
        # The file name is then a far better label for the library.
        title = path.stem
        if author and title.lower().startswith(author.lower() + " - "):
            title = title[len(author) + 3 :]
        title = re.sub(r"\s*\((?:retail|retail edition|ebook|calibre)\)\s*$", "", title, flags=re.I)
        title = re.sub(r"^[A-Za-z]{1,3}\s*-\s+(?=[A-ZА-ЯЁ])", "", title)
        title = title.strip() or path.stem
    result = (title or path.stem, author)
    _meta_cache[key] = (*stamp, result)
    return result


def _output_for(
    path: Path, lang: str, run: dict[str, Any] | None = None, audit: dict[str, Any] | None = None
) -> Path | None:
    """The output the CLI would produce, wherever it already exists.

    Пути берутся из журналов, которые `read_run_log`/`read_audit_report`
    проверили по полю `source`, — значит, это перевод именно этой книги. В
    `data/output` файл кладётся по имени исходника, поэтому без журнала на него
    указывать нельзя: одноимённая книга иначе чужой перевод своей считает.
    Рядом с исходником выход лежит только если его положили явно (`--out`), и
    это тот же файл, спорить не с чем.
    """
    stem = path.stem
    suffix = output_suffix(path)
    run = run or {}
    audit = audit or {}
    candidates: list[Path] = [path.with_name(f"{stem}.{lang}{suffix}")]
    if run.get("output"):
        candidates.append(Path(run["output"]))
    if audit.get("output"):
        candidates.append(Path(audit["output"]))
    if run or audit:
        candidates.append(DATA / "output" / f"{stem}.{lang}{suffix}")
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _audit_summary(path: Path, lang: str) -> dict[str, Any] | None:
    report = read_audit_report(path, lang, DATA / "audit", suffix=".json")
    if not report:
        return None
    findings = report.get("findings") or []
    return {
        "output": report.get("output"),
        "errors": report.get("errors", sum(1 for f in findings if f.get("severity") == "error")),
        "warnings": report.get(
            "warnings", sum(1 for f in findings if f.get("severity") == "warning")
        ),
        "checked_blocks": report.get("checked_blocks", 0),
        "source_blocks": report.get("source_blocks", 0),
        "output_blocks": report.get("output_blocks", 0),
        "source_chapters": report.get("source_chapters", 0),
        "glossary_coverage": report.get("glossary_coverage", 1.0),
        "time": _mtime_iso(record_file(path, lang, DATA / "audit", suffix=".json")),
    }


def _run_summary(path: Path, lang: str) -> dict[str, Any] | None:
    run = read_run_log(path, lang)
    if not run:
        return None
    return {
        "output": run.get("output"),
        "model": run.get("model"),
        "think": run.get("think"),
        "target_lang": run.get("target_lang"),
        "source_lang": run.get("source_lang"),
        "started": run.get("started"),
        "finished": run.get("finished"),
        "stats": run.get("stats") or {},
        "limit_chapters": run.get("limit_chapters"),
        "cancelled": run.get("cancelled", False),
    }


def _edited_after_build(memory_path: Path, created_at: Any) -> bool:
    try:
        created = datetime.strptime(str(created_at), "%Y-%m-%d %H:%M:%S").timestamp()
        return memory_path.stat().st_mtime > created + 2
    except (OSError, ValueError, TypeError):
        return False


def _memory_summary(path: Path, target_lang: str = "ru") -> dict[str, Any] | None:
    memory_path = memory_file(path, target_lang)
    if not memory_path.exists():
        return None
    data = _yaml(memory_path)
    if data is None:
        return None
    if not source_matches(str(data.get("source") or ""), path):
        # Память собрана по одноимённому файлу другой книги: карточка не должна
        # показывать её как память этой книги.
        return None
    characters = data.get("characters") or []
    terms = data.get("terms") or []
    return {
        "path": str(memory_path),
        "characters": len(characters),
        "terms": len(terms),
        "style": len(data.get("style") or []),
        "dialogue": len(data.get("dialogue") or []),
        "created_at": data.get("created_at"),
        "model": data.get("model"),
        "sha256": data.get("sha256"),
        "file_time": _mtime_iso(memory_path),
        "edited": _edited_after_build(memory_path, data.get("created_at")),
    }


def _fixes(path: Path, lang: str) -> list[dict[str, Any]]:
    log = log_file(path, lang, "fixes")
    if log is None:
        return []

    def read(candidate: Path) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        try:
            for line in candidate.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                import json

                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        except OSError:
            return []
        return records

    records = _cached(log, _jsonl_cache, read) or []
    return records[-10:]


def _mtime_iso(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        from datetime import datetime

        return datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds")
    except OSError:
        return None


def _epoch(value: Any) -> float | None:
    """ISO-время журнала прогона как timestamp: сравнить со свежестью исходника."""
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value)).timestamp()
    except ValueError:
        return None


# Файл исходника тронули спустя секунду после записи журнала — это не правка книги:
# `finished` пишется с точностью до секунды, а перевод может кончиться раньше mtime.
_STALE_TOLERANCE = 2.0


def status_of(entry: BookEntry) -> str:
    """Готова ли книга — по журналу прогона, а не по тому, что файл выхода есть.

    Прогон с `--limit-chapters` или остановленный посреди книги даёт готовый EPUB
    только на часть глав; перевод, сделанный до правки исходника, устарел. Оба
    случая — не «переведена»: очередь с «пропускать готовые» иначе их пропускает.
    Без журнала про книгу ничего не известно, даже если файл выхода существует:
    это может быть перевод одноимённого файла.
    """
    run = entry.run or {}
    stats = run.get("stats") or {}
    if entry.audit and entry.audit.get("errors", 0) > 0:
        return "attention"
    if int(stats.get("failed") or 0) > 0:
        return "attention"
    if not run:
        return "partial" if entry.output else "new"
    if run.get("cancelled") or stats.get("cancelled") or run.get("limit_chapters"):
        return "partial"
    if not entry.output:
        return "partial"
    done, total = int(stats.get("chapters") or 0), int(entry.chapters or 0)
    if done and total and done < total:
        return "partial"
    finished = _epoch(run.get("finished"))
    if finished is not None and entry.mtime > finished + _STALE_TOLERANCE:
        return "stale"
    return "translated"


# Порядок в библиотеке: сначала то, что ещё не сделано, законченные — внизу.
# Внутри группы — по дате добавления файла, свежие выше.
_STATUS_ORDER = {"new": 0, "partial": 1, "stale": 2, "attention": 3, "translated": 4}


def sort_key(entry: BookEntry) -> tuple[int, float, str]:
    return (
        _STATUS_ORDER.get(entry.status, 1),
        -entry.mtime,
        entry.title.casefold(),
    )


def _scan_books() -> list[BookEntry]:
    config = load_config()
    entries: list[BookEntry] = []
    for path in _iter_sources():
        try:
            stat = path.stat()
        except OSError:
            continue
        title, author = _metadata(path)
        run = _run_summary(path, config.target_lang)
        target_lang = (run or {}).get("target_lang") or config.target_lang
        source_lang = (run or {}).get("source_lang") or config.source_lang
        audit = _audit_summary(path, target_lang)
        output = _output_for(path, target_lang, run, audit)
        memory = _memory_summary(path, target_lang)
        entry = BookEntry(
            id=book_id(path),
            path=str(path),
            title=title,
            author=author,
            size=stat.st_size,
            mtime=stat.st_mtime,
            target_lang=target_lang,
            source_lang=source_lang,
            output=str(output) if output else None,
            output_size=output.stat().st_size if output and output.exists() else 0,
            output_time=output.stat().st_mtime if output and output.exists() else None,
            audit=audit,
            run=run,
            memory=memory,
            fixes=_fixes(path, target_lang),
            chapters=(audit or {}).get("source_chapters"),
            blocks=(audit or {}).get("source_blocks")
            or ((run or {}).get("stats") or {}).get("segments"),
        )
        entry.status = status_of(entry)
        entries.append(entry)
    entries.sort(key=sort_key)
    return entries


def list_books() -> list[BookEntry]:
    """Список книг с коротким кэшем: один переход по UI делает 6-8 resolve."""
    global _index_cache
    now = time.monotonic()
    cached = _index_cache
    if cached and cached[0] > now:
        return list(cached[1])
    with _index_lock:
        cached = _index_cache
        now = time.monotonic()
        if cached and cached[0] > now:
            return list(cached[1])
        entries = _scan_books()
        _index_cache = (now + INDEX_TTL, entries)
        return list(entries)


def reset_index() -> None:
    global _index_cache
    _index_cache = None


def resolve(identifier: str) -> BookEntry | None:
    for entry in list_books():
        if entry.id == identifier:
            return entry
    return None


# ------------------------------------------------------------------- detail
_detail_cache: dict[str, tuple[float, int, float, str, str, dict[str, Any]]] = {}


def _tm_coverage(
    path: Path, chapters, source_lang: str, target_lang: str
) -> tuple[int, list[int]]:
    tm_path = resolve_path(load_config().tm_path)
    if not tm_path.exists():
        return 0, [0] * len(chapters)
    hashes = [
        [TranslationMemory.hash_text(text) for text in chapter.texts()]
        for chapter in chapters
    ]
    unique = set().union(*hashes) if hashes else set()
    tm = TranslationMemory(tm_path)
    try:
        existing = tm.existing_hashes(unique, source_lang, target_lang)
    finally:
        tm.close()
    per_chapter = [sum(1 for item in items if item in existing) for items in hashes]
    return sum(per_chapter), per_chapter


def detail(identifier: str) -> dict[str, Any] | None:
    entry = resolve(identifier)
    if entry is None:
        return None
    source = Path(entry.path)
    tm_path = resolve_path(load_config().tm_path)
    tm_mtime = 0.0
    for candidate in (tm_path, tm_path.with_name(tm_path.name + "-wal")):
        try:
            tm_mtime = max(tm_mtime, candidate.stat().st_mtime)
        except OSError:
            pass
    cache_key = (
        f"{source.resolve()}|{entry.source_lang}|{entry.target_lang}".lower()
    )
    cached = _detail_cache.get(cache_key)
    stat = source.stat()
    if cached and cached[:5] == (
        stat.st_mtime,
        stat.st_size,
        tm_mtime,
        entry.source_lang,
        entry.target_lang,
    ):
        payload = cached[5]
    else:
        document = load_document(source)
        translated, per_chapter = _tm_coverage(
            source, document.chapters, entry.source_lang, entry.target_lang
        )
        payload = {
            "chapters": [
                {
                    "index": index,
                    "title": chapter.title or chapter.name,
                    "name": chapter.name,
                    "blocks": len(chapter.elements),
                    "translated": per_chapter[index],
                }
                for index, chapter in enumerate(document.chapters)
            ],
            "totals": {
                "chapters": len(document.chapters),
                "blocks": sum(len(chapter.elements) for chapter in document.chapters),
                "translated": translated,
            },
            "source_sha256": file_sha256(source),
        }
        _detail_cache[cache_key] = (
            stat.st_mtime,
            stat.st_size,
            tm_mtime,
            entry.source_lang,
            entry.target_lang,
            payload,
        )
    book = entry.to_dict()
    memory = book.get("memory")
    if memory:
        if memory.get("sha256") and payload.get("source_sha256"):
            memory["source_changed"] = memory["sha256"] != payload["source_sha256"]
        else:
            memory["source_changed"] = False
    return {
        "book": book,
        "chapters": payload["chapters"],
        "totals": payload["totals"],
    }


# -------------------------------------------------------------------- audit
def audit_report(identifier: str) -> dict[str, Any] | None:
    entry = resolve(identifier)
    if entry is None:
        return None
    return (
        read_audit_report(entry.path, entry.target_lang, DATA / "audit", suffix=".json") or None
    )


def last_fix_path(entry: BookEntry, directory: Path | None = None) -> Path:
    """Куда задача кладёт сводку последней правки; читает её карточка книги."""
    return (directory or STUDIO_DIR) / f"{artifact_key(entry.path, entry.target_lang)}.last-fix.json"


def last_fix(identifier: str) -> dict[str, Any] | None:
    entry = resolve(identifier)
    if entry is None:
        return None
    return _json(last_fix_path(entry)) or None


def memory_file_for(entry: BookEntry) -> Path | None:
    """Файл памяти, который можно открывать на правку, или None, если это чужой.

    Файл под ключом книги (`<имя>.<формат>.<язык>.yaml`) — свой по построению.
    Старые имена без формата (`<имя>.<язык>.yaml`, `<имя>.yaml`) общие для
    одноимённых книг разных форматов: владелец подтверждается полем `source`,
    как это делает `load_book_memory` при подмешивании. Битый YAML открывается —
    его как раз чинят руками.
    """
    path = memory_file(entry.path, entry.target_lang)
    if not path.exists():
        return None
    if path.name == f"{artifact_key(entry.path, entry.target_lang)}.yaml":
        return path
    data = _yaml(path)
    if data is None:
        return path
    if not source_matches(str(data.get("source") or ""), entry.path):
        return None
    return path


def memory_data(identifier: str) -> dict[str, Any] | None:
    entry = resolve(identifier)
    if entry is None:
        return None
    path = memory_file(entry.path, entry.target_lang)
    if not path.exists():
        return None
    data = _yaml(path)
    if data is None:
        return None
    if not source_matches(str(data.get("source") or ""), entry.path):
        return None
    return {
        "path": str(path),
        "source": data.get("source"),
        "model": data.get("model"),
        "created_at": data.get("created_at"),
        "sha256": data.get("sha256"),
        "characters": data.get("characters") or [],
        "terms": data.get("terms") or [],
        "style": data.get("style") or [],
        "dialogue": data.get("dialogue") or [],
        "chapter_summaries": data.get("chapter_summaries") or [],
    }


def glossary_data(source_lang: str = "en", target_lang: str = "ru") -> dict[str, Any]:
    path = default_glossary_path(source_lang, target_lang)
    data: dict[str, Any] = {}
    if path and path.exists():
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError):
            data = {}
    terms = data.get("terms") or {} if isinstance(data, dict) else {}
    keep = data.get("keep") or [] if isinstance(data, dict) else []
    return {
        "path": str(path) if path and path.exists() else None,
        "terms": [{"original": key, "translation": value} for key, value in terms.items()],
        "keep": list(keep),
    }


# -------------------------------------------------------------------- cover
def _images_in_page(book, page) -> list:
    try:
        markup = page.get_content().decode("utf-8", "replace")
    except Exception:
        return []
    base = posixpath.dirname(page.get_name() or "")
    found = []
    for ref in re.findall(r"""(?:src|xlink:href|href)\s*=\s*["']([^"']+)["']""", markup, re.I):
        path = unquote(urlsplit(ref).path)
        if not path:
            continue
        name = posixpath.normpath(posixpath.join(base, path)).lstrip("/")
        item = book.get_item_with_href(name)
        # ebooklib parses EPUB3 cover images into a separate EpubCover item
        # (ITEM_COVER), so they never appear in get_items_of_type(ITEM_IMAGE).
        if item is not None and item.get_type() in {ITEM_IMAGE, ITEM_COVER}:
            found.append(item)
    return found


def _cover_items(book):
    """Yield cover image candidates, best first.

    EPUB2 stores the pointer in ``<meta name="cover">``, EPUB3 marks the
    manifest item with ``properties="cover-image"``, and many retail files do
    neither — the only pointer is a guide/spine page whose ``<img>`` is the
    cover. Image file names are not reliable: ``author.jpg`` may sit next to
    the actual ``9781250413918.jpg`` cover.
    """
    seen: set[int] = set()

    def fresh(item) -> bool:
        if item is None or id(item) in seen:
            return False
        seen.add(id(item))
        return True

    try:
        for value, _attrs in book.get_metadata("OPF", "cover"):
            item = book.get_item_with_id(str(value))
            if fresh(item):
                yield item
    except Exception:
        pass

    images = list(book.get_items_of_type(ITEM_COVER)) + list(book.get_items_of_type(ITEM_IMAGE))
    for item in images:
        if "cover-image" in (getattr(item, "properties", None) or []) and fresh(item):
            yield item

    cover_pages = []
    for ref in getattr(book, "guide", None) or []:
        if str(ref.get("type", "")).lower() == "cover":
            page = book.get_item_with_href(str(ref.get("href", "")))
            if page is not None:
                cover_pages.append(page)
    for page in cover_pages:
        for item in _images_in_page(book, page):
            if fresh(item):
                yield item

    for item in images:
        if "cover" in (item.get_name() or "").lower() and fresh(item):
            yield item

    for item_id, _linear in getattr(book, "spine", None) or []:
        page = book.get_item_with_id(item_id)
        if page is None or page.get_type() != ITEM_DOCUMENT:
            continue
        try:
            markup = page.get_content().decode("utf-8", "replace").lower()
        except Exception:
            continue
        if 'epub:type="cover"' not in markup and "epub:type='cover'" not in markup:
            continue
        for item in _images_in_page(book, page):
            if fresh(item):
                yield item

    if len(images) == 1 and fresh(images[0]):
        yield images[0]


def cover_tag(entry: BookEntry) -> str:
    """Метка исходника в имени обложки: файл заменили тем же именем — кэш другой.

    Без метки обложка переживает книгу: `book_id` строится из пути, а на
    `max-age=86400` браузер держит вчерашний файл, даже когда на диске уже
    другая книга.
    """
    return f"{int(entry.mtime)}-{entry.size}"


def _drop(paths: list[Path]) -> None:
    for path in paths:
        try:
            path.unlink()
        except OSError:
            pass


def _publish(temporary: Path, target: Path) -> Path:
    """Публикация одним `os.replace`: половину файла никто не должен увидеть."""
    try:
        os.replace(temporary, target)
    except OSError:
        temporary.unlink(missing_ok=True)
        raise
    return target


def cover_path(identifier: str) -> Path | None:
    entry = resolve(identifier)
    if entry is None:
        return None
    COVERS_DIR.mkdir(parents=True, exist_ok=True)
    tag = cover_tag(entry)
    prefix = f"{entry.id}."
    wanted = f"{entry.id}.{tag}"
    found: Path | None = None
    stale: list[Path] = []
    try:
        siblings = list(COVERS_DIR.iterdir())
    except OSError:
        siblings = []
    for existing in siblings:
        if not existing.name.startswith(prefix):
            continue
        if existing.name.endswith(".part"):
            stale.append(existing)  # недопечатанный остаток прошлого раза
        elif existing.name.startswith(wanted):
            found = existing
        else:
            stale.append(existing)
    if found is not None:
        _drop(stale)
        return None if found.name.endswith(".none") else found
    source = Path(entry.path)
    try:
        book = epub.read_epub(str(source))
    except Exception:
        # Временная ошибка чтения не должна навсегда лишать книгу обложки.
        return None
    for item in _cover_items(book):
        try:
            content = item.get_content()
        except Exception:
            continue
        if not content:
            continue
        suffix = Path(item.get_name() or "").suffix.lower() or ".jpg"
        if suffix not in {".jpg", ".jpeg", ".png", ".webp", ".gif"}:
            suffix = ".jpg"
        temporary = COVERS_DIR / f"{wanted}{suffix}.part"
        try:
            temporary.write_bytes(content)
            target = _publish(temporary, COVERS_DIR / f"{wanted}{suffix}")
        except OSError:
            continue
        _drop(stale)
        return target
    missing = COVERS_DIR / f"{wanted}.none"
    try:
        missing.write_text("", encoding="utf-8")
    except OSError:
        pass
    _drop(stale)
    return None


def invalidate(identifier: str) -> None:
    entry = resolve(identifier)
    reset_index()
    if entry is None:
        return
    prefix = str(Path(entry.path).resolve()).lower()
    for key in [key for key in _detail_cache if key.startswith(prefix + "|")]:
        _detail_cache.pop(key, None)


def import_book(source: str | Path) -> tuple[Path, bool]:
    """Copy a user-picked EPUB/DOCX into ``data/input``: returns (path, already there).

    Дубликат узнаётся по содержимому, а не по имени: вторая загрузка той же книги
    под другим именем получала файл «(1)», у него свой `book_id` и статус «новая»,
    потому что перевод ищется по имени исходника. Библиотека при этом молча
    плодила строку на каждую копию.
    """
    path = Path(source)
    if not path.is_file() or not is_supported(path):
        raise ValueError("Нужен файл EPUB или DOCX")
    destination = INPUT_DIR / path.name
    if destination.resolve() == path.resolve():
        return destination, True
    size = path.stat().st_size
    digest = file_sha256(path)
    for existing in _iter_sources():
        if existing.stat().st_size != size:
            continue
        if file_sha256(existing) == digest:
            return existing, True
    destination.parent.mkdir(parents=True, exist_ok=True)
    index = 1
    target = destination
    while target.exists():
        target = INPUT_DIR / f"{path.stem} ({index}){path.suffix}"
        index += 1
    while True:
        # Копия идёт во временный файл и публикуется одним `os.rename`:
        # оборвавшаяся закачка не оставляет в библиотеке обрезанную книгу.
        # На Windows rename отказывается писать поверх занятого имени, поэтому
        # конкурентный импорт того же имени берёт следующее «(1)» уже после
        # копии — выбор имени до записи гонку не закрывал.
        temporary = INPUT_DIR / f".{target.name}.{os.getpid()}.{threading.get_ident()}.part"
        try:
            with path.open("rb") as reader, temporary.open("xb") as writer:
                shutil.copyfileobj(reader, writer, 1 << 20)
                writer.flush()
                os.fsync(writer.fileno())
            os.rename(temporary, target)
            break
        except FileExistsError:
            temporary.unlink(missing_ok=True)
            target = INPUT_DIR / f"{path.stem} ({index}){path.suffix}"
            index += 1
        except OSError:
            temporary.unlink(missing_ok=True)
            raise
    reset_index()
    return target, False


def issues_file(identifier: str) -> str | None:
    entry = resolve(identifier)
    if entry is None:
        return None
    path = log_file(entry.path, entry.target_lang, "fix-issues", owner=entry.run or {})
    return str(path) if path else None


def memory_summary(identifier: str, target_lang: str | None = None) -> dict[str, Any] | None:
    entry = resolve(identifier)
    if entry is None:
        return None
    return _memory_summary(Path(entry.path), target_lang or entry.target_lang)
