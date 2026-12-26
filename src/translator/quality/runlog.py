from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

from ..config import PROJECT_ROOT
from ..documents.epub import Chapter
from .qa import Issue


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def reports_dir() -> Path:
    return PROJECT_ROOT / "data" / "reports"


KIND_SUFFIX = {
    "run": ".run.json",
    "issues": ".issues.jsonl",
    "fixes": ".fixes.jsonl",
    "fix-issues": ".fix.issues.jsonl",
}


def artifact_stem(source: str | Path) -> str:
    """Имя артефакта книги без языковой пары: файл вместе со своим форматом.

    Нужно тому, что от перевода не зависит: список кандидатов в глоссарий
    строится по исходному тексту.
    """
    path = Path(source)
    return f"{path.stem}.{path.suffix[1:].lower() or 'book'}"


def artifact_key(source: str | Path, target_lang: str) -> str:
    """Ключ артефактов переводческой пары: файл, его формат и язык перевода.

    Одного `stem` мало: «Book.docx» и «Book.epub» или одноимённые файлы из разных
    папок пишут в один журнал, а `fix` по чужому журналу правит чужой файл.
    """
    return f"{artifact_stem(source)}.{(target_lang or '').strip().lower() or 'src'}"


def same_file(left: str | Path, right: str | Path) -> bool:
    """Один и тот же файл: Windows не различает регистр, а жёсткие ссылки дают
    разные пути к одним и тем же байтам."""
    a, b = Path(left), Path(right)
    if os.path.normcase(str(a.absolute())) == os.path.normcase(str(b.absolute())):
        return True
    try:
        return a.exists() and b.exists() and os.path.samefile(a, b)
    except OSError:
        return False


def file_sha256(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Контрольная сумма книги: путь говорит, где файл, сумма — что в нём."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def book_matches(record: dict, source: str | Path) -> bool:
    """Журнал написан про эту книгу, а не про файл с таким же именем."""
    claimed = (record or {}).get("source")
    return bool(claimed) and same_file(claimed, source)


def _keyed(directory: Path, source: str | Path, target_lang: str, kind: str) -> Path:
    return directory / f"{artifact_key(source, target_lang)}{KIND_SUFFIX[kind]}"


def _legacy(directory: Path, source: str | Path, kind: str) -> Path:
    """Имя артефакта до ключа формата и языка — такие файлы уже лежат в data/."""
    return directory / f"{Path(source).stem}{KIND_SUFFIX[kind]}"


def run_log_path(source: str | Path, target_lang: str) -> Path:
    return _keyed(reports_dir(), source, target_lang, "run")


def issues_log_path(source: str | Path, target_lang: str) -> Path:
    return _keyed(reports_dir(), source, target_lang, "issues")


def fix_issues_log_path(source: str | Path, target_lang: str) -> Path:
    return _keyed(reports_dir(), source, target_lang, "fix-issues")


def fixes_log_path(source: str | Path, target_lang: str) -> Path:
    return _keyed(reports_dir(), source, target_lang, "fixes")


def audit_report_path(
    source: str | Path,
    target_lang: str,
    directory: Path | None = None,
    suffix: str = ".audit.json",
) -> Path:
    """Куда писать отчёт аудита: `data/reports` для CLI, `data/audit` для студии."""
    return (directory or reports_dir()) / f"{artifact_key(source, target_lang)}{suffix}"


def _sibling_keys(directory: Path, source: str | Path, suffix: str) -> list[Path]:
    """Файлы артефакта этой книги под другими языками: тот же ключ, другой язык.

    Перебором, а не `glob`: в названиях книг встречаются скобки
    «[Robert Hunter 05]», которые glob читает как класс символов.
    """
    prefix = f"{artifact_stem(source)}."
    try:
        return [
            path
            for path in directory.iterdir()
            if path.name.startswith(prefix) and path.name.endswith(suffix)
        ]
    except OSError:
        return []


def record_file(
    source: str | Path, target_lang: str, directory: Path, suffix: str
) -> Path | None:
    """Файл артефакта книги: своя пара → старое имя без формата и языка → другая пара.

    Книга может быть переведена в несколько языков, а студия показывает одну
    запись, поэтому журнал другой пары лучше, чем «книга ещё не переводилась».
    Записи под старым именем принадлежат другой книге так же легко, как и файлы:
    такие принимаются только после сверки поля `source`.
    """
    keyed = directory / f"{artifact_key(source, target_lang)}{suffix}"
    if keyed.exists():
        return keyed
    legacy = directory / f"{Path(source).stem}{suffix}"
    if book_matches(load_json(legacy), source):
        return legacy
    for path in sorted(_sibling_keys(directory, source, suffix), key=_mtime, reverse=True):
        if book_matches(load_json(path), source):
            return path
    return None


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def read_record(
    source: str | Path, target_lang: str, directory: Path, suffix: str
) -> dict:
    path = record_file(source, target_lang, directory, suffix)
    return load_json(path) if path else {}


def read_run_log(source: str | Path, target_lang: str) -> dict:
    return read_record(source, target_lang, reports_dir(), KIND_SUFFIX["run"])


def read_audit_report(
    source: str | Path,
    target_lang: str,
    directory: Path | None = None,
    suffix: str = ".audit.json",
) -> dict:
    return read_record(source, target_lang, directory or reports_dir(), suffix)


def log_file(
    source: str | Path, target_lang: str, kind: str, owner: dict | None = None
) -> Path | None:
    """Файл jsonl-журнала книги: новый ключ, иначе старое имя.

    Внутри jsonl пути к книге нет, поэтому старое имя без формата и языка
    принимает только тот журнал, владельца которого подтверждает `run.json` этой
    книги. `owner` — уже прочитанный журнал прогона; пустой словарь означает
    «проверено, владельца нет».
    """
    fresh = _keyed(reports_dir(), source, target_lang, kind)
    if fresh.exists():
        return fresh
    old = _legacy(reports_dir(), source, kind)
    if not old.exists():
        return None
    if owner is None:
        owner = read_run_log(source, target_lang)
    return old if owner else None


def write_json(path: str | Path, data: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)
    return path


def load_json(path: str | Path) -> dict:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def append_jsonl(path: str | Path, record: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path


class IssueLog:
    """Пишет замечания по ходу перевода, чтобы они не потерялись при обрыве."""

    def __init__(
        self,
        path: str | Path,
        chapters: list[Chapter],
        max_print: int = 20,
        progress=print,
    ) -> None:
        self.path = Path(path)
        self.texts = [chapter.texts() for chapter in chapters]
        self.max_print = max_print
        self.progress = progress
        self.count = 0
        self._write_failed = False
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("", encoding="utf-8")
        except OSError:
            self._report_write_failure()

    def _source(self, chapter: int, block: int) -> str:
        if 0 <= chapter < len(self.texts):
            texts = self.texts[chapter]
            if 0 <= block < len(texts):
                return texts[block]
        return ""

    def _report_write_failure(self) -> None:
        if not self._write_failed:
            self._write_failed = True
            if self.progress:
                self.progress(f"  Внимание: не удалось писать журнал замечаний {self.path}")

    def __call__(self, issue: Issue) -> None:
        record = {
            "time": now_iso(),
            "chapter": issue.chapter,
            "block": issue.block,
            "source": self._source(issue.chapter, issue.block),
            "message": issue.message,
        }
        try:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError:
            self._report_write_failure()
        self.count += 1
        if self.progress and self.count <= self.max_print:
            self.progress(f"  ! {issue.format()}")
        elif self.progress and self.count == self.max_print + 1:
            self.progress("  ! … остальные замечания только в файле журнала")
