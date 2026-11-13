from __future__ import annotations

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


def run_log_path(source: str | Path) -> Path:
    return reports_dir() / f"{Path(source).stem}.run.json"


def issues_log_path(source: str | Path) -> Path:
    return reports_dir() / f"{Path(source).stem}.issues.jsonl"


def fix_issues_log_path(source: str | Path) -> Path:
    return reports_dir() / f"{Path(source).stem}.fix.issues.jsonl"


def fixes_log_path(source: str | Path) -> Path:
    return reports_dir() / f"{Path(source).stem}.fixes.jsonl"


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
