from __future__ import annotations

import json
import re

from ebooklib import epub

from translator.cli import main
from translator.documents.epub import EpubDocument
from translator.llm.client import ChatResult
from translator.quality.audit import audit_books
from translator.quality.qa import Issue
from translator.quality.repair import collect_sources, select_findings
from translator.quality.runlog import IssueLog, load_json, write_json
from translator.tm.store import TranslationMemory


def write_book(path, blocks: list[str]) -> None:
    book = epub.EpubBook()
    book.set_identifier("repair-book")
    book.set_title("Repair Book")
    book.set_language("en")
    chapter = epub.EpubHtml(title="Chapter", file_name="ch1.xhtml", lang="en")
    chapter.content = "".join(f"<p>{text}</p>" for text in blocks)
    book.add_item(chapter)
    book.toc = (chapter,)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", chapter]
    epub.write_epub(str(path), book)


class FakeClient:
    def __init__(self, **kwargs) -> None:
        self.calls = 0

    def has_model(self) -> bool:
        return True

    def chat(self, system: str, user: str) -> ChatResult:
        self.calls += 1
        markers = re.findall(r"^\[\[(\d+)\]\]\s*(.+)$", user, re.MULTILINE)
        if markers:
            text = "\n".join(f"[[{number}]] RU:{content}" for number, content in markers)
        else:
            text = "RU:" + user.strip().splitlines()[-1]
        return ChatResult(text=text, seconds=0.1, prompt_tokens=10, eval_tokens=10)


def test_select_findings_dedupes_and_skips_structure():
    findings = [
        {"chapter": 0, "block": 1, "kind": "длина", "severity": "warning"},
        {"chapter": 0, "block": 2, "kind": "числа", "severity": "error"},
        {"chapter": 0, "block": 2, "kind": "пустой перевод", "severity": "error"},
        {"chapter": 1, "block": -1, "kind": "структура", "severity": "error"},
        {"chapter": 1, "block": 5, "kind": "структура", "severity": "error"},
    ]
    assert select_findings(findings) == [findings[1]]
    assert [item["block"] for item in select_findings(findings, severity="all")] == [1, 2]
    assert [
        item["block"]
        for item in select_findings(findings, severity="all", kinds="длина")
    ] == [1]


def test_collect_sources_maps_blocks_to_source_text(tmp_path):
    write_book(tmp_path / "book.epub", ["First sentence.", "Second sentence."])
    document = EpubDocument(tmp_path / "book.epub")
    targets = collect_sources(
        document.chapters,
        [
            {"chapter": 0, "block": 1},
            {"chapter": 0, "block": 1},
            {"chapter": 0, "block": 9},
        ],
    )
    assert [(target.chapter, target.block, target.text) for target in targets] == [
        (0, 1, "Second sentence.")
    ]


def test_issue_log_writes_source_and_message(tmp_path):
    write_book(tmp_path / "book.epub", ["First sentence.", "Second sentence."])
    document = EpubDocument(tmp_path / "book.epub")
    log = IssueLog(tmp_path / "issues.jsonl", document.chapters, progress=None)
    log(Issue(0, 1, "проверка"))
    records = [
        json.loads(line)
        for line in (tmp_path / "issues.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(records) == 1
    assert records[0]["chapter"] == 0
    assert records[0]["block"] == 1
    assert records[0]["source"] == "Second sentence."
    assert records[0]["message"] == "проверка"
    assert records[0]["time"]


def test_run_log_roundtrip(tmp_path):
    path = tmp_path / "book.run.json"
    write_json(path, {"model": "gemma4:31b", "think": False})
    assert load_json(path) == {"model": "gemma4:31b", "think": False}
    assert load_json(tmp_path / "missing.json") == {}


def prepare_book(tmp_path) -> tuple:
    blocks = [
        "The first sentence is here, and it is long enough to be treated as prose by the audit.",
        "The second sentence stays and is also translated into Russian without any changes.",
    ]
    second_translation = "Второе предложение остаётся и тоже переводится на русский без изменений."
    source = tmp_path / "book.epub"
    write_book(source, blocks)
    document = EpubDocument(source)
    document.chapters[0].apply([blocks[0], second_translation])
    output = tmp_path / "book.ru.epub"
    document.save(output)

    database = tmp_path / "tm.sqlite3"
    tm = TranslationMemory(database)
    tm.put(blocks[0], blocks[0], "en", "ru")
    tm.put(blocks[1], second_translation, "en", "ru")
    tm.commit()
    tm.close()

    report = audit_books(source, output)
    report_json = tmp_path / "audit.json"
    write_json(report_json, report.to_dict())
    return source, output, database, blocks, second_translation, report, report_json


def test_fix_retranslates_only_invalidated_block(tmp_path, monkeypatch):
    source, output, database, blocks, second_translation, report, report_json = prepare_book(
        tmp_path
    )
    assert any(finding.kind == "не переведено" for finding in report.errors)

    fake = FakeClient()
    monkeypatch.setattr("translator.cli.OllamaClient", lambda **kwargs: fake)
    monkeypatch.setattr(
        "translator.cli.run_log_path", lambda path: tmp_path / "book.run.json"
    )
    monkeypatch.setattr(
        "translator.cli.fixes_log_path", lambda path: tmp_path / "book.fixes.jsonl"
    )
    monkeypatch.setattr(
        "translator.cli.fix_issues_log_path", lambda path: tmp_path / "book.fix.issues.jsonl"
    )

    code = main(
        [
            "fix",
            str(source),
            "--output",
            str(output),
            "--db",
            str(database),
            "--report",
            str(report_json),
            "--kinds",
            "не переведено",
        ]
    )
    assert code == 0
    assert fake.calls == 1

    after = audit_books(source, output)
    assert after.errors == []

    tm = TranslationMemory(database)
    assert tm.get(blocks[0], "en", "ru") == "RU:" + blocks[0]
    assert tm.get(blocks[1], "en", "ru") == second_translation
    tm.close()

    records = [
        json.loads(line)
        for line in (tmp_path / "book.fixes.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert records[-1]["translated"] == 1
    assert records[-1]["cached"] == 1
    assert records[-1]["changed"] == 1
    assert records[-1]["unchanged_blocks"] == []


def test_fix_refuses_empty_memory(tmp_path, monkeypatch):
    source, output, _database, _blocks, _second, _report, report_json = prepare_book(tmp_path)
    empty = tmp_path / "empty.sqlite3"
    TranslationMemory(empty).close()

    fake = FakeClient()
    monkeypatch.setattr("translator.cli.OllamaClient", lambda **kwargs: fake)
    monkeypatch.setattr(
        "translator.cli.run_log_path", lambda path: tmp_path / "book.run.json"
    )
    monkeypatch.setattr(
        "translator.cli.fixes_log_path", lambda path: tmp_path / "book.fixes.jsonl"
    )
    monkeypatch.setattr(
        "translator.cli.fix_issues_log_path", lambda path: tmp_path / "book.fix.issues.jsonl"
    )

    code = main(
        [
            "fix",
            str(source),
            "--output",
            str(output),
            "--db",
            str(empty),
            "--report",
            str(report_json),
        ]
    )
    assert code == 1
    assert fake.calls == 0
