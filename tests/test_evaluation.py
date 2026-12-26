from __future__ import annotations

import json
import re
from dataclasses import replace

import pytest
from ebooklib import epub

from translator.config import Config
from translator.evaluation.corpus import load_testbooks
from translator.evaluation.runner import (
    evaluate_case,
    format_report,
    markdown_report,
    report_dict,
    run_eval,
)
from translator.llm.client import ChatResult

EN_BLOCKS = ["First source.", "Second source.", "Third source.", "Fourth source."]
RU_BLOCKS = ["Первый.", "Второй.", "Третий.", "Четвёртый.", "Пятый."]
TRANSLATIONS = {
    "First source.": "Первый.",
    "Second source.": "Второй.",
    "Third source.": "Третий.",
    "Fourth source.": "Четвёртый.",
}


class MappingClient:
    def __init__(self) -> None:
        self.calls = 0

    def chat(self, system: str, user: str) -> ChatResult:
        self.calls += 1
        if "[[" in user:
            pairs = re.findall(r"^\[\[(\d+)\]\]\s*(.+)$", user, re.MULTILINE)
            text = "\n".join(
                f"[[{number}]] {TRANSLATIONS[content.strip()]}" for number, content in pairs
            )
        else:
            text = TRANSLATIONS[user.strip().splitlines()[-1].strip()]
        return ChatResult(text=text, seconds=0.0, prompt_tokens=5, eval_tokens=5)


@pytest.fixture
def testbooks(tmp_path):
    directory = tmp_path / "testbooks"
    directory.mkdir()

    book = epub.EpubBook()
    book.set_identifier("eval-book")
    book.set_title("Sample Work")
    book.set_language("en")
    chapter = epub.EpubHtml(title="Scene", file_name="ch1.xhtml", lang="en")
    chapter.content = "".join(f"<p>{text}</p>" for text in EN_BLOCKS)
    book.add_item(chapter)
    book.toc = (chapter,)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", chapter]
    epub.write_epub(str(directory / "T01_EN.epub"), book)

    (directory / "T01_EN.txt").write_text("\n\n".join(EN_BLOCKS), encoding="utf-8")
    (directory / "T01_RU.txt").write_text("\n\n".join(RU_BLOCKS), encoding="utf-8")
    manifest = {
        "tests": [
            {
                "id": "T01",
                "work": "Sample Work",
                "translator": "Тестовый",
                "en_start_index": 10,
                "en_end_exclusive": 14,
                "ru_start_index": 20,
                "ru_end_exclusive": 25,
                "alignment_groups": [
                    [[10], [20]],
                    [[11, 12], [21, 22]],
                    [[13], [23, 24]],
                ],
            }
        ]
    }
    (directory / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False), encoding="utf-8"
    )
    return directory


def make_config(tmp_path) -> Config:
    return Config(max_chars=10000, max_blocks=10, tm_path=str(tmp_path / "tm.sqlite3"))


def test_load_testbooks_shifts_absolute_indices(testbooks):
    (case,) = load_testbooks(testbooks)
    assert case.en_blocks == EN_BLOCKS
    assert case.ru_blocks == RU_BLOCKS
    assert case.groups == [([0], [0]), ([1, 2], [1, 2]), ([3], [3, 4])]


def test_load_testbooks_rejects_incomplete_groups(testbooks):
    manifest = json.loads((testbooks / "manifest.json").read_text(encoding="utf-8"))
    manifest["tests"][0]["alignment_groups"] = manifest["tests"][0]["alignment_groups"][:2]
    (testbooks / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="не покрывают"):
        load_testbooks(testbooks)


def test_evaluate_case_joins_groups_and_scores(testbooks, tmp_path):
    (case,) = load_testbooks(testbooks)
    client = MappingClient()
    result = evaluate_case(case, make_config(tmp_path), client)

    assert len(result.groups) == 3
    assert result.groups[1].hypothesis == "Второй. Третий."
    assert result.groups[1].reference == "Второй. Третий."
    assert result.groups[1].chrf == pytest.approx(100.0)
    assert result.groups[2].chrf < 100
    assert result.untranslated == 0
    assert result.latin_ratio == 0.0
    assert result.numbers_recall is None
    assert result.dialogue_total == 0
    assert result.memorized_max == 0.0


def test_run_eval_builds_report(testbooks, tmp_path):
    cases = load_testbooks(testbooks)
    report = run_eval(cases, make_config(tmp_path), MappingClient())

    assert report.model == "translategemma-27b"
    assert len(report.tests) == 1
    assert 0 < report.chrf < 100
    assert "chrF" in format_report(report)
    assert "| T01 |" in markdown_report(report)


def test_eval_report_records_the_serving_mode(testbooks, tmp_path):
    """chrF без ctx, слотов и глубины черновика — цифра без условия замера."""
    cfg = make_config(tmp_path)
    report = run_eval(load_testbooks(testbooks), cfg, MappingClient())

    assert report.serving["ctx"] == cfg.num_ctx
    assert report.serving["parallel"] == cfg.parallel, "в журнал уходит то, с чем реально сервили"
    assert report.serving["draft"] is None
    assert "Сервер:" in format_report(report)
    assert "Сервер:" in markdown_report(report)
    assert report_dict(report)["serving"]["ctx"] == cfg.num_ctx


def test_eval_report_of_an_older_run_prints_no_empty_server_line(testbooks, tmp_path):
    # Отчёты лежат на диске и до этой поля: пустой `serving` не должен превращаться
    # в строку «Сервер: ctx None×None».
    report = run_eval(load_testbooks(testbooks), make_config(tmp_path), MappingClient())
    quiet = replace(report, serving={})
    assert "Сервер" not in format_report(quiet)
    assert "Сервер" not in markdown_report(quiet)
