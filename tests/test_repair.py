from __future__ import annotations

import json
import re
import zipfile

import pytest
from ebooklib import epub

from translator.cli import main
from translator.documents.epub import EpubDocument
from translator.documents.loader import load_document
from translator.llm.client import ChatResult
from translator.quality.audit import audit_books
from translator.quality.qa import Issue
from translator.quality.repair import (
    SKIP_BAD_ADDRESS,
    SKIP_NO_SNIPPET,
    SKIP_TEXT_MISMATCH,
    collect_sources,
    select_findings,
)
from translator.quality.runlog import IssueLog, load_json, write_json
from translator.tm.store import TranslationMemory


def write_book(path, blocks: list[str]) -> None:
    write_html_book(path, "".join(f"<p>{text}</p>" for text in blocks))


def write_html_book(path, html: str) -> None:
    book = epub.EpubBook()
    book.set_identifier("repair-book")
    book.set_title("Repair Book")
    book.set_language("en")
    chapter = epub.EpubHtml(title="Chapter", file_name="ch1.xhtml", lang="en")
    chapter.content = html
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
            text = "\n".join(f"[[{number}]] РУ:{content}" for number, content in markers)
        else:
            text = "РУ:" + user.strip().splitlines()[-1]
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


def test_select_findings_skips_renamed_variants():
    # «Названо иначе» — не дефект блока: память даёт персонажу два написания, и
    # правка переспросила бы модель ради того же варианта.
    findings = [
        {"chapter": 0, "block": 1, "kind": "названо иначе", "severity": "warning"},
        {"chapter": 0, "block": 2, "kind": "глоссарий", "severity": "warning"},
    ]
    assert [item["block"] for item in select_findings(findings, severity="all")] == [2]


def test_collect_sources_maps_blocks_to_source_text(tmp_path):
    write_book(tmp_path / "book.epub", ["First sentence.", "Second sentence."])
    document = EpubDocument(tmp_path / "book.epub")
    targets, skipped = collect_sources(
        document.chapters,
        [
            {"chapter": 0, "block": 1, "source": "Second sentence."},
            {"chapter": 0, "block": 1, "source": "Second sentence."},
            {"chapter": 0, "block": 9, "source": "Second sentence."},
        ],
    )
    assert [(target.chapter, target.block, target.text) for target in targets] == [
        (0, 1, "Second sentence.")
    ]
    assert skipped == {SKIP_BAD_ADDRESS: 1}


def test_collect_sources_needs_the_block_text_to_match(tmp_path):
    """Отчёт указывает блок числами, и номера переживают перестановку абзацев.

    Без подтверждения текстом правка перезаписала бы другой абзац.
    """
    write_book(tmp_path / "book.epub", ["First sentence.", "Second sentence."])
    document = EpubDocument(tmp_path / "book.epub")
    findings = [
        {"chapter": 0, "block": 0, "source": "Second sentence."},
        {"chapter": 0, "block": 1, "source": "Second sentence."},
        {"chapter": 0, "block": 0},
    ]
    targets, skipped = collect_sources(document.chapters, findings)
    assert [(target.chapter, target.block) for target in targets] == [(0, 1)]
    assert skipped == {SKIP_TEXT_MISMATCH: 1, SKIP_NO_SNIPPET: 1}

    trusted, skipped = collect_sources(document.chapters, findings, require_snippet=False)
    assert [(target.chapter, target.block) for target in trusted] == [(0, 0), (0, 1)]
    assert skipped == {}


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
    write_json(path, {"model": "gemma4-31b", "think": False})
    assert load_json(path) == {"model": "gemma4-31b", "think": False}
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
    monkeypatch.setattr("translator.cli._llm_client", lambda *args, **kwargs: fake)
    monkeypatch.setattr("translator.cli.read_run_log", lambda path, lang: {})
    monkeypatch.setattr(
        "translator.cli.fixes_log_path", lambda path, lang: tmp_path / "book.fixes.jsonl"
    )
    monkeypatch.setattr(
        "translator.cli.fix_issues_log_path", lambda path, lang: tmp_path / "book.fix.issues.jsonl"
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
    assert tm.get(blocks[0], "en", "ru") == "РУ:" + blocks[0]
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


def prepare_gapped_book(tmp_path, cached_blocks: int) -> tuple:
    blocks = [
        f"Sentence {index} is long enough to look like prose to the audit checks."
        for index in range(40)
    ]
    source = tmp_path / "gapped.epub"
    write_book(source, blocks)
    document = EpubDocument(source)
    document.chapters[0].apply([f"РУ:{block}" for block in blocks])
    output = tmp_path / "gapped.ru.epub"
    document.save(output)

    database = tmp_path / "gapped.sqlite3"
    tm = TranslationMemory(database)
    for block in blocks[:cached_blocks]:
        tm.put(block, f"РУ:{block}", "en", "ru")
    tm.commit()
    tm.close()

    report_json = tmp_path / "gapped.audit.json"
    write_json(
        report_json,
        {
            "findings": [
                {
                    "chapter": 0,
                    "block": 1,
                    "kind": "числа",
                    "severity": "error",
                    "source": blocks[1],
                },
            ]
        },
    )
    return source, output, database, report_json


def _patch_fix_paths(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr("translator.cli.read_run_log", lambda path, lang: {})
    monkeypatch.setattr(
        "translator.cli.fixes_log_path", lambda path, lang: tmp_path / "gapped.fixes.jsonl"
    )
    monkeypatch.setattr(
        "translator.cli.fix_issues_log_path",
        lambda path, lang: tmp_path / "gapped.fix.issues.jsonl",
    )


def test_fix_ignores_a_model_tag_from_the_previous_engine(tmp_path, monkeypatch):
    """Журналы прогонов до llama.cpp хранят теги вида «translategemma:27b».

    Профиля с таким именем в реестре нет, и `fix` обязан взять модель из конфига,
    а не упасть на неизвестной модели посреди ночной очереди.
    """
    from translator.config import load_config

    source, output, database, report_json = prepare_gapped_book(tmp_path, cached_blocks=39)
    asked: list[str] = []

    def fake_client(cfg, model=None, **kwargs):
        asked.append(model or cfg.model)
        return FakeClient()

    fake = FakeClient()
    monkeypatch.setattr("translator.cli._llm_client", lambda *args, **kwargs: fake_client(*args, **kwargs))
    _patch_fix_paths(monkeypatch, tmp_path)
    write_json(tmp_path / "gapped.run.json", {"model": "translategemma:27b", "think": None})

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
        ]
    )

    assert code == 0
    assert asked, "клиент должны спросить хотя бы один раз"
    assert asked[0] == load_config().model, "старый тег модели не должен уходить в server_spec"


def test_fix_reuses_memory_and_fills_gap(tmp_path, monkeypatch):
    source, output, database, report_json = prepare_gapped_book(tmp_path, cached_blocks=39)
    fake = FakeClient()
    monkeypatch.setattr("translator.cli._llm_client", lambda *args, **kwargs: fake)
    _patch_fix_paths(monkeypatch, tmp_path)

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
        ]
    )

    assert code == 0
    assert fake.calls >= 1
    tm = TranslationMemory(database)
    assert tm.get("Sentence 1 is long enough to look like prose to the audit checks.", "en", "ru")
    tm.close()


def test_fix_works_with_incomplete_memory(tmp_path, monkeypatch):
    source, output, database, report_json = prepare_gapped_book(tmp_path, cached_blocks=10)
    fake = FakeClient()
    monkeypatch.setattr("translator.cli._llm_client", lambda *args, **kwargs: fake)
    _patch_fix_paths(monkeypatch, tmp_path)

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
        ]
    )

    assert code == 0
    assert fake.calls >= 1
    tm = TranslationMemory(database)
    assert tm.count() == 40
    tm.close()


def test_fix_works_with_empty_memory(tmp_path, monkeypatch):
    source, output, _database, _blocks, _second, _report, report_json = prepare_book(tmp_path)
    empty = tmp_path / "empty.sqlite3"
    TranslationMemory(empty).close()

    fake = FakeClient()
    monkeypatch.setattr("translator.cli._llm_client", lambda *args, **kwargs: fake)
    _patch_fix_paths(monkeypatch, tmp_path)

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

    assert code == 0
    assert fake.calls >= 1
    tm = TranslationMemory(empty)
    assert tm.count() == 2
    tm.close()


def test_translate_refuses_to_overwrite_source(tmp_path):
    source = tmp_path / "book.epub"
    write_book(source, ["A sentence long enough to be prose for the pipeline."])
    before = source.read_bytes()

    code = main(["translate", str(source), "--out", str(source)])

    assert code == 1
    assert source.read_bytes() == before


def test_save_keeps_previous_file_when_write_fails(tmp_path, monkeypatch):
    import translator.documents.epub as epub_module

    write_book(tmp_path / "book.epub", ["First sentence."])
    document = EpubDocument(tmp_path / "book.epub")
    output = tmp_path / "book.ru.epub"
    output.write_bytes(b"previous-epub")

    def fail(*args, **kwargs):
        raise RuntimeError("диск переполнен")

    monkeypatch.setattr(epub_module.epub, "write_epub", fail)
    with pytest.raises(RuntimeError):
        document.save(output)

    assert output.read_bytes() == b"previous-epub"
    assert [path.name for path in tmp_path.iterdir() if path.name.startswith(".")] == []


def test_save_replaces_file_after_readable_check(tmp_path):
    write_book(tmp_path / "book.epub", ["First sentence."])
    document = EpubDocument(tmp_path / "book.epub")
    output = tmp_path / "book.ru.epub"
    output.write_bytes(b"stale")

    document.save(output)

    assert EpubDocument(output).chapters
    assert [path.name for path in tmp_path.iterdir() if path.name.startswith(".")] == []


def test_fix_preserves_blocks_outside_selection(tmp_path, monkeypatch):
    blocks = [
        "The first sentence is long enough to look like prose to the audit checks.",
        "The second sentence is long enough to look like prose to the audit checks.",
    ]
    source = tmp_path / "manual.epub"
    write_book(source, blocks)
    document = EpubDocument(source)
    document.chapters[0].apply([f"РУ:{blocks[0]}", "Ручная правка второго абзаца."])
    output = tmp_path / "manual.ru.epub"
    document.save(output)

    database = tmp_path / "manual.sqlite3"
    tm = TranslationMemory(database)
    tm.put(blocks[0], f"РУ:{blocks[0]}", "en", "ru")
    tm.put(blocks[1], f"РУ:{blocks[1]}", "en", "ru")
    tm.commit()
    tm.close()

    report_json = tmp_path / "manual.audit.json"
    write_json(
        report_json,
        {
            "findings": [
                {
                    "chapter": 0,
                    "block": 0,
                    "kind": "числа",
                    "severity": "error",
                    "source": blocks[0],
                }
            ]
        },
    )

    fake = FakeClient()
    monkeypatch.setattr("translator.cli._llm_client", lambda *args, **kwargs: fake)
    _patch_fix_paths(monkeypatch, tmp_path)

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
        ]
    )

    assert code == 0
    texts = EpubDocument(output).chapters[0].texts()
    assert texts[0] == f"РУ:{blocks[0]}"
    assert texts[1] == "Ручная правка второго абзаца."


def test_fix_never_overwrites_a_translation_with_the_source(tmp_path, monkeypatch):
    class EchoClient:
        def chat(self, system: str, user: str) -> ChatResult:
            markers = re.findall(r"^\[\[(\d+)\]\]\s*(.+)$", user, re.MULTILINE)
            if markers:
                text = "\n".join(f"[[{number}]] {content}" for number, content in markers)
            else:
                text = user.strip().splitlines()[-1]
            return ChatResult(text=text, seconds=0.1, prompt_tokens=10, eval_tokens=10)

    block = "The first sentence is long enough to look like prose to the audit checks."
    previous = "Прежний перевод этого блока, правка по нему не требовалась."
    source = tmp_path / "regress.epub"
    write_book(source, [block])
    document = EpubDocument(source)
    document.chapters[0].apply([previous])
    output = tmp_path / "regress.ru.epub"
    document.save(output)

    database = tmp_path / "regress.sqlite3"
    tm = TranslationMemory(database)
    tm.put(block, previous, "en", "ru")
    tm.commit()
    tm.close()

    report_json = tmp_path / "regress.audit.json"
    write_json(
        report_json,
        {
            "findings": [
                {
                    "chapter": 0,
                    "block": 0,
                    "kind": "числа",
                    "severity": "error",
                    "source": block,
                }
            ]
        },
    )
    monkeypatch.setattr("translator.cli._llm_client", lambda *args, **kwargs: EchoClient())
    _patch_fix_paths(monkeypatch, tmp_path)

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
        ]
    )

    assert code == 0
    # Отклонённый кандидат не превращает предупреждение в ошибку: в книге остаётся
    # русский текст, а восстановленная строка TM спасает следующий прогон от запроса.
    assert EpubDocument(output).chapters[0].texts() == [previous]
    restored = TranslationMemory(database)
    assert restored.get(block, "en", "ru") == previous
    restored.close()


def test_fix_restores_inline_link_from_source(tmp_path, monkeypatch):
    source = tmp_path / "link.epub"
    write_html_book(
        source, '<p>See <a href="ch2.xhtml">the map</a> now, it is important.</p>'
    )
    document = EpubDocument(source)
    source_text = document.chapters[0].texts()[0]
    document.chapters[0].apply(["Смотрите карту, это важно."])
    output = tmp_path / "link.ru.epub"
    document.save(output)
    assert EpubDocument(output).chapters[0].elements[0].find("a") is None

    database = tmp_path / "link.sqlite3"
    tm = TranslationMemory(database)
    tm.put(source_text, "Смотрите ⟦1⟧карту⟦/1⟧, это важно.", "en", "ru")
    tm.commit()
    tm.close()

    report_json = tmp_path / "link.audit.json"
    write_json(
        report_json,
        {
            "findings": [
                {
                    "chapter": 0,
                    "block": 0,
                    "kind": "inline-разметка",
                    "severity": "error",
                    "source": "See the map now, it is important.",
                }
            ]
        },
    )

    fake = FakeClient()
    monkeypatch.setattr("translator.cli._llm_client", lambda *args, **kwargs: fake)
    _patch_fix_paths(monkeypatch, tmp_path)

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
        ]
    )

    assert code == 0
    link = EpubDocument(output).chapters[0].elements[0].find("a")
    assert link is not None
    assert link.get("href") == "ch2.xhtml"


def test_fix_refuses_a_report_from_another_revision(tmp_path, monkeypatch):
    """Число глав и блоков совпадает у двух редакций; контрольная сумма — нет."""
    source, output, database, blocks, _second, report, _written = prepare_book(tmp_path)
    stale = report.to_dict()
    stale["source_sha256"] = "0" * 64
    report_json = tmp_path / "stale.audit.json"
    write_json(report_json, stale)

    asked: list[int] = []
    fake = FakeClient()

    def spy_client(*args, **kwargs):
        asked.append(1)
        return fake

    monkeypatch.setattr("translator.cli._llm_client", spy_client)
    _patch_fix_paths(monkeypatch, tmp_path)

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
        ]
    )

    assert code == 1
    assert not asked, "чужой отчёт обязан остановить правку до сервера модели"
    memory = TranslationMemory(database)
    assert memory.get(blocks[0], "en", "ru") == blocks[0], "ключи TM не тронуты"
    memory.close()

    # Тот же отчёт с явным подтверждением адресации — прежний осознанный выбор.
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
            "--trust-addressing",
            "--kinds",
            "не переведено",
        ]
    )
    assert code == 0
    assert fake.calls == 1


def test_fix_bare_numbers_need_the_trust_flag(tmp_path, monkeypatch, capsys):
    """Свой JSON с одними номерами блока не должен переписывать ничего."""
    block = "The first sentence is long enough to look like prose to the audit checks."
    kept = "Прежний перевод блока, его править не просили."
    source = tmp_path / "bare.epub"
    write_book(source, [block])
    document = EpubDocument(source)
    document.chapters[0].apply([kept])
    output = tmp_path / "bare.ru.epub"
    document.save(output)
    database = tmp_path / "bare.sqlite3"
    TranslationMemory(database).close()
    report_json = tmp_path / "bare.audit.json"
    write_json(
        report_json,
        {"findings": [{"chapter": 0, "block": 0, "kind": "числа", "severity": "error"}]},
    )
    fake = FakeClient()
    monkeypatch.setattr("translator.cli._llm_client", lambda *args, **kwargs: fake)
    _patch_fix_paths(monkeypatch, tmp_path)

    argv = [
        "fix",
        str(source),
        "--output",
        str(output),
        "--db",
        str(database),
        "--report",
        str(report_json),
        "--dry-run",
    ]
    assert main(argv) == 0
    summary = capsys.readouterr().out
    assert "К исправлению: 0 блоков" in summary
    assert SKIP_NO_SNIPPET in summary, "пустой фрагмент — не «текст не совпал»"
    assert not fake.calls
    assert EpubDocument(output).chapters[0].texts() == [kept]

    assert main([*argv, "--trust-addressing"]) == 0
    assert "К исправлению: 1 блоков" in capsys.readouterr().out


def test_fix_repairs_a_docx_block_end_to_end(tmp_path, monkeypatch):
    """У DOCX-узла нет BeautifulSoup-ового `get_text`: блок читается через loader.

    До переезда на общий доступ `fix` спотыкался о DOCX ещё до запроса модели.
    """
    blocks = [
        "The first paragraph is long enough to look like prose to the audit checks.",
        "The second paragraph is long enough to look like prose to the audit checks.",
    ]
    source = tmp_path / "manual.docx"
    body = "".join(f"<w:p><w:r><w:t>{text}</w:t></w:r></w:p>" for text in blocks)
    with zipfile.ZipFile(source, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "[Content_Types].xml",
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="xml" ContentType="application/xml"/></Types>',
        )
        archive.writestr(
            "word/document.xml",
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            f"<w:body>{body}<w:sectPr/></w:body></w:document>",
        )
    document = load_document(source)
    document.chapters[0].apply([blocks[0], f"РУ:{blocks[1]}"])
    output = tmp_path / "manual.ru.docx"
    document.save(output)

    database = tmp_path / "manual.sqlite3"
    tm = TranslationMemory(database)
    tm.put(blocks[1], f"РУ:{blocks[1]}", "en", "ru")
    tm.commit()
    tm.close()

    report_json = tmp_path / "manual.audit.json"
    write_json(report_json, audit_books(source, output).to_dict())
    fake = FakeClient()
    monkeypatch.setattr("translator.cli._llm_client", lambda *args, **kwargs: fake)
    _patch_fix_paths(monkeypatch, tmp_path)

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
    texts = load_document(output).chapters[0].texts()
    assert texts == [f"РУ:{blocks[0]}", f"РУ:{blocks[1]}"]


class DigitDroppingClient:
    """Первый проход теряет числа, повторный — переводит их правильно."""

    def __init__(self, **kwargs) -> None:
        self.calls = 0

    def has_model(self) -> bool:
        return True

    def chat(self, system: str, user: str) -> ChatResult:
        self.calls += 1
        drop = self.calls == 1

        def render(content: str) -> str:
            return "РУ:" + (re.sub(r"\d+", "", content) if drop else content)

        markers = re.findall(r"^\[\[(\d+)\]\]\s*(.+)$", user, re.MULTILINE)
        if markers:
            text = "\n".join(
                f"[[{number}]] {render(content)}" for number, content in markers
            )
        else:
            text = "РУ:" + user.strip().splitlines()[-1]
        return ChatResult(text=text, seconds=0.1, prompt_tokens=10, eval_tokens=10)


def _patch_translate_paths(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(
        "translator.cli.read_run_log", lambda path, lang: {"target_lang": "ru"}
    )
    monkeypatch.setattr(
        "translator.cli.issues_log_path", lambda path, lang: tmp_path / "auto.issues.jsonl"
    )
    monkeypatch.setattr(
        "translator.cli.fix_issues_log_path",
        lambda path, lang: tmp_path / "auto.fix.issues.jsonl",
    )
    monkeypatch.setattr(
        "translator.cli.fixes_log_path", lambda path, lang: tmp_path / "auto.fixes.jsonl"
    )
    monkeypatch.setattr("translator.cli.reports_dir", lambda: tmp_path)
    monkeypatch.setattr(
        "translator.cli.memory_file",
        lambda path, *args, **kwargs: tmp_path / "missing.yaml",
    )


def test_translate_auto_fixes_errors_after_translation(tmp_path, monkeypatch):
    source = tmp_path / "auto.epub"
    write_book(source, ["There were 137 ships in the harbor that morning."])
    output = tmp_path / "auto.ru.epub"
    database = tmp_path / "auto.sqlite3"

    fake = DigitDroppingClient()
    monkeypatch.setattr("translator.cli._llm_client", lambda *args, **kwargs: fake)
    _patch_translate_paths(monkeypatch, tmp_path)

    code = main(
        [
            "translate",
            str(source),
            "--out",
            str(output),
            "--db",
            str(database),
            "--model",
            "fake",
        ]
    )

    assert code == 0
    assert fake.calls == 2
    assert "137" in EpubDocument(output).chapters[0].texts()[0]
    assert audit_books(source, output).errors == []
    assert (tmp_path / "auto.fixes.jsonl").exists()


def test_translate_can_skip_auto_fix(tmp_path, monkeypatch):
    source = tmp_path / "skip.epub"
    write_book(source, ["There were 137 ships in the harbor that morning."])
    output = tmp_path / "skip.ru.epub"
    database = tmp_path / "skip.sqlite3"

    fake = DigitDroppingClient()
    monkeypatch.setattr("translator.cli._llm_client", lambda *args, **kwargs: fake)
    _patch_translate_paths(monkeypatch, tmp_path)

    code = main(
        [
            "translate",
            str(source),
            "--out",
            str(output),
            "--db",
            str(database),
            "--model",
            "fake",
            "--no-auto-fix",
        ]
    )

    assert code == 0
    assert fake.calls == 1
    assert "137" not in EpubDocument(output).chapters[0].texts()[0]
    assert audit_books(source, output).errors


def test_studio_auto_fix_selected_errors_and_records_result(tmp_path, monkeypatch):
    from pathlib import Path

    from translator.studio import jobs
    from translator.studio.library import BookEntry

    report_path = tmp_path / "audit.json"
    write_json(
        report_path,
        {
            "findings": [
                {"chapter": 0, "block": 1, "kind": "числа", "severity": "error"},
                {"chapter": 0, "block": 2, "kind": "структура", "severity": "error"},
                {"chapter": 0, "block": 3, "kind": "длина", "severity": "warning"},
            ]
        },
    )
    (tmp_path / "fixes.jsonl").write_text(
        json.dumps(
            {
                "findings": 1,
                "blocks": 1,
                "translated": 1,
                "cached": 0,
                "changed": 1,
                "unchanged_blocks": [],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    entry = BookEntry(
        id="b",
        path=str(tmp_path / "book.epub"),
        title="t",
        author="a",
        size=1,
        target_lang="ru",
        output=str(tmp_path / "book.ru.epub"),
    )
    audit = {
        "path": str(report_path),
        "summary": {"errors": 2, "warnings": 1},
    }
    captured: dict = {}
    fake_client = object()

    def fake_run_fix(source, output, report, cfg, **kwargs):
        captured.update(kwargs, source=source, output=output, report=report)
        return 0

    def fake_audit(_job, _entry, chapters=None):
        assert chapters == 3
        return {"path": str(report_path), "summary": {"errors": 0, "warnings": 1}}

    monkeypatch.setattr(jobs, "run_fix", fake_run_fix)
    monkeypatch.setattr(jobs, "_audit", fake_audit)
    monkeypatch.setattr(jobs, "STUDIO_DIR", tmp_path)
    monkeypatch.setattr(jobs, "log_file", lambda path, lang, kind, owner=None: tmp_path / "fixes.jsonl")

    job = jobs.Job(id="j", kind="translate", book_id="b", book_title="t")
    _audit_result, info = jobs._auto_fix_after_translate(
        job, entry, Path(entry.output), audit, object(), fake_client, "fake", False, 3
    )

    assert captured["source"] == entry.path
    assert captured["output"] == Path(entry.output)
    assert captured["report"] == Path(report_path)
    assert captured["model"] == "fake"
    assert captured["severity"] == "error"
    assert captured["chapters"] == 3
    assert captured["max_examples"] == 20
    assert captured["client"] is fake_client
    assert captured["should_stop"] == job.cancel.is_set
    assert info == {
        "before": {"errors": 2, "warnings": 1},
        "after": {"errors": 0, "warnings": 1},
        "changed": 1,
        "blocks": 1,
    }
    last_fix = json.loads(
        (tmp_path / "book.epub.ru.last-fix.json").read_text(encoding="utf-8")
    )
    assert last_fix["keys"] == ["0:1"]
    assert last_fix["findings"] == 1
    assert last_fix["changed"] == 1
