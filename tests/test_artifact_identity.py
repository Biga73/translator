"""Имя артефакта книги: формат файла и язык перевода в ключе (A-34).

Одного `stem` мало: `book.epub` и `book.docx` или `book.epub`, переведённый в `ru`
и в `uk`, писали в один `book.run.json`. Хуже того, `fix` брал путь вывода из
чужого журнала и правил чужой файл. Поэтому артефакты пары получили ключ
`<stem>.<формат>.<язык>`, а старые имена без формата и языка читаются только
после сверки поля `source`.
"""

from __future__ import annotations

import json

import pytest

from translator.quality import runlog
from translator.quality.runlog import (
    artifact_key,
    artifact_stem,
    audit_report_path,
    book_matches,
    log_file,
    read_audit_report,
    read_run_log,
    run_log_path,
    same_file,
    write_json,
)


@pytest.fixture
def reports(tmp_path, monkeypatch):
    monkeypatch.setattr(runlog, "reports_dir", lambda: tmp_path)
    return tmp_path


def test_key_carries_format_and_language():
    assert artifact_stem("D:/books/Book.epub") == "Book.epub"
    assert artifact_key("D:/books/Book.epub", "RU") == "Book.epub.ru"
    # один и тот же stem в разных форматах — разные книги
    assert artifact_key("Book.epub", "ru") != artifact_key("Book.docx", "ru")
    # один и тот же файл в разные языки — разные журналы
    assert artifact_key("Book.epub", "ru") != artifact_key("Book.epub", "uk")
    # файл без расширения и без языка всё равно даёт имя, а не точку в начале
    assert artifact_key("book", "") == "book.book.src"


def test_key_survives_a_real_title(tmp_path):
    """Названия книг содержат скобки — глоб по ним искать нельзя, а ключ можно."""
    book = tmp_path / "Robert Hunter 05 - [Гнев] (v3.1).EPUB"
    assert artifact_key(book, "ru") == "Robert Hunter 05 - [Гнев] (v3.1).epub.ru"
    assert run_log_path(book, "ru").name.endswith(".epub.ru.run.json")


def test_same_file_ignores_case_and_follows_hardlinks(tmp_path):
    book = tmp_path / "Book.epub"
    book.write_bytes(b"x")
    assert same_file(book, tmp_path / "book.EPUB")
    assert same_file(book, book.resolve()) is True
    assert same_file(book, tmp_path / "other.epub") is False


def test_run_logs_of_two_formats_do_not_collide(reports, tmp_path):
    epub = tmp_path / "book.epub"
    docx = tmp_path / "book.docx"
    epub.write_bytes(b"a")
    docx.write_bytes(b"b")

    write_json(run_log_path(epub, "ru"), {"source": str(epub), "model": "big"})
    write_json(run_log_path(docx, "ru"), {"source": str(docx), "model": "small"})

    assert read_run_log(epub, "ru")["model"] == "big"
    assert read_run_log(docx, "ru")["model"] == "small"


def test_legacy_journal_is_adopted_only_for_its_own_book(reports, tmp_path):
    own = tmp_path / "book.epub"
    stranger = tmp_path / "elsewhere" / "book.epub"
    stranger.parent.mkdir()
    own.write_bytes(b"a")
    stranger.write_bytes(b"b")
    write_json(reports / "book.run.json", {"source": str(own), "model": "big"})

    assert read_run_log(own, "ru")["model"] == "big", "старое имя читается"
    assert read_run_log(stranger, "ru") == {}, "и не читается чужой книгой"


def test_journal_of_another_language_is_better_than_nothing(reports, tmp_path):
    book = tmp_path / "book.epub"
    book.write_bytes(b"a")
    write_json(run_log_path(book, "uk"), {"source": str(book), "model": "big"})

    assert read_run_log(book, "ru")["model"] == "big"
    assert run_log_path(book, "ru").exists() is False, "писать нужно под своим ключом"


def test_own_key_wins_over_legacy_and_siblings(reports, tmp_path):
    book = tmp_path / "book.epub"
    book.write_bytes(b"a")
    write_json(reports / "book.run.json", {"source": str(book), "model": "old-name"})
    write_json(run_log_path(book, "ru"), {"source": str(book), "model": "mine"})

    assert read_run_log(book, "ru")["model"] == "mine"


def test_broken_journal_is_not_a_match(reports, tmp_path):
    book = tmp_path / "book.epub"
    book.write_bytes(b"a")
    (reports / "book.run.json").write_text("{не json", encoding="utf-8")
    assert read_run_log(book, "ru") == {}
    assert book_matches({"target_lang": "ru"}, book) is False, "поля source нет — не проверяем"


def test_jsonl_needs_a_confirmed_owner(reports, tmp_path):
    """Внутри jsonl пути к книге нет — старое имя принимает только свой run.json."""
    book = tmp_path / "book.epub"
    other = tmp_path / "other" / "book.epub"
    other.parent.mkdir()
    book.write_bytes(b"a")
    other.write_bytes(b"b")
    old = reports / "book.issues.jsonl"
    old.write_text('{"chapter": 0}\n', encoding="utf-8")

    assert log_file(book, "ru", "issues", owner={}) is None
    assert log_file(book, "ru", "issues", owner={"source": str(book)}) == old
    assert log_file(other, "ru", "issues", owner={}) is None, "чужой журнал не наш"

    fresh = reports / "book.epub.ru.issues.jsonl"
    fresh.write_text("", encoding="utf-8")
    assert log_file(book, "ru", "issues", owner={}) == fresh


def test_missing_kind_has_no_file(reports, tmp_path):
    book = tmp_path / "book.epub"
    book.write_bytes(b"a")
    assert log_file(book, "ru", "fixes", owner={}) is None


def test_audit_report_follows_the_directory_of_the_pair(reports, tmp_path):
    audit_dir = reports / "audit"
    audit_dir.mkdir()
    book = tmp_path / "book.epub"
    other = tmp_path / "book.docx"
    book.write_bytes(b"a")
    other.write_bytes(b"b")
    mine = audit_report_path(book, "ru", audit_dir, suffix=".json")
    write_json(mine, {"source": str(book), "errors": [{"kind": "структура"}]})
    write_json(audit_report_path(other, "ru", audit_dir, suffix=".json"),
               {"source": str(other), "errors": []})

    assert read_audit_report(book, "ru", audit_dir, suffix=".json")["errors"]
    assert read_audit_report(other, "ru", audit_dir, suffix=".json")["errors"] == []


def test_legacy_audit_report_is_adopted_after_verification(reports, tmp_path):
    book = tmp_path / "book.epub"
    stranger = tmp_path / "book.docx"
    book.write_bytes(b"a")
    stranger.write_bytes(b"b")
    write_json(reports / "book.audit.json", {"source": str(book), "chapters": 12})

    assert read_audit_report(book, "ru")["chapters"] == 12
    assert read_audit_report(stranger, "ru") == {}


def test_run_record_roundtrip_keeps_the_source_readable(reports, tmp_path):
    """Журнал обязан остаться тем файлом, по которому его читают: `fix` по нему
    находит выходной EPUB, и путь в нём — не гадание по имени."""
    book = tmp_path / "book.epub"
    book.write_bytes(b"a")
    record = {
        "source": str(book),
        "output": str(tmp_path / "out" / "book.ru.epub"),
        "target_lang": "ru",
        "stats": json.loads(json.dumps({"chapters": 3})),
    }
    write_json(run_log_path(book, "ru"), record)
    assert read_run_log(book, "ru") == record
