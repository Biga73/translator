from __future__ import annotations

from translator.studio.library import BookEntry, status_of


def entry(**overrides) -> BookEntry:
    fields = dict(
        id="book",
        path="book.epub",
        group="input",
        title="Book",
        author="",
        size=1,
        target_lang="ru",
    )
    fields.update(overrides)
    return BookEntry(**fields)


def test_failed_blocks_keep_book_in_attention():
    book = entry(output="book.ru.epub", run={"stats": {"failed": 3, "segments": 100}})
    assert status_of(book) == "attention"


def test_clean_run_is_translated():
    book = entry(output="book.ru.epub", run={"stats": {"failed": 0, "segments": 100}})
    assert status_of(book) == "translated"


def test_run_without_output_is_partial():
    assert status_of(entry(run={"stats": {"failed": 0}})) == "partial"


def test_audit_errors_outweigh_failed_stats():
    book = entry(
        output="book.ru.epub",
        audit={"errors": 2},
        run={"stats": {"failed": 0}},
    )
    assert status_of(book) == "attention"
