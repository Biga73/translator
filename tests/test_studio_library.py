from __future__ import annotations

from translator.studio.library import BookEntry, sort_key, status_of


def entry(**overrides) -> BookEntry:
    fields = dict(
        id="book",
        path="book.epub",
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


def test_order_undone_before_done():
    order = ["new", "partial", "attention", "translated"]
    books = [entry(id=name, status=name, mtime=100) for name in order]
    assert [b.id for b in sorted(books, key=sort_key)] == order


def test_newest_added_book_first_inside_status():
    old = entry(id="old", status="new", mtime=100, title="А")
    fresh = entry(id="fresh", status="new", mtime=200, title="Я")
    assert sorted([old, fresh], key=sort_key)[0].id == "fresh"


def test_added_book_outranks_translated_despite_alphabet():
    done = entry(id="done", status="translated", mtime=900, title="А")
    added = entry(id="added", status="new", mtime=100, title="Я")
    assert sorted([done, added], key=sort_key)[0].id == "added"


def test_import_book_does_not_duplicate_identical_files(tmp_path, monkeypatch):
    from translator.studio import library

    shelf = tmp_path / "input"
    shelf.mkdir()
    monkeypatch.setattr(library, "INPUT_DIR", shelf)

    picked = tmp_path / "downloads" / "Book.epub"
    picked.parent.mkdir()
    picked.write_bytes(b"epub-bytes")

    first, duplicate = library.import_book(picked)
    assert duplicate is False
    assert first == shelf / "Book.epub"

    # Тот же файл под другим именем — не новая книга: раньше он получал «(1)»,
    # отдельный book_id и статус «новая», хотя перевод уже лежал в data/output.
    renamed = picked.parent / "Book (final).epub"
    renamed.write_bytes(picked.read_bytes())
    second, duplicate = library.import_book(renamed)
    assert duplicate is True
    assert second == first
    assert [path.name for path in shelf.iterdir()] == ["Book.epub"]
