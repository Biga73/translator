from __future__ import annotations

import threading

import pytest

from translator.studio.library import BookEntry, memory_file_for, sort_key, status_of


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


def test_partial_translation_is_not_done():
    """Файл выхода есть, но переведена часть книги — «готово» ставить нельзя.

    `--limit-chapters` и остановка посреди прогона оставляют EPUB с первыми
    главами; очередь с «пропускать готовые» на статусе «переведена» такую книгу
    больше никогда не добирает.
    """
    done = {"failed": 0, "segments": 100}
    assert status_of(
        entry(output="b.ru.epub", run={"stats": done, "limit_chapters": 3})
    ) == "partial"
    assert status_of(entry(output="b.ru.epub", run={"stats": done, "cancelled": True})) == "partial"
    assert status_of(
        entry(output="b.ru.epub", run={"stats": {**done, "cancelled": True}})
    ) == "partial", "CLI пишет признак отмены только в статистике"
    assert status_of(
        entry(output="b.ru.epub", chapters=22, run={"stats": {**done, "chapters": 5}})
    ) == "partial", "журнал молчит про лимит, но глав переведено меньше, чем в книге"


def test_stale_output_is_not_done():
    """Исходник правили после прогона: перевод устарел, а не готов."""
    from datetime import datetime

    finished = datetime.fromtimestamp(1_700_000_000).isoformat(timespec="seconds")
    before = entry(
        output="b.ru.epub", mtime=1_700_000_000 - 60, run={"stats": {"failed": 0}, "finished": finished}
    )
    assert status_of(before) == "translated", "прогон кончился позже правки файла"
    edited = entry(
        output="b.ru.epub", mtime=1_700_000_600, run={"stats": {"failed": 0}, "finished": finished}
    )
    assert status_of(edited) == "stale"


def test_output_without_journal_is_not_done():
    """Без журнала про книгу неизвестно, чей это перевод: выход мог достаться от одноимённой."""
    assert status_of(entry()) == "new"
    assert status_of(entry(output="b.ru.epub")) == "partial"
    assert status_of(entry(output="b.ru.epub", audit={"errors": 0})) == "partial"


def test_audit_errors_outweigh_failed_stats():
    book = entry(
        output="book.ru.epub",
        audit={"errors": 2},
        run={"stats": {"failed": 0}},
    )
    assert status_of(book) == "attention"


def test_order_undone_before_done():
    order = ["new", "partial", "stale", "attention", "translated"]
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


def import_shelf(tmp_path, monkeypatch):
    from translator.studio import library

    shelf = tmp_path / "input"
    shelf.mkdir()
    monkeypatch.setattr(library, "INPUT_DIR", shelf)
    picked = tmp_path / "downloads" / "Book.epub"
    picked.parent.mkdir()
    picked.write_bytes(b"epub-bytes")
    return library, shelf, picked


def test_import_publishes_the_whole_file_or_nothing(tmp_path, monkeypatch):
    """Оборванная копия не должна оставаться в библиотеке книгой-обрубком.

    `write_bytes(read_bytes())` публиковал файл частями: при ENOSPC или закрытии
    окна на полке висел EPUB без половины глав, и перевод стартовал по нему.
    """
    library, shelf, picked = import_shelf(tmp_path, monkeypatch)
    original = library.shutil.copyfileobj

    def broken(reader, writer, length):
        writer.write(b"ep")  # часть байт уже долетела до диска
        raise OSError(28, "нет места на диске")

    monkeypatch.setattr(library.shutil, "copyfileobj", broken)
    with pytest.raises(OSError):
        library.import_book(picked)
    assert [path.name for path in shelf.iterdir()] == []

    # только copyfileobj обратно: INPUT_DIR остаётся тестовой полкой
    library.shutil.copyfileobj = original
    target, duplicate = library.import_book(picked)
    assert duplicate is False
    assert target.read_bytes() == b"epub-bytes"
    assert [path.name for path in shelf.iterdir()] == ["Book.epub"]


def test_concurrent_imports_do_not_clobber_each_other(tmp_path, monkeypatch):
    """Два импорта одного имени берут каждый своё имя, а не затирают чужой файл.

    Имя выбиралось до записи: второй импорт успевал опубликовать свой файл
    поверх только что записанного — обе загрузки отчитывались успехом,
    а в библиотеке оставалась одна книга.
    """
    library, shelf, _picked = import_shelf(tmp_path, monkeypatch)
    first_source = tmp_path / "downloads1" / "Book.epub"
    second_source = tmp_path / "downloads2" / "Book.epub"
    first_source.parent.mkdir()
    second_source.parent.mkdir()
    first_source.write_bytes(b"first book bytes")
    second_source.write_bytes(b"second book bytes")

    results: dict[str, object] = {}
    errors: list[BaseException] = []
    barrier = threading.Barrier(2)

    def bring(source, label):
        barrier.wait(5)
        try:
            results[label] = library.import_book(source)
        except BaseException as exc:  # noqa: BLE001 - collected below
            errors.append(exc)

    threads = [
        threading.Thread(target=bring, args=(source, label))
        for source, label in ((first_source, "first"), (second_source, "second"))
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    assert errors == []

    (first_path, first_dup), (second_path, second_dup) = results["first"], results["second"]
    assert first_path != second_path, "имя у каждого своё"
    assert not first_dup and not second_dup
    assert sorted(path.name for path in shelf.iterdir()) == ["Book (1).epub", "Book.epub"]
    # содержание не перепуталось: на полке лежат обе книги в своих байтах
    contents = sorted(path.read_bytes() for path in shelf.iterdir())
    assert contents == [b"first book bytes", b"second book bytes"]


def test_import_keeps_a_different_book_with_the_same_name(tmp_path, monkeypatch):
    """Занятое имя — не перезапись: другая книга получает «(1)» и свой `book_id`."""
    library, shelf, picked = import_shelf(tmp_path, monkeypatch)
    (shelf / "Book.epub").write_bytes(b"a completely different book")

    target, duplicate = library.import_book(picked)
    assert duplicate is False
    assert target == shelf / "Book (1).epub"
    assert (shelf / "Book.epub").read_bytes() == b"a completely different book"


def test_memory_file_for_rejects_a_foreign_legacy_file(tmp_path, monkeypatch):
    """Старое имя памяти общее для одноимённых книг: чужой файл не отдаётся на правку.

    Ключ книги (`<имя>.<формат>.<язык>.yaml`) — свой по построению; у старого
    имени владельца подтверждает поле `source`, как при подмешивании памяти.
    Битый YAML открывается — его как раз чинят руками.
    """
    monkeypatch.setattr("translator.memory.analyzer.PROJECT_ROOT", tmp_path)
    memory_dir = tmp_path / "data" / "memory"
    memory_dir.mkdir(parents=True)
    shelf = tmp_path / "in"
    shelf.mkdir()
    epub = shelf / "Alpha.epub"
    docx = shelf / "Alpha.docx"
    epub.write_bytes(b"epub")
    docx.write_bytes(b"docx")
    epub_entry = entry(path=str(epub))
    docx_entry = entry(path=str(docx))

    # своего файла ещё нет — отдавать нечего
    assert memory_file_for(epub_entry) is None

    keyed = memory_dir / "Alpha.epub.ru.yaml"
    keyed.write_text("source: Alpha.epub\n", encoding="utf-8")
    assert memory_file_for(epub_entry) == keyed

    keyed.unlink()
    legacy = memory_dir / "Alpha.ru.yaml"
    legacy.write_text("source: Alpha.epub\n", encoding="utf-8")
    assert memory_file_for(epub_entry) == legacy
    # у Alpha.docx тот же stem, но владелец файла — Alpha.epub
    assert memory_file_for(docx_entry) is None

    legacy.write_text("{не yaml: [", encoding="utf-8")
    assert memory_file_for(epub_entry) == legacy
