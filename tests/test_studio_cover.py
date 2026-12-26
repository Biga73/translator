from __future__ import annotations

import zipfile

from ebooklib import epub

from translator.studio.library import _cover_items


def _book(tmp_path, *, guide: bool, content: bytes = b"\xff\xd8JPEGDATA"):
    book = epub.EpubBook()
    book.set_identifier("cover-book")
    book.set_title("Cover Book")
    book.set_language("en")

    image = epub.EpubImage()
    image.file_name = "pics/art.jpg"
    image.media_type = "image/jpeg"
    image.content = content
    book.add_item(image)

    chapter = epub.EpubHtml(title="Chapter", file_name="ch1.xhtml", lang="en")
    chapter.content = "<p>Text</p>"
    book.add_item(chapter)

    cover_page = epub.EpubHtml(title="Cover", file_name="cover.xhtml", lang="en")
    cover_page.content = '<div><img src="pics/art.jpg" alt=""/></div>'
    book.add_item(cover_page)

    book.toc = (chapter,)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", cover_page, chapter]
    if guide:
        book.guide.append({"href": "cover.xhtml", "title": "Cover", "type": "cover"})

    path = tmp_path / "cover.epub"
    path.parent.mkdir(parents=True, exist_ok=True)
    epub.write_epub(str(path), book)
    return path


def _add_cover_property(path):
    patched = path.with_suffix(".patched")
    with zipfile.ZipFile(path) as source, zipfile.ZipFile(patched, "w") as target:
        for info in source.infolist():
            data = source.read(info.filename)
            if info.filename.endswith(".opf"):
                text = data.decode("utf-8").replace(
                    'href="pics/art.jpg"', 'href="pics/art.jpg" properties="cover-image"', 1
                )
                data = text.encode("utf-8")
            target.writestr(info, data)
    patched.replace(path)


def test_cover_found_through_guide_page(tmp_path):
    path = _book(tmp_path, guide=True)
    items = list(_cover_items(epub.read_epub(str(path))))
    assert [item.get_name() for item in items] == ["pics/art.jpg"]


def test_cover_found_through_epub3_property(tmp_path):
    path = _book(tmp_path, guide=False)
    _add_cover_property(path)
    items = list(_cover_items(epub.read_epub(str(path))))
    assert [item.get_name() for item in items] == ["pics/art.jpg"]


def test_book_without_cover_yields_nothing(tmp_path):
    book = epub.EpubBook()
    book.set_identifier("plain")
    book.set_title("Plain")
    book.set_language("en")
    chapter = epub.EpubHtml(title="Chapter", file_name="ch1.xhtml", lang="en")
    chapter.content = "<p>Text</p>"
    book.add_item(chapter)
    book.toc = (chapter,)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", chapter]
    path = tmp_path / "plain.epub"
    epub.write_epub(str(path), book)
    assert list(_cover_items(epub.read_epub(str(path)))) == []


def library_shelf(tmp_path, monkeypatch):
    """Библиотека на тестовой полке: кэш обложек и список книг — свои, data/ не трогаем."""
    from types import SimpleNamespace

    from translator.studio import library

    shelf = tmp_path / "input"
    shelf.mkdir()
    monkeypatch.setattr(library, "INPUT_DIR", shelf)
    monkeypatch.setattr(library, "COVERS_DIR", tmp_path / "covers")
    monkeypatch.setattr(
        library, "load_config", lambda *args, **kwargs: SimpleNamespace(target_lang="ru", source_lang="en")
    )
    library.reset_index()
    return library, shelf


def test_cover_rebuilds_when_the_file_is_replaced(tmp_path, monkeypatch):
    """Книга под тем же именем — другие байты: обложка обязана смениться.

    `book_id` строится из пути, поэтому кэш по одному id переживает книгу, а
    `Cache-Control: max-age=86400` держит вчерашнюю картинку и в браузере.
    """
    library, shelf = library_shelf(tmp_path, monkeypatch)
    book = shelf / "book.epub"
    _book(tmp_path / "first", guide=True).replace(book)
    entry = library.list_books()[0]

    first = library.cover_path(entry.id)
    assert first is not None and first.read_bytes().endswith(b"JPEGDATA")
    assert library.cover_path(entry.id) == first, "без изменений обложку не пересобираем"

    _book(tmp_path / "second", guide=True, content=b"\xff\xd8ANOTHER COVER IMAGE").replace(book)
    library.reset_index()
    entry = library.list_books()[0]

    second = library.cover_path(entry.id)
    assert second != first
    assert second.read_bytes().endswith(b"ANOTHER COVER IMAGE")
    assert not first.exists(), "устаревшая обложка не остаётся на диске"
    assert [path.name for path in library.COVERS_DIR.iterdir()] == [second.name]


def test_missing_cover_marker_is_per_file_version(tmp_path, monkeypatch):
    """Отметка «обложки нет» тоже привязана к версии файла: replacement с обложкой работает."""
    library, shelf = library_shelf(tmp_path, monkeypatch)
    book = tmp_path / "plain.epub"
    _plain_book(book)
    book.replace(shelf / "book.epub")
    entry = library.list_books()[0]
    assert library.cover_path(entry.id) is None
    assert any(path.name.endswith(".none") for path in library.COVERS_DIR.iterdir())

    _book(tmp_path / "covered", guide=True).replace(shelf / "book.epub")
    library.reset_index()
    entry = library.list_books()[0]
    assert library.cover_path(entry.id) is not None
    assert not any(path.name.endswith(".none") for path in library.COVERS_DIR.iterdir())


def _plain_book(path):
    book = epub.EpubBook()
    book.set_identifier("plain")
    book.set_title("Plain")
    book.set_language("en")
    chapter = epub.EpubHtml(title="Chapter", file_name="ch1.xhtml", lang="en")
    chapter.content = "<p>Text</p>"
    book.add_item(chapter)
    book.toc = (chapter,)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", chapter]
    epub.write_epub(str(path), book)
    return path

