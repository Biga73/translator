from __future__ import annotations

import zipfile

from ebooklib import epub

from translator.studio.library import _cover_items


def _book(tmp_path, *, guide: bool):
    book = epub.EpubBook()
    book.set_identifier("cover-book")
    book.set_title("Cover Book")
    book.set_language("en")

    image = epub.EpubImage()
    image.file_name = "pics/art.jpg"
    image.media_type = "image/jpeg"
    image.content = b"\xff\xd8JPEGDATA"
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
