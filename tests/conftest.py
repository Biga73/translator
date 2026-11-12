from __future__ import annotations

import pytest
from ebooklib import epub


@pytest.fixture
def sample_epub(tmp_path):
    book = epub.EpubBook()
    book.set_identifier("test-book-1")
    book.set_title("Sample Book")
    book.set_language("en")

    first = epub.EpubHtml(title="Chapter One", file_name="ch1.xhtml", lang="en")
    first.content = (
        "<h1>Chapter One</h1>"
        "<p>Hello <em>world</em>.</p>"
        "<p>Visit <a href=\"https://example.com/x\">the site</a> now.</p>"
        "<p>Second paragraph.</p>"
    )
    second = epub.EpubHtml(title="Chapter Two", file_name="ch2.xhtml", lang="en")
    second.content = (
        "<h1>Chapter Two</h1>"
        "<ul><li>First item</li><li>Second item</li></ul>"
    )

    book.add_item(first)
    book.add_item(second)
    book.toc = (first, second)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", first, second]

    path = tmp_path / "sample.epub"
    epub.write_epub(str(path), book)
    return path
