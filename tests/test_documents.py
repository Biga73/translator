from __future__ import annotations

from translator.config import Config
from translator.documents.epub import EpubDocument
from translator.documents.loader import read_metadata
from translator.documents.chunker import Segment, chunk_indices, format_chunk, parse_marked


def test_read_metadata_without_parsing_chapters(sample_epub):
    assert read_metadata(sample_epub) == ("Sample Book", "")


def test_extracts_chapters_and_blocks(sample_epub):
    document = EpubDocument(sample_epub)
    assert len(document.chapters) == 2
    first = document.chapters[0]
    assert len(first.elements) == 4
    assert first.texts() == [
        "Chapter One",
        "Hello ⟦1⟧world⟦/1⟧.",
        "Visit ⟦1⟧the site⟦/1⟧ now.",
        "Second paragraph.",
    ]
    assert len(document.chapters[1].elements) == 3


def test_mixed_content_parent_is_recorded_as_hidden(tmp_path):
    from ebooklib import epub

    path = tmp_path / "nested.epub"
    book = epub.EpubBook()
    book.set_identifier("nested-book")
    book.set_title("Nested Book")
    book.set_language("en")
    chapter = epub.EpubHtml(title="Chapter", file_name="ch1.xhtml", lang="en")
    chapter.content = (
        "<ul><li>Intro text<ul><li>Nested item</li></ul></li></ul>"
        "<p>Ordinary paragraph.</p>"
    )
    book.add_item(chapter)
    book.toc = (chapter,)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", chapter]
    epub.write_epub(str(path), book)

    document = EpubDocument(path)
    # Вложенный пункт извлекается, родитель — нет; его собственный текст остаётся
    # в книге английским, и правка его не найдёт. Считаем это явно.
    assert document.chapters[0].hidden == ["li"]
    assert document.chapters[0].texts() == ["Nested item", "Ordinary paragraph."]


def test_plain_list_has_no_hidden_blocks(sample_epub):
    document = EpubDocument(sample_epub)
    assert [chapter.hidden for chapter in document.chapters] == [[], []]


def test_apply_and_save_roundtrip(sample_epub, tmp_path):
    document = EpubDocument(sample_epub)
    chapter = document.chapters[0]
    chapter.apply(
        [
            "Глава первая",
            "Привет, ⟦1⟧мир⟦/1⟧.",
            "Зайдите на ⟦1⟧сайт⟦/1⟧ сейчас.",
            "Второй абзац.",
        ]
    )
    output = document.save(tmp_path / "out.epub")

    reloaded = EpubDocument(output)
    assert len(reloaded.chapters) == 2
    assert reloaded.chapters[0].texts() == [
        "Глава первая",
        "Привет, ⟦1⟧мир⟦/1⟧.",
        "Зайдите на ⟦1⟧сайт⟦/1⟧ сейчас.",
        "Второй абзац.",
    ]
    assert reloaded.chapters[0].elements[1].find("em").get_text() == "мир"
    link = reloaded.chapters[0].elements[2].find("a")
    assert link.get_text() == "сайт"
    assert link["href"] == "https://example.com/x"


def test_save_with_html_comment_keeps_all_items(tmp_path, monkeypatch):
    import ebooklib.utils
    from ebooklib import epub

    book = epub.EpubBook()
    book.set_identifier("comment-book")
    book.set_title("Comment Book")
    book.set_language("en")
    chapter = epub.EpubHtml(title="Ch", file_name="ch1.xhtml", lang="en")
    chapter.content = "<h1>Ch</h1><!-- production note --><p>Text here.</p>"
    book.add_item(chapter)
    book.toc = (chapter,)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", chapter]
    source = tmp_path / "comment.epub"
    # сам ebooklib 0.21 не может записать книгу с комментарием (баг _get_nav),
    # поэтому для создания исходника отключаем построение page-list
    monkeypatch.setattr(ebooklib.utils, "get_pages", lambda item: [])
    epub.write_epub(str(source), book)
    monkeypatch.undo()

    document = EpubDocument(source)
    output = document.save(tmp_path / "out.epub")
    reloaded = EpubDocument(output)
    assert [c.texts() for c in reloaded.chapters] == [["Ch", "Text here."]]


def test_apply_without_tokens_drops_markup(sample_epub):
    document = EpubDocument(sample_epub)
    chapter = document.chapters[0]
    chapter.apply(["Глава", "Привет, мир.", "Зайдите на сайт.", "Абзац."])
    paragraph = chapter.elements[1]
    assert paragraph.find("em") is None
    assert paragraph.get_text() == "Привет, мир."


def test_apply_rejects_wrong_count(sample_epub):
    document = EpubDocument(sample_epub)
    try:
        document.chapters[0].apply(["only one"])
    except ValueError as exc:
        assert "ожидалось 4" in str(exc)
    else:
        raise AssertionError("ожидался ValueError")


def test_chunking_respects_limits():
    segments = [Segment(0, i, "x" * 40) for i in range(10)]
    indices = list(range(10))
    chunks = chunk_indices(indices, segments, max_chars=100, max_blocks=2)
    assert all(len(chunk) <= 2 for chunk in chunks)
    assert [index for chunk in chunks for index in chunk] == indices


def test_marker_roundtrip():
    segments = [Segment(0, i, text) for i, text in enumerate(["One.", "Two.", "Three."])]
    indices = [0, 1, 2]
    marked = format_chunk(indices, segments)
    assert marked.startswith("[[1]] One.")
    parsed = parse_marked("[[1]] Один.\n[[2]] Два.\n[[3]] Три.", 3)
    assert parsed == ["Один.", "Два.", "Три."]


def test_parse_marked_rejects_incomplete():
    assert parse_marked("[[1]] Один.\n[[3]] Три.", 3) is None
    assert parse_marked("без маркеров", 3) is None
    assert parse_marked("[[1]] Один.\n[[1]] Два.", 2) is None


def test_blocks_with_code_are_left_untouched(tmp_path):
    from ebooklib import epub

    book = epub.EpubBook()
    book.set_identifier("code-book")
    book.set_title("Code Book")
    book.set_language("en")
    chapter = epub.EpubHtml(title="Code", file_name="ch1.xhtml", lang="en")
    chapter.content = (
        "<h1>Code</h1>"
        "<p>Run the installer.</p>"
        "<p>Then type <code>make install</code> in the shell.</p>"
        "<pre><code>result = run()\nprint(result)</code></pre>"
        "<ul><li>Press <kbd>Enter</kbd></li><li>Plain item</li></ul>"
    )
    book.add_item(chapter)
    book.toc = (chapter,)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", chapter]
    source = tmp_path / "code.epub"
    epub.write_epub(str(source), book)

    document = EpubDocument(source)
    target = document.chapters[0]
    assert target.texts() == ["Code", "Run the installer.", "Plain item"]

    target.apply(["Код", "Запустите установщик.", "Обычный пункт"])
    output = document.save(tmp_path / "out.epub")

    reloaded = EpubDocument(output)
    assert reloaded.chapters[0].texts() == ["Код", "Запустите установщик.", "Обычный пункт"]
    soup = reloaded.chapters[0].soup
    assert soup.find("code").get_text() == "make install"
    assert " ".join(soup.find("pre").get_text().split()) == "result = run() print(result)"
    assert soup.find("kbd").get_text() == "Enter"
    paragraph = next(p for p in soup.find_all("p") if p.find("code"))
    assert " ".join(paragraph.get_text().split()) == "Then type make install in the shell."
