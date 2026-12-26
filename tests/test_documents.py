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


def test_mixed_content_parent_is_recorded_as_uncovered(tmp_path):
    path = write_xhtml_book(
        tmp_path / "nested.epub",
        "<ul><li>Intro text<ul><li>Nested item</li></ul></li></ul>"
        "<p>Ordinary paragraph.</p>",
    )

    document = EpubDocument(path)
    # Вложенный пункт извлекается, родитель — нет; его собственный текст остаётся
    # в книге английским, и правка его не найдёт. Считаем это явно.
    assert document.chapters[0].texts() == ["Nested item", "Ordinary paragraph."]
    assert document.chapters[0].uncovered == [("li", len("Intro text"))]


def test_plain_list_has_no_uncovered_text(sample_epub):
    document = EpubDocument(sample_epub)
    assert [chapter.uncovered for chapter in document.chapters] == [[], []]


def write_xhtml_book(path, html: str):
    from ebooklib import epub

    book = epub.EpubBook()
    book.set_identifier("coverage-book")
    book.set_title("Coverage Book")
    book.set_language("en")
    chapter = epub.EpubHtml(title="Chapter", file_name="ch1.xhtml", lang="en")
    chapter.content = html
    book.add_item(chapter)
    book.toc = (chapter,)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", chapter]
    epub.write_epub(str(path), book)
    return path


def test_paragraph_inside_listing_is_not_translated(tmp_path):
    """`<p>` внутри `<pre>` — всё ещё листинг: сверяется не только потомок, но и предок."""
    path = write_xhtml_book(
        tmp_path / "listing.epub",
        "<pre><p>print(1)</p></pre><p>Ordinary paragraph.</p>",
    )
    document = EpubDocument(path)
    assert [chapter.texts() for chapter in document.chapters] == [["Ordinary paragraph."]]
    # Листинг не переводится намеренно — в покрытии его быть не должно.
    assert document.chapters[0].uncovered == []


def test_loose_text_outside_blocks_is_recorded(tmp_path):
    """Текст, висящий вне блочного тега, перевод не возьмёт — это видно в покрытии."""
    path = write_xhtml_book(
        tmp_path / "loose.epub",
        "<div>Loose words between chapters.<p>Ordinary paragraph.</p></div>",
    )
    document = EpubDocument(path)
    assert [chapter.texts() for chapter in document.chapters] == [["Ordinary paragraph."]]
    assert document.chapters[0].uncovered == [
        ("вне блока (div)", len("Loose words between chapters."))
    ]


def test_text_around_inline_code_is_recorded(tmp_path):
    """Блок с кодом внутри не переводится целиком — и его слова уходят в покрытие."""
    path = write_xhtml_book(
        tmp_path / "inline-code.epub",
        "<p>Press <code>Ctrl</code> to continue.</p><p>Ordinary paragraph.</p>",
    )
    document = EpubDocument(path)
    assert [chapter.texts() for chapter in document.chapters] == [["Ordinary paragraph."]]
    # Сам `Ctrl` не потеря: код не переводится сознательно.
    assert document.chapters[0].uncovered == [("p", len("Press") + len("to continue."))]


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


def write_raw_epub(path, files: dict[str, bytes]):
    """EPUB с точными байтами XHTML: ebooklib-запись пересобрала бы главы."""
    opf = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="uid">'
        '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
        '<dc:identifier id="uid">urn:uuid:raw</dc:identifier>'
        "<dc:title>Raw Book</dc:title><dc:language>en</dc:language>"
        '<meta property="dcterms:modified">2026-01-01T00:00:00Z</meta></metadata>'
        "<manifest>"
        '<item id="css" href="style.css" media-type="text/css"/>'
        '<item id="ch_b" href="text/b.xhtml" media-type="application/xhtml+xml"/>'
        '<item id="ch_a" href="text/a.xhtml" media-type="application/xhtml+xml"/>'
        '<item id="loose" href="text/loose.xhtml" media-type="application/xhtml+xml"/>'
        '<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>'
        "</manifest>"
        '<spine><itemref idref="ch_a"/><itemref idref="ch_b" linear="no"/></spine>'
        "</package>"
    )
    import zipfile

    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr(
            "META-INF/container.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            '<rootfiles><rootfile full-path="OEBPS/content.opf" '
            'media-type="application/oebps-package+xml"/></rootfiles></container>',
        )
        zf.writestr("OEBPS/content.opf", opf)
        zf.writestr("OEBPS/nav.xhtml", RAW_NAV)
        zf.writestr("OEBPS/style.css", b"body { color: navy; }")
        for name, data in files.items():
            zf.writestr(f"OEBPS/{name}", data)
    return path


RAW_NAV = (
    '<?xml version="1.0" encoding="utf-8"?>'
    '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
    "<head><title>Nav</title></head><body>"
    '<nav epub:type="toc"><ol><li><a href="text/a.xhtml">A</a></li>'
    '<li><a href="text/b.xhtml">B</a></li></ol></nav></body></html>'
).encode("utf-8")

RAW_CHAPTER_A = (
    '<?xml version="1.0" encoding="utf-8"?>'
    "<!DOCTYPE html>"
    '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" lang="en">'
    "<head><title>Chapter A</title>"
    '<link rel="stylesheet" type="text/css" href="../style.css"/></head>'
    '<body id="main-body" class="chapter" epub:type="chapter">'
    "<!-- epub comment in body -->"
    "<p>Alpha paragraph.</p>"
    '<p>Second <a href="b.xhtml#frag">anchor link</a> paragraph.</p>'
    "</body></html>"
).encode("utf-8")

RAW_CHAPTER_B = (
    '<?xml version="1.0" encoding="utf-8"?>'
    '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>Chapter B</title></head>'
    "<body><p>Beta paragraph.</p></body></html>"
).encode("utf-8")

RAW_LOOSE = (
    '<?xml version="1.0" encoding="utf-8"?>'
    '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>Loose</title></head>'
    "<body><p>Loose page outside spine.</p></body></html>"
).encode("utf-8")


def raw_chapter_files():
    return {
        "text/a.xhtml": RAW_CHAPTER_A,
        "text/b.xhtml": RAW_CHAPTER_B,
        "text/loose.xhtml": RAW_LOOSE,
    }


def test_chapters_follow_spine_order(tmp_path):
    """Порядок manifest расходится со spine — главы идут по чтению, не по manifest."""
    path = write_raw_epub(tmp_path / "order.epub", raw_chapter_files())
    document = EpubDocument(path)
    # manifest: b, a, loose; spine: a, b; вне spine — loose в конце
    assert [chapter.name for chapter in document.chapters] == [
        "text/a.xhtml",
        "text/b.xhtml",
        "text/loose.xhtml",
    ]
    assert document.chapters[0].texts() == [
        "Alpha paragraph.",
        "Second ⟦1⟧anchor link⟦/1⟧ paragraph.",
    ]


def test_untouched_chapters_are_written_byte_identical(tmp_path):
    import zipfile

    path = write_raw_epub(tmp_path / "raw.epub", raw_chapter_files())
    document = EpubDocument(path)
    output = document.save(tmp_path / "out.epub")
    with zipfile.ZipFile(output) as zf:
        for name, raw in raw_chapter_files().items():
            # ebooklib пишет документы в своём каталоге EPUB/, главы — по href
            assert zf.read(f"EPUB/{name}") == raw, name


def test_changed_chapter_keeps_head_body_attributes_and_comment(tmp_path):
    """Пересборка ebooklib теряла head (стили!) и атрибуты body даже без перевода."""
    import zipfile

    path = write_raw_epub(tmp_path / "raw.epub", raw_chapter_files())
    document = EpubDocument(path)
    document.chapters[0].replace_block(0, "Альфа-абзац.")
    output = document.save(tmp_path / "out.epub")
    with zipfile.ZipFile(output) as zf:
        data = zf.read("EPUB/text/a.xhtml").decode("utf-8")
        assert zf.read("EPUB/text/b.xhtml") == RAW_CHAPTER_B
    assert "Альфа-абзац." in data
    assert "<title>Chapter A</title>" in data
    assert "stylesheet" in data
    assert 'id="main-body"' in data
    assert 'epub:type="chapter"' in data
    assert "epub comment" in data
    assert "<!DOCTYPE" in data


def test_title_prefers_body_heading_over_head_title(tmp_path):
    path = write_raw_epub(tmp_path / "raw.epub", raw_chapter_files())
    document = EpubDocument(path)
    assert document.chapters[0].title == "Chapter A"
    # у главы без заголовочного тега в теле срабатывает <title> из head
    assert document.chapters[1].title == "Chapter B"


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


def test_oversized_block_becomes_its_own_chunk():
    """Блок длиннее max_chars не выбрасывается и не разбивается по элементам:
    он идёт чанком из одного блока. Элемент книги обязан остаться одним
    (инвариант 1); не поместившийся в окно слота — режется текстом кусками,
    но это забота раннера, не чанкера."""
    giant = Segment(0, 0, "word " * 2500)
    small = Segment(0, 1, "A short sentence.")
    chunks = chunk_indices([0, 1], [giant, small], max_chars=3000, max_blocks=24)
    assert chunks == [[0], [1]]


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


def test_literal_markers_midline_stay_in_the_answer():
    """«[[1]]» серединой строки — номер сноски в тексте книги, а не маркер чанка."""
    segments = [
        Segment(0, 0, "Sources: [[1]] and [[2]]."),
        Segment(0, 1, "A plain paragraph."),
    ]
    marked = format_chunk([0, 1], segments)
    assert marked == "[[1]] Sources: [[1]] and [[2]].\n[[2]] A plain paragraph."
    assert parse_marked("[[1]] Источники: [[1]] и [[2]].\n[[2]] Обычный абзац.", 2) == [
        "Источники: [[1]] и [[2]].",
        "Обычный абзац.",
    ]


def test_parse_marked_is_anchored_to_line_starts():
    # Свободный поиск разложил бы переводы чужих блоков по нашим: однострочный
    # ответ не разбирается и уходит на перевод по одному блоку.
    assert parse_marked("[[1]] Раз. [[2]] Два.", 2) is None
    assert parse_marked("[[1]] Раз.\n[[2]] Два. И ещё [[2]] ссылка.", 2) == [
        "Раз.",
        "Два. И ещё [[2]] ссылка.",
    ]


def test_parse_marked_tolerates_a_short_preamble():
    assert parse_marked("Вот перевод:\n[[1]] Раз.\n[[2]] Два.", 2) == ["Раз.", "Два."]


def test_parse_marked_rejects_text_before_the_markers():
    # Целая фраза до первого маркера — модель сдвинула нумерацию: такой ответ
    # разложил бы переводы по чужим блокам, поэтому он уходит на фолбэк.
    lead = "Это перевод первого блока, а вот второй блок целиком переведён."
    assert parse_marked(f"{lead}\n[[1]] Раз.\n[[2]] Два.", 2) is None


def test_empty_translation_keeps_the_block_and_the_numbers(sample_epub, tmp_path):
    """Блок без видимого текста не выпадает из следующего извлечения (инвариант 1)."""
    document = EpubDocument(sample_epub)
    chapter = document.chapters[0]
    chapter.replace_block(1, "⟦1⟧⟦/1⟧")
    assert chapter.elements[1].get_text() == "Hello world."

    output = document.save(tmp_path / "out.epub")
    reloaded = EpubDocument(output)
    assert len(reloaded.chapters[0].elements) == len(chapter.elements)
    assert reloaded.chapters[0].texts()[1] == "Hello ⟦1⟧world⟦/1⟧."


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
