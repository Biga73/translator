from __future__ import annotations

import zipfile
from pathlib import Path

from lxml import etree

import pytest

from translator.documents.docx import DocxDocument, inline_signature
from translator.documents.loader import load_document, output_path, read_metadata
from translator.quality.audit import audit_books

NS = (
    'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
    'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
    'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"'
)

DOCUMENT = f"""<w:document {NS}><w:body>
<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Chapter One</w:t></w:r></w:p>
<w:p><w:r><w:t>Hello </w:t></w:r><w:r><w:rPr><w:b/></w:rPr><w:t>World</w:t></w:r><w:r><w:t> again</w:t></w:r></w:p>
<w:p><w:r><w:t>Visit </w:t></w:r><w:hyperlink r:id="rId1"><w:r><w:t>site</w:t></w:r></w:hyperlink></w:p>
<w:p><w:pPr><w:pStyle w:val="Code"/></w:pPr><w:r><w:t>print("hi")</w:t></w:r></w:p>
<w:tbl><w:tr><w:tc><w:p><w:r><w:t>Cell text</w:t></w:r></w:p></w:tc></w:tr></w:tbl>
<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Chapter Two</w:t></w:r></w:p>
<w:p><w:r><w:t>Last line</w:t></w:r></w:p>
<w:p><w:r><w:t>Area </w:t></w:r><m:oMath><m:r><m:t>x</m:t></m:r></m:oMath></w:p>
<w:sectPr/></w:body></w:document>"""

STYLES = f"""<w:styles {NS}>
<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/></w:style>
<w:style w:type="paragraph" w:styleId="Code"><w:name w:val="Code"/></w:style>
</w:styles>"""

CORE = (
    '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/'
    'metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/">'
    "<dc:title>Manual</dc:title><dc:creator>Tech Writer</dc:creator>"
    "</cp:coreProperties>"
)

CONTENT_TYPES = (
    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
    '<Default Extension="xml" ContentType="application/xml"/></Types>'
)


def write_docx(path: Path, document: str = DOCUMENT) -> Path:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", CONTENT_TYPES)
        archive.writestr("word/document.xml", document)
        archive.writestr("word/styles.xml", STYLES)
        archive.writestr("docProps/core.xml", CORE)
    return path


def test_docx_metadata_is_read_from_core_xml(tmp_path):
    source = write_docx(tmp_path / "manual.docx")
    assert read_metadata(source) == ("Manual", "Tech Writer")


def test_docx_splits_by_heading_and_skips_code(tmp_path):
    document = DocxDocument(write_docx(tmp_path / "manual.docx"))
    assert document.metadata("title") == "Manual"
    assert document.metadata("creator") == "Tech Writer"
    assert [chapter.title for chapter in document.chapters] == ["Chapter One", "Chapter Two"]
    assert document.chapters[1].texts() == ["Chapter Two", "Last line", "Area ⟦1⟧"]
    assert "print" not in " ".join(document.chapters[0].texts())


def test_docx_translation_keeps_formatting_and_links(tmp_path):
    source = write_docx(tmp_path / "manual.docx")
    document = DocxDocument(source)
    translations = [
        ["Глава первая", "Привет ⟦1⟧мир⟦/1⟧ снова", "Посетите ⟦1⟧сайт⟦/1⟧", "Текст ячейки"],
        ["Глава вторая", "Последняя строка", "Площадь ⟦1⟧"],
    ]
    for chapter, blocks in zip(document.chapters, translations):
        chapter.apply(blocks)

    output = tmp_path / "manual.ru.docx"
    document.save(output)

    with zipfile.ZipFile(output) as archive:
        xml = archive.read("word/document.xml").decode("utf-8")
    assert "⟦" not in xml and "⟧" not in xml
    assert "<w:b/>" in xml
    assert 'r:id="rId1"' in xml
    assert 'print("hi")' in xml
    assert "<m:oMath>" in xml

    reloaded = load_document(output)
    assert reloaded.chapters[0].texts()[1] == "Привет ⟦1⟧мир⟦/1⟧ снова"


def test_docx_mixed_run_translates_text_around_service_nodes(tmp_path):
    """Run с текстом и табуляцией не прячется целиком: читаемое переводится,
    служебное переносится. Раньше «Left⟦tab⟧right» оставалось в книге исходником.
    """
    document = f"""<w:document {NS}><w:body>
<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Chapter</w:t></w:r></w:p>
<w:p><w:r><w:t>Left</w:t><w:tab/><w:t>right</w:t></w:r><w:r><w:t> tail</w:t></w:r></w:p>
<w:sectPr/></w:body></w:document>"""
    source = write_docx(tmp_path / "mixed.docx", document)
    book = DocxDocument(source)
    chapter = book.chapters[0]
    assert chapter.texts() == ["Chapter", "Left⟦1⟧right tail"]

    chapter.apply(["Глава", "Слева⟦1⟧справа хвост"])
    output = tmp_path / "mixed.ru.docx"
    book.save(output)

    with zipfile.ZipFile(output) as archive:
        xml = archive.read("word/document.xml").decode("utf-8")
    assert "Left" not in xml and "right" not in xml
    assert "Слева" in xml and "справа" in xml
    assert "<w:tab/>" in xml


def test_docx_multiformat_link_keeps_every_run(tmp_path):
    """Ссылка из двух run (жирный и курсив) не перезаписывается первым rPr,
    а якорная ссылка входит в шаблон наравне с r:id.
    """
    document = f"""<w:document {NS}><w:body>
<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Chapter</w:t></w:r></w:p>
<w:p><w:r><w:t>See </w:t></w:r><w:hyperlink r:id="rId1"><w:r><w:rPr><w:b/></w:rPr><w:t>bold</w:t></w:r><w:r><w:rPr><w:i/></w:rPr><w:t>italic</w:t></w:r></w:hyperlink><w:r><w:t> and </w:t></w:r><w:hyperlink w:anchor="top"><w:r><w:t>anchor</w:t></w:r></w:hyperlink></w:p>
<w:sectPr/></w:body></w:document>"""
    source = write_docx(tmp_path / "links.docx", document)
    book = DocxDocument(source)
    chapter = book.chapters[0]
    # Кусок с rPr ссылки едет как текст внутри её маркеров: формат у неё
    # тот же, что у самой ссылки; курсив — свой узел.
    assert chapter.texts()[1] == "See ⟦1⟧bold⟦2⟧italic⟦/2⟧⟦/1⟧ and ⟦3⟧anchor⟦/3⟧"

    chapter.apply([
        "Глава",
        "См. ⟦1⟧жирный⟦2⟧курсив⟦/2⟧⟦/1⟧ и ⟦3⟧якорь⟦/3⟧",
    ])
    output = tmp_path / "links.ru.docx"
    book.save(output)

    reloaded = load_document(output)
    assert reloaded.chapters[0].texts()[1] == "См. ⟦1⟧жирный⟦2⟧курсив⟦/2⟧⟦/1⟧ и ⟦3⟧якорь⟦/3⟧"
    with zipfile.ZipFile(output) as archive:
        xml = archive.read("word/document.xml").decode("utf-8")
    assert 'r:id="rId1"' in xml and 'w:anchor="top"' in xml
    # Внутри ссылки два run: сначала жирный, потом курсив.
    assert xml.index("<w:b/>") < xml.index("<w:i/>")


def test_docx_signature_distinguishes_link_targets():
    """r:id живёт в пространстве R, якорь — в W: раньше оба искались в W и все
    ссылки выглядели одинаково, так что аудит не видел потерю цели."""
    W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    paragraph = (
        f'<w:p xmlns:w="{W}" xmlns:r="http://schemas.openxmlformats.org/'
        'officeDocument/2006/relationships">{}</w:p>'
    )
    first = etree.fromstring(
        paragraph.format('<w:hyperlink r:id="rId1"><w:r><w:t>a</w:t></w:r></w:hyperlink>')
    )
    second = etree.fromstring(
        paragraph.format('<w:hyperlink r:id="rId2"><w:r><w:t>a</w:t></w:r></w:hyperlink>')
    )
    anchor = etree.fromstring(
        paragraph.format('<w:hyperlink w:anchor="top"><w:r><w:t>a</w:t></w:r></w:hyperlink>')
    )
    sig1 = inline_signature(first)
    assert inline_signature(second) != sig1
    assert inline_signature(anchor) != sig1
    assert sig1 == (("link", "rId1"),)


def test_docx_audit_reports_lost_link_target(tmp_path):
    """Ссылка, указавшая на чужой адрес, — замечание, а не косметика."""
    document = f"""<w:document {NS}><w:body>
<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Chapter</w:t></w:r></w:p>
<w:p><w:r><w:t>Go to </w:t></w:r><w:hyperlink r:id="rId1"><w:r><w:t>first</w:t></w:r></w:hyperlink><w:r><w:t> or </w:t></w:r><w:hyperlink r:id="rId2"><w:r><w:t>second</w:t></w:r></w:hyperlink></w:p>
<w:sectPr/></w:body></w:document>"""
    source = write_docx(tmp_path / "links.docx", document)
    book = DocxDocument(source)
    chapter = book.chapters[0]
    chapter.apply([
        "Глава",
        "Иди в ⟦1⟧первую⟦/1⟧ или ⟦2⟧вторую⟦/2⟧",
    ])
    output = tmp_path / "links.ru.docx"
    book.save(output)

    report = audit_books(source, output)
    assert not [f for f in report.findings if f.kind == "inline-разметка"]

    # Переводчик-«старик» сплющил обе ссылки в одну: вторая ссылка ушла
    # на адрес первой. Сигнатура обязана это увидеть.
    damaged = tmp_path / "links.broken.docx"
    with zipfile.ZipFile(output) as archive, zipfile.ZipFile(
        damaged, "w", zipfile.ZIP_DEFLATED
    ) as target:
        for name in archive.namelist():
            payload = archive.read(name)
            if name == "word/document.xml":
                payload = payload.replace(b'r:id="rId2"', b'r:id="rId1"')
            target.writestr(name, payload)

    report = audit_books(source, damaged)
    findings = [f for f in report.findings if f.kind == "inline-разметка"]
    assert findings and findings[0].severity == "error"


def test_docx_save_checks_the_container_before_publishing(tmp_path, monkeypatch):
    """Запись отвечает «успешно» и про обрезанный архив: готовый файл проверяется чтением."""
    source = write_docx(tmp_path / "manual.docx")
    document = DocxDocument(source)
    output = tmp_path / "manual.ru.docx"
    output.write_bytes(b"previous-docx")
    real_writestr = zipfile.ZipFile.writestr

    def skipping(self, name, data, *args, **kwargs):
        if name == "word/styles.xml":
            return
        real_writestr(self, name, data, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "writestr", skipping)
    with pytest.raises(ValueError):
        document.save(output)

    assert output.read_bytes() == b"previous-docx"
    assert [item.name for item in tmp_path.iterdir() if item.name.startswith(".")] == []


def test_docx_audit_does_not_report_formatting_or_structure(tmp_path):
    source = write_docx(tmp_path / "manual.docx")
    document = DocxDocument(source)
    for chapter in document.chapters:
        chapter.apply([text for text in chapter.texts()])
    output = tmp_path / "manual.ru.docx"
    document.save(output)

    report = audit_books(source, output)
    kinds = {finding.kind for finding in report.findings}
    assert "структура" not in kinds
    assert "inline-разметка" not in kinds
    assert "маркеры" not in kinds


def test_docx_literal_markers_survive_and_empty_answer_is_refused(tmp_path):
    """«【1】» в абзаце — текст документа, а пустой ответ не должен обнулять абзац."""
    document = f"""<w:document {NS}><w:body>
<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Chapter</w:t></w:r></w:p>
<w:p><w:r><w:t>See 【1】 about </w:t></w:r><w:r><w:rPr><w:b/></w:rPr><w:t>x</w:t></w:r></w:p>
<w:p><w:r><w:t>Sources: [[1]] and [[2]].</w:t></w:r></w:p>
<w:sectPr/></w:body></w:document>"""
    source = write_docx(tmp_path / "citations.docx", document)
    book = DocxDocument(source)
    chapter = book.chapters[0]
    assert chapter.texts() == [
        "Chapter",
        "See 【1】 about ⟦1⟧x⟦/1⟧",
        "Sources: [[1]] and [[2]].",
    ]

    chapter.replace_block(1, "См. 【1】 про ⟦1⟧икс⟦/1⟧")
    chapter.replace_block(1, "⟦1⟧⟦/1⟧")
    chapter.replace_block(2, "Источники: [[1]] и [[2]].")
    output = tmp_path / "citations.ru.docx"
    book.save(output)

    reloaded = load_document(output)
    # Второй абзац остался переводным: пустой перевод не убрал узел из главы.
    assert reloaded.chapters[0].texts() == [
        "Chapter",
        "См. 【1】 про ⟦1⟧икс⟦/1⟧",
        "Источники: [[1]] и [[2]].",
    ]
    with zipfile.ZipFile(output) as archive:
        xml = archive.read("word/document.xml").decode("utf-8")
    assert "<w:b/>" in xml


def test_docx_output_path_keeps_format(tmp_path):
    assert output_path(tmp_path / "manual.docx", "uk").name == "manual.uk.docx"
    assert output_path(tmp_path / "book.epub", "ru").name == "book.ru.epub"


def test_unsupported_format_is_rejected(tmp_path):
    path = tmp_path / "book.txt"
    path.write_text("hi", encoding="utf-8")
    with pytest.raises(ValueError):
        load_document(path)
