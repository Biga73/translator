from __future__ import annotations

import zipfile
from pathlib import Path

from lxml import etree
import pytest

from translator.documents import archive
from translator.documents.archive import check_zip_archive, parse_xml
from translator.documents.docx import DocxDocument
from translator.documents.epub import EpubDocument

NS = (
    'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
    'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
)

DOCUMENT = f"""<w:document {NS}><w:body>
<w:p><w:r><w:t>Chapter</w:t></w:r></w:p>
<w:sectPr/></w:body></w:document>"""

STYLES = f"""<w:styles {NS}><w:style w:type="paragraph" w:styleId="Normal">
<w:name w:val="Normal"/></w:style></w:styles>"""

CORE = (
    '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/'
    'metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/">'
    "<dc:title>Bomb</dc:title></cp:coreProperties>"
)

CONTENT_TYPES = (
    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
    '<Default Extension="xml" ContentType="application/xml"/></Types>'
)


def write_docx(path: Path, extra: dict[str, bytes] | None = None) -> Path:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", CONTENT_TYPES)
        zf.writestr("word/document.xml", DOCUMENT)
        zf.writestr("word/styles.xml", STYLES)
        zf.writestr("docProps/core.xml", CORE)
        for name, payload in (extra or {}).items():
            zf.writestr(name, payload)
    return path


def test_ratio_bomb_is_caught(tmp_path):
    """12 МиБ нулей в маленьком архиве: коэффициент сжатия виден в метаданных."""
    bomb = tmp_path / "bomb.docx"
    write_docx(bomb, {"word/media/zero.bin": b"\0" * (12 * 1024 * 1024)})
    with pytest.raises(ValueError, match="коэффициент"):
        check_zip_archive(bomb, "DOCX")
    with pytest.raises(ValueError, match="коэффициент"):
        DocxDocument(bomb)


def test_total_size_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(archive, "MAX_UNCOMPRESSED", 1024)
    big = tmp_path / "big.docx"
    with zipfile.ZipFile(big, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", DOCUMENT)
        zf.writestr("word/big.xml", "x" * 4096)
    with pytest.raises(ValueError, match="суммарный размер"):
        check_zip_archive(big, "DOCX")


def test_entry_count_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(archive, "MAX_ENTRIES", 2)
    many = tmp_path / "many.docx"
    with zipfile.ZipFile(many, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("a.xml", "<a/>")
        zf.writestr("b.xml", "<b/>")
        zf.writestr("c.xml", "<c/>")
    with pytest.raises(ValueError, match="частей 3"):
        check_zip_archive(many, "DOCX")


def test_duplicate_names_rejected(tmp_path):
    """Word не пишет дубликаты имён; словарь сборки молча оставил бы последний."""
    dup = tmp_path / "dup.docx"
    with zipfile.ZipFile(dup, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", DOCUMENT)
        zf.writestr("word/document.xml", DOCUMENT)
    with pytest.raises(ValueError, match="две части word/document.xml"):
        check_zip_archive(dup, "DOCX")


def test_bad_zip_names_format(tmp_path):
    garbage = tmp_path / "broken.epub"
    garbage.write_bytes(b"this is not a zip")
    with pytest.raises(ValueError, match="EPUB — не zip-архив"):
        check_zip_archive(garbage, "EPUB")
    with pytest.raises(ValueError, match="EPUB — не zip-архив"):
        EpubDocument(garbage)


def test_valid_archive_passes(tmp_path):
    good = tmp_path / "good.docx"
    write_docx(good)
    check_zip_archive(good, "DOCX")
    assert DocxDocument(good).metadata("title") == "Bomb"


def test_parse_xml_does_not_expand_entities():
    assert parse_xml(b"<x>a&amp;b</x>").text == "a&b"
    root = parse_xml(b"""<!DOCTYPE x [<!ENTITY e "boom">]><x>&e;</x>""")
    assert "boom" not in etree.tostring(root).decode("utf-8")
