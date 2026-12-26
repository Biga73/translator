from __future__ import annotations

import zipfile
from pathlib import Path

from .archive import check_zip_archive, parse_xml
from .docx import CORE_XML, DocxDocument, inline_signature as docx_inline_signature, paragraph_text
from .epub import EpubDocument

SUPPORTED = {".epub", ".docx"}


def _first_text(root, name: str) -> str:
    values = root.xpath(f"//*[local-name()='{name}']/text()")
    for value in values:
        text = str(value).strip()
        if text:
            return text
    return ""


def _epub_metadata(path: Path) -> tuple[str, str]:
    check_zip_archive(path, "EPUB")
    with zipfile.ZipFile(path) as archive:
        container = parse_xml(archive.read("META-INF/container.xml"))
        rootfiles = container.xpath("//*[local-name()='rootfile']/@full-path")
        if not rootfiles:
            raise ValueError("В EPUB нет OPF-манифеста")
        opf = parse_xml(archive.read(rootfiles[0]))
    return _first_text(opf, "title"), _first_text(opf, "creator")


def _docx_metadata(path: Path) -> tuple[str, str]:
    check_zip_archive(path, "DOCX")
    with zipfile.ZipFile(path) as archive:
        root = parse_xml(archive.read(CORE_XML))
    return _first_text(root, "title"), _first_text(root, "creator")


def read_metadata(path: str | Path) -> tuple[str, str]:
    """Заголовок и автор без разбора глав: библиотеке хватает OPF/core.xml."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".epub":
        return _epub_metadata(path)
    if suffix == ".docx":
        return _docx_metadata(path)
    raise ValueError(f"Поддерживаются только EPUB и DOCX: {path}")


def load_document(path: str | Path):
    suffix = Path(path).suffix.lower()
    if suffix == ".epub":
        return EpubDocument(path)
    if suffix == ".docx":
        return DocxDocument(path)
    raise ValueError(f"Поддерживаются только EPUB и DOCX: {path}")


def output_suffix(source: str | Path) -> str:
    suffix = Path(source).suffix.lower()
    return suffix if suffix in SUPPORTED else ".epub"


def output_path(source: str | Path, target_lang: str) -> Path:
    path = Path(source)
    return path.with_name(f"{path.stem}.{target_lang}{output_suffix(path)}")


def is_supported(path: str | Path) -> bool:
    return Path(path).suffix.lower() in SUPPORTED


def element_name(element) -> str:
    name = getattr(element, "name", None)
    if isinstance(name, str):
        return name
    tag = getattr(element, "tag", "")
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def element_text(element) -> str:
    if hasattr(element, "get_text"):
        return element.get_text(" ", strip=True)
    return paragraph_text(element)


# Типографика, а не содержимое: retail-EPUB пачками обёртывают текст в span с
# классом. Модели такие обёртки часто не возвращают, и если считать это
# замечанием, вкладка «Качество» тонет в сотнях строк на книгу (замер: Paradox 91,
# Crone 84, Sea of Tranquility 42 различий только по span) — при том что текст
# абзаца остаётся полным. Теряем в сравнении только обёртку.
PRESENTATIONAL_TAGS = {"span", "small"}


def inline_signature(element) -> tuple:
    if hasattr(element, "find_all"):
        # Все теги, а не только выделение: пустой узел без разметки — косметика,
        # пропавшая картинка или ссылка — уже потеря содержимого абзаца.
        tags = element.find_all(
            lambda tag: tag.name not in ("script", "style")
            and tag.name not in PRESENTATIONAL_TAGS
        )
        return tuple(
            (tag.name, str(tag.get("href") or "")) for tag in tags
        )
    return docx_inline_signature(element)
