from __future__ import annotations

import os
import re
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from lxml import etree

from .inline import (
    InlineMismatch,
    Template,
    normalize_tokens,
    strip_tokens,
    visible,
)

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
DC = "http://purl.org/dc/elements/1.1/"
DOCUMENT_XML = "word/document.xml"
STYLES_XML = "word/styles.xml"
CORE_XML = "docProps/core.xml"

CODE_STYLES = (
    "code",
    "sourcecode",
    "source code",
    "htmlpreformatted",
    "preformatted",
    "plain text",
    "listing",
    "код",
    "листинг",
    "факультатив",
)
CODE_FONTS = {
    "courier",
    "courier new",
    "consolas",
    "lucida console",
    "menlo",
    "monaco",
    "cascadia mono",
    "cascadia code",
    "source code pro",
    "fira code",
    "jetbrains mono",
}
TOC_STYLES = ("toc", "оглавлен")
# Служебные элементы без текста: их переносим как есть, чтобы не терять
# закладки, комментарии и объекты.
OPAQUE_LOCAL = {
    "drawing",
    "object",
    "pict",
    "tab",
    "br",
    "cr",
    "footnoteReference",
    "endnoteReference",
    "commentReference",
    "bookmarkStart",
    "bookmarkEnd",
    "commentRangeStart",
    "commentRangeEnd",
    "oMath",
    "oMathPara",
}
DROP_LOCAL = {"proofErr", "permStart", "permEnd", "lastRenderedPageBreak"}


def qn(tag: str) -> str:
    return f"{{{W}}}{tag.split(':', 1)[-1]}"


def local(tag) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


@dataclass
class DocxNode:
    kind: str
    rpr: object = None
    hyperlink: object = None
    element: object = None


@dataclass
class DocxTemplate(Template):
    base_rpr: object = None
    docx_nodes: dict[int, DocxNode] = field(default_factory=dict)

    def ids(self):
        # У DOCX узлы живут в своём словаре: `nodes` унаследован, но пуст.
        return self.docx_nodes


@dataclass
class DocxChapter:
    name: str
    title: str
    elements: list
    templates: list[DocxTemplate] = field(default_factory=list)

    def texts(self) -> list[str]:
        return [template.text for template in self.templates]

    def replace_block(
        self, index: int, translated: str, template: DocxTemplate | None = None
    ) -> None:
        template = template or self.templates[index]
        if not visible(translated, template.literals()):
            # Абзац без видимого текста выпадает из следующего извлечения, и
            # номера остальных абзацев съезжают — см. Chapter.replace_block.
            return
        try:
            rebuild_paragraph(self.elements[index], translated, template)
        except InlineMismatch:
            rebuild_paragraph(
                self.elements[index],
                strip_tokens(translated, template.literals()),
                template,
                plain=True,
            )

    def apply(self, translations: list[str]) -> None:
        if len(translations) != len(self.elements):
            raise ValueError(
                f"{self.name}: ожидалось {len(self.elements)} переводов, получено {len(translations)}"
            )
        for index, translated in enumerate(translations):
            self.replace_block(index, translated)


def paragraph_text(paragraph) -> str:
    parts = [
        node.text or ""
        for node in paragraph.iter(qn("w:t"))
        if node.text
    ]
    return _clean("".join(parts))


def _run_text(run) -> str:
    return "".join(node.text or "" for node in run.iter(qn("w:t")))


def _rpr(run):
    return run.find(qn("w:rPr"))


def _rpr_key(rpr) -> bytes:
    if rpr is None:
        return b""
    return etree.tostring(rpr)


def _has_opaque(run) -> bool:
    return any(local(child.tag) in OPAQUE_LOCAL for child in run)


def _format_key(rpr) -> tuple[str, ...]:
    if rpr is None:
        return ()
    names: list[str] = []
    if rpr.find(qn("w:b")) is not None:
        names.append("b")
    if rpr.find(qn("w:i")) is not None:
        names.append("i")
    if rpr.find(qn("w:u")) is not None:
        names.append("u")
    if rpr.find(qn("w:strike")) is not None:
        names.append("s")
    return tuple(names)


def inline_signature(paragraph) -> tuple:
    """Visible formatting roles in order, ignoring plain-run fragmentation."""
    roles = []
    for run in paragraph.iter(qn("w:r")):
        if not _run_text(run):
            continue
        role = _format_key(_rpr(run))
        if role:
            roles.append(role)
        if _has_opaque(run):
            roles.append(("object",))
    for link in paragraph.iter(qn("w:hyperlink")):
        roles.append(("link", str(link.get(qn("r:id")) or link.get("anchor") or "")))
    return tuple(roles)


class DocxDocument:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"Файл не найден: {self.path}")
        self._entries = self._read_entries()
        parser = etree.XMLParser(remove_blank_text=False, resolve_entities=False)
        try:
            self._root = etree.fromstring(self._entries[DOCUMENT_XML], parser)
        except KeyError as exc:
            raise ValueError(f"{self.path.name}: это не DOCX (нет {DOCUMENT_XML})") from exc
        except etree.XMLSyntaxError as exc:
            raise ValueError(f"{self.path.name}: битый {DOCUMENT_XML}: {exc}") from exc
        self._style_names = self._read_style_names()
        self.chapters = self._build_chapters()

    def _read_entries(self) -> dict[str, bytes]:
        try:
            with zipfile.ZipFile(self.path) as archive:
                return {name: archive.read(name) for name in archive.namelist()}
        except zipfile.BadZipFile as exc:
            raise ValueError(f"{self.path.name}: это не DOCX (не zip-архив)") from exc

    def _read_style_names(self) -> dict[str, str]:
        raw = self._entries.get(STYLES_XML)
        if not raw:
            return {}
        try:
            root = etree.fromstring(raw)
        except etree.XMLSyntaxError:
            return {}
        names: dict[str, str] = {}
        for style in root.iter(qn("w:style")):
            style_id = style.get(qn("w:styleId"))
            name = style.find(qn("w:name"))
            if style_id and name is not None:
                names[style_id] = str(name.get(qn("w:val")) or "").casefold()
        return names

    def _paragraph_style(self, paragraph) -> str:
        ppr = paragraph.find(qn("w:pPr"))
        if ppr is None:
            return ""
        style = ppr.find(qn("w:pStyle"))
        if style is None:
            return ""
        style_id = str(style.get(qn("w:val")) or "")
        return self._style_names.get(style_id, style_id).casefold()

    def _is_heading1(self, paragraph) -> bool:
        style = self._paragraph_style(paragraph)
        return style in {"heading 1", "heading1", "заголовок 1", "заголовок1"}

    def _is_code(self, paragraph) -> bool:
        style = self._paragraph_style(paragraph)
        if any(marker in style for marker in CODE_STYLES):
            return True
        fonts = []
        for run in paragraph.iter(qn("w:r")):
            if not _run_text(run):
                continue
            rpr = _rpr(run)
            node = rpr.find(qn("w:rFonts")) if rpr is not None else None
            fonts.append(str(node.get(qn("w:ascii")) or "").casefold() if node is not None else "")
        return bool(fonts) and all(font in CODE_FONTS for font in fonts)

    def _is_translatable(self, paragraph) -> bool:
        if not paragraph_text(paragraph):
            return False
        style = self._paragraph_style(paragraph)
        if any(marker in style for marker in TOC_STYLES):
            return False
        if paragraph.find(".//" + qn("w:instrText")) is not None:
            return False
        if paragraph.find(".//" + qn("w:fldSimple")) is not None:
            return False
        if paragraph.find(".//" + qn("w:ins")) is not None:
            return False
        if paragraph.find(".//" + qn("w:del")) is not None:
            return False
        if paragraph.find(".//" + qn("w:sdt")) is not None:
            return False
        if paragraph.find(".//" + qn("w:smartTag")) is not None:
            return False
        if self._is_code(paragraph):
            return False
        return True

    def _body_paragraphs(self, element) -> list:
        if element.tag == qn("w:p"):
            return [element]
        found = []
        for paragraph in element.iter(qn("w:p")):
            found.append(paragraph)
        return found

    def _chapter(self, index: int, title: str, paragraphs: list) -> DocxChapter | None:
        elements = [p for p in paragraphs if self._is_translatable(p)]
        if not elements:
            return None
        return DocxChapter(
            name=f"part{index}.docx",
            title=title or f"Часть {index}",
            elements=elements,
            templates=[build_docx_template(paragraph) for paragraph in elements],
        )

    def _build_chapters(self) -> list[DocxChapter]:
        body = self._root.find(qn("w:body"))
        if body is None:
            return []
        top = [child for child in body if isinstance(child.tag, str)]
        heading_paragraphs = [
            child for child in top if child.tag == qn("w:p") and self._is_heading1(child)
        ]
        title = self.metadata("title") or self.path.stem
        chapters: list[DocxChapter] = []

        if not heading_paragraphs:
            chapter = self._chapter(1, title, self._body_paragraphs(body))
            return [chapter] if chapter else []

        preamble: list = []
        current: list = []
        current_title = ""
        index = 0
        for child in top:
            if child.tag == qn("w:sectPr"):
                continue
            if child.tag == qn("w:p") and self._is_heading1(child):
                if current:
                    index += 1
                    chapter = self._chapter(index, current_title, current)
                    if chapter:
                        chapters.append(chapter)
                current = [child]
                current_title = paragraph_text(child) or title
                continue
            paragraphs = self._body_paragraphs(child)
            if current:
                current.extend(paragraphs)
            else:
                preamble.extend(paragraphs)
        if current:
            index += 1
            chapter = self._chapter(index, current_title, current)
            if chapter:
                chapters.append(chapter)
        if preamble:
            chapter = self._chapter(0, title, preamble)
            if chapter:
                chapters.insert(0, chapter)
        return chapters

    def metadata(self, name: str) -> str:
        raw = self._entries.get(CORE_XML)
        if not raw:
            return ""
        try:
            root = etree.fromstring(raw)
        except etree.XMLSyntaxError:
            return ""
        if name == "title":
            node = root.find(f"{{{DC}}}title")
        elif name in {"creator", "author"}:
            node = root.find(f"{{{DC}}}creator")
        else:
            node = None
        return (node.text or "").strip() if node is not None else ""

    def save(self, destination: str | Path) -> Path:
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        self._entries[DOCUMENT_XML] = etree.tostring(
            self._root, xml_declaration=True, encoding="UTF-8", standalone=True
        )
        handle, temporary = tempfile.mkstemp(
            prefix=f".{destination.stem}.", suffix=".docx", dir=destination.parent
        )
        os.close(handle)
        try:
            with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
                for name, payload in self._entries.items():
                    archive.writestr(name, payload)
            verify_docx(temporary, self._entries, self._root)
            os.replace(temporary, destination)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise
        return destination


def verify_docx(path: str | Path, entries: dict[str, bytes], root) -> None:
    """Контейнер читается с диска до публикации: zip «записался успешно» ещё не значит,
    что книга открылась. Проверка ловит обрезанный архив, потерянную часть и тело,
    в котором не досчитались абзацев; готовый файл при этом остаётся прежним.
    """
    with zipfile.ZipFile(path) as archive:
        damaged = archive.testzip()
        if damaged is not None:
            raise ValueError(f"DOCX: повреждена часть {damaged}")
        lost = set(entries) - set(archive.namelist())
        if lost:
            raise ValueError(f"DOCX: нет части {', '.join(sorted(lost))}")
        body = etree.fromstring(archive.read(DOCUMENT_XML))
    kept = len(body.findall(f".//{qn('w:p')}"))
    expected = len(root.findall(f".//{qn('w:p')}"))
    if kept != expected:
        raise ValueError(f"DOCX: в файле {kept} абзацев вместо {expected}")


def _collapse(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def _segment_text(paragraph) -> str:
    return _collapse("".join(node.text or "" for node in paragraph.iter(qn("w:t"))))


def _hyperlink_rpr(link):
    for run in link.iter(qn("w:r")):
        if _run_text(run):
            return _rpr(run)
    return None


def build_docx_template(paragraph) -> DocxTemplate:
    nodes: dict[int, DocxNode] = {}
    order: list[tuple[str, int]] = []
    parts: list[str] = []
    counter = 0
    base_rpr = None

    for run in paragraph.iter(qn("w:r")):
        if _run_text(run) and not _has_opaque(run):
            base_rpr = _rpr(run)
            break

    base_key = _rpr_key(base_rpr)

    def append_text(text: str) -> None:
        parts.append(_collapse(text))

    def add_opaque(element) -> None:
        nonlocal counter
        counter += 1
        nodes[counter] = DocxNode(kind="opaque", element=element)
        parts.append(f"⟦{counter}⟧")
        order.append(("", counter))

    for child in paragraph:
        name = local(child.tag)
        if name == "pPr" or name in DROP_LOCAL:
            continue
        if name == "hyperlink":
            if not _segment_text(child):
                add_opaque(child)
                continue
            counter += 1
            nodes[counter] = DocxNode(
                kind="link",
                rpr=_hyperlink_rpr(child),
                hyperlink=child,
            )
            parts.append(f"⟦{counter}⟧")
            order.append(("", counter))
            append_text(_segment_text(child))
            parts.append(f"⟦/{counter}⟧")
            order.append(("/", counter))
            continue
        if name == "r":
            text = _run_text(child)
            if not text or _has_opaque(child):
                add_opaque(child)
                continue
            rpr = _rpr(child)
            if _rpr_key(rpr) == base_key:
                append_text(text)
                continue
            counter += 1
            nodes[counter] = DocxNode(kind="format", rpr=rpr)
            parts.append(f"⟦{counter}⟧")
            order.append(("", counter))
            append_text(text)
            parts.append(f"⟦/{counter}⟧")
            order.append(("/", counter))
            continue
        if name in {"bookmarkStart", "bookmarkEnd", "commentRangeStart", "commentRangeEnd"}:
            add_opaque(child)
            continue
        if name in {"sdt", "smartTag", "ins", "del", "moveFrom", "moveTo"}:
            add_opaque(child)
            continue
        # Формулы, объекты и прочие неизвестные элементы переносим целиком.
        add_opaque(child)

    text = "".join(parts).strip()
    return DocxTemplate(
        text=text,
        nodes={},
        order=order,
        base_rpr=base_rpr,
        docx_nodes=nodes,
    )


def _make_run(rpr, text: str):
    run = etree.Element(qn("w:r"))
    if rpr is not None:
        run.append(etree.fromstring(etree.tostring(rpr)))
    node = etree.SubElement(run, qn("w:t"))
    node.text = text
    node.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    return run


def _make_hyperlink(template_link, rpr, text: str):
    link = etree.Element(qn("w:hyperlink"), nsmap=template_link.nsmap)
    for key, value in template_link.attrib.items():
        link.set(key, value)
    link.append(_make_run(rpr, text))
    return link


def rebuild_paragraph(
    paragraph,
    translated: str,
    template: DocxTemplate,
    plain: bool = False,
) -> None:
    translated = template.canonical(translated)
    if not plain and not template.is_valid(translated):
        raise InlineMismatch("маркеры inline-разметки потеряны или переставлены")

    ppr = paragraph.find(qn("w:pPr"))
    for child in list(paragraph):
        if child is not ppr:
            paragraph.remove(child)

    if plain or not template.docx_nodes:
        paragraph.append(_make_run(template.base_rpr, translated))
        return

    from .inline import TOKEN_RE

    context: DocxNode | None = None
    container = None
    position = 0
    emitted = False

    def emit(text: str) -> None:
        nonlocal emitted, container
        if not text:
            return
        if context is not None and context.kind == "link":
            if container is None:
                container = _make_hyperlink(context.hyperlink, context.rpr, text)
                paragraph.append(container)
            else:
                container.append(_make_run(context.rpr, text))
        else:
            rpr = context.rpr if context is not None and context.kind == "format" else template.base_rpr
            paragraph.append(_make_run(rpr, text))
        emitted = True

    for match in TOKEN_RE.finditer(translated):
        closing, node_id = match.group(1), int(match.group(2))
        node = template.docx_nodes.get(node_id)
        if node is None:
            # Маркероподобный кусок текста, а не узел шаблона: остаётся текстом.
            continue
        emit(translated[position : match.start()])
        if node.kind == "opaque":
            paragraph.append(etree.fromstring(etree.tostring(node.element)))
            emitted = True
        elif closing:
            context = None
            container = None
        else:
            context = node
            container = None
        position = match.end()
    emit(translated[position:])
    if not emitted:
        paragraph.append(_make_run(template.base_rpr, ""))
