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
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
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


def _service_children(run) -> list:
    """Дети run, кроме текста и оформления: табуляция, разрыв, объект, закладка.

    Раньше служебным считался список известных имён: два слова вокруг `w:tab`
    шли в модель вместе, а соседний обычный run переводился — список нельзя
    было продолжать бесконечно. Теперь служебное — всё, что не `w:t` и не
    оформление: незнакомый элемент переживает перевод, а соседний текст
    всё равно переводится.
    """
    return [
        child
        for child in run
        if local(child.tag) not in DROP_LOCAL and local(child.tag) not in {"rPr", "t"}
    ]


def _run_entries(run) -> list[tuple[str, object, object]]:
    """Куски текста и служебные дети run в порядке документа.

    («text», rPr, фрагмент) и («opaque», None, элемент); соседние `w:t`
    сливаются в один кусок — дробление текста на части смысла не несёт.
    По этому же списку ходит и шаблон, и сигнатура аудита: и та, и другая
    видят служебное место между кусками, а не «весь run служебный».
    """
    entries: list[tuple[str, object, object]] = []
    buffer: list[str] = []
    for child in run:
        name = local(child.tag)
        if name in DROP_LOCAL:
            continue
        if name == "t":
            buffer.append(child.text or "")
            continue
        if name == "rPr":
            continue
        if buffer:
            entries.append(("text", _rpr(run), "".join(buffer)))
            buffer = []
        entries.append(("opaque", None, child))
    if buffer:
        entries.append(("text", _rpr(run), "".join(buffer)))
    return entries


def _wrap_run(rpr, element):
    """Служебный ребёнок run возвращается внутрь run: голый `w:tab` в `w:p` невалиден."""
    run = etree.Element(qn("w:r"))
    if rpr is not None:
        run.append(etree.fromstring(etree.tostring(rpr)))
    run.append(etree.fromstring(etree.tostring(element)))
    return run


def _link_target(link) -> str:
    """Цель ссылки по её настоящим пространствам: r:id живёт в R, якорь — в W."""
    return str(link.get(f"{{{R}}}id") or link.get(qn("w:anchor")) or "")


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
    """Роли форматирования в порядке документа: выделение, объекты, ссылки.

    Ссылка входит адресом цели (r:id из пространства R, якорь — из W): раньше
    оба искались в W, все ссылки выглядели одинаково, и аудит не отличал
    потерю адреса одной ссылки от другой. Внутренние роли ссылки идут плоско
    после неё, а соседние одинаковые записи схлопываются: rebuild режет
    перевод на run по куску текста, и дробление не должно выглядеть разметкой.
    """
    roles: list[tuple] = []

    def add(role: tuple) -> None:
        if not roles or roles[-1] != role:
            roles.append(role)

    def walk(container_element, inside_link: bool) -> None:
        for child in container_element:
            name = local(child.tag)
            if name in DROP_LOCAL:
                continue
            if not inside_link and name == "pPr":
                continue
            if name == "hyperlink":
                add(("link", _link_target(child)))
                walk(child, True)
                continue
            if name == "r":
                for kind, rpr, payload in _run_entries(child):
                    if kind == "text":
                        role = _format_key(rpr)
                        if role:
                            add(role)
                    else:
                        add(("object",))
                continue
            if name == "t":
                continue
            add(("object",))

    walk(paragraph, False)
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
        if _run_text(run) and not _service_children(run):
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

    def add_format(rpr, text: str) -> None:
        nonlocal counter
        counter += 1
        nodes[counter] = DocxNode(kind="format", rpr=rpr)
        parts.append(f"⟦{counter}⟧")
        order.append(("", counter))
        append_text(text)
        parts.append(f"⟦/{counter}⟧")
        order.append(("/", counter))

    def add_piece(rpr, text: str, scope_key: bytes) -> None:
        if _rpr_key(rpr) == scope_key:
            append_text(text)
        else:
            add_format(rpr, text)

    def emit_run(run, scope_key: bytes) -> None:
        for kind, rpr, payload in _run_entries(run):
            if kind == "text":
                add_piece(rpr, payload, scope_key)
            else:
                add_opaque(_wrap_run(rpr, payload))

    for child in paragraph:
        name = local(child.tag)
        if name == "pPr" or name in DROP_LOCAL:
            continue
        if name == "hyperlink":
            if not _segment_text(child):
                add_opaque(child)
                continue
            # Ссылка с несколькими rPr не сплющивается в первый: каждый кусок
            # текста получает свой форматный узел, иначе жирно-курсивная ссылка
            # перезаписывается одним run с первым rPr.
            link_rpr = _hyperlink_rpr(child)
            link_key = _rpr_key(link_rpr)
            counter += 1
            link_id = counter
            nodes[link_id] = DocxNode(kind="link", rpr=link_rpr, hyperlink=child)
            parts.append(f"⟦{link_id}⟧")
            order.append(("", link_id))
            for grand in child:
                grand_name = local(grand.tag)
                if grand_name in DROP_LOCAL:
                    continue
                if grand_name == "r":
                    emit_run(grand, link_key)
                else:
                    # Закладка внутри ссылки — ребёнок hyperlink, а не run:
                    # возвращается в контейнер ссылки как есть.
                    add_opaque(grand)
            parts.append(f"⟦/{link_id}⟧")
            order.append(("/", link_id))
            continue
        if name == "r":
            entries = _run_entries(child)
            if not entries:
                continue
            if not any(kind == "text" for kind, _, _ in entries):
                # Run без текста — только служебное: переносится целиком, как есть.
                add_opaque(child)
                continue
            for kind, rpr, payload in entries:
                if kind == "text":
                    add_piece(rpr, payload, base_key)
                else:
                    add_opaque(_wrap_run(rpr, payload))
            continue
        # Закладки, формулы, объекты и прочие неизвестные элементы переносим целиком.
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


def _make_hyperlink(template_link):
    """Пустая ссылка с теми же атрибутами: run в неё добавляет emit по мере ответа."""
    link = etree.Element(qn("w:hyperlink"), nsmap=template_link.nsmap)
    for key, value in template_link.attrib.items():
        link.set(key, value)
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

    # Скоупы в порядке открытия: контейнер берётся от внутренней ссылки,
    # rPr текста — от внутреннего формата, а ссылка отвечает за формат,
    # только когда форматного узла сверху нет. Модель обязана вернуть
    # последовательность маркеров шаблона (`is_valid`), поэтому стек
    # сбалансирован и пары «открыл-закрыл» совпадают.
    scopes: list[DocxNode] = []
    boxes: list = []
    emitted = False

    def place() -> tuple:
        box = None
        rpr = None
        for node, element in zip(reversed(scopes), reversed(boxes)):
            if node.kind == "format" and rpr is None and node.rpr is not None:
                rpr = node.rpr
            if node.kind == "link" and box is None:
                box = element
                if rpr is None and node.rpr is not None:
                    rpr = node.rpr
        return box, rpr

    def emit(text: str) -> None:
        nonlocal emitted
        if not text:
            return
        box, rpr = place()
        (box if box is not None else paragraph).append(
            _make_run(rpr if rpr is not None else template.base_rpr, text)
        )
        emitted = True

    position = 0
    for match in TOKEN_RE.finditer(translated):
        node = template.docx_nodes.get(int(match.group(2)))
        if node is None:
            # Маркероподобный кусок текста, а не узел шаблона: остаётся текстом —
            # position не двигается, огрызок доедет с следующим куском.
            continue
        emit(translated[position : match.start()])
        if node.kind == "opaque":
            box, _ = place()
            (box if box is not None else paragraph).append(
                etree.fromstring(etree.tostring(node.element))
            )
            emitted = True
        elif match.group(1):
            if scopes:
                scopes.pop()
                boxes.pop()
        else:
            box = _make_hyperlink(node.hyperlink) if node.kind == "link" else None
            scopes.append(node)
            boxes.append(box)
            if box is not None:
                paragraph.append(box)
        position = match.end()
    emit(translated[position:])
    if not emitted:
        paragraph.append(_make_run(template.base_rpr, ""))
