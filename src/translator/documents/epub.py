from __future__ import annotations

import os
import tempfile
import warnings
from dataclasses import dataclass, field
from pathlib import Path

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
from bs4.element import PreformattedString
from ebooklib import ITEM_DOCUMENT, epub

from .archive import check_zip_archive
from .inline import InlineMismatch, Template, build_template, rebuild, strip_tokens

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

BLOCK_TAGS = (
    "p",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "li",
    "blockquote",
    "td",
    "th",
    "dd",
    "dt",
    "figcaption",
)

OPAQUE_TAGS = ("pre", "code", "kbd", "samp")


def _clean(text: str) -> str:
    return " ".join(text.split())


def _nearest_block(node):
    for element in [node] + list(node.parents):
        if getattr(element, "name", None) in BLOCK_TAGS:
            return element
    return None


def _uncovered(soup: BeautifulSoup, elements: list) -> list[tuple[str, int]]:
    """Места, чей текст не возьмёт ни перевод, ни правка: (метка, знаков).

    Извлечение берёт листовые блоки, поэтому собственный текст смешанного
    родителя (`<blockquote>текст<p>…</p></blockquote>`) и текст, висящий вне
    блочного тега (`<div>текст</div>`, голый `<a>` между абзацами), остаются в
    книге исходником. Молча это проходить не должно: аудит считает такие места
    и сообщает, сколько знаков переведено не было.
    """
    extracted = {id(element) for element in elements}
    sizes: dict[tuple[str, int], int] = {}
    for text in soup.find_all(string=lambda node: not isinstance(node, PreformattedString)):
        stripped = text.strip()
        if len(stripped) < 3:
            continue
        parent = text.parent
        if parent is None or parent.name in OPAQUE_TAGS:
            # Сам код не переводится намеренно — это не потеря.
            continue
        if parent.find_parent(["head", "script", "style"]):
            continue
        block = _nearest_block(parent)
        owner = block if block is not None else parent
        if block is not None and id(block) in extracted:
            continue
        if owner.find_parent(OPAQUE_TAGS):
            continue
        label = block.name if block is not None else f"вне блока ({parent.name})"
        key = (label, id(owner))
        sizes[key] = sizes.get(key, 0) + len(stripped)
    totals: dict[str, int] = {}
    for (label, _), chars in sizes.items():
        totals[label] = totals.get(label, 0) + chars
    return sorted(totals.items(), key=lambda item: (-item[1], item[0]))


@dataclass
class Chapter:
    name: str
    title: str
    soup: BeautifulSoup
    elements: list
    item: object
    templates: list[Template] = field(default_factory=list)
    # Места, чей собственный текст извлечение не берёт: у смешанного родителя
    # внутри свой блочный элемент, а слова родителя остаются в книге как есть.
    # Без этого списка случай тихий — ни аудит, ни правка его не видят.
    uncovered: list[tuple[str, int]] = field(default_factory=list)
    # Хоть один блок главы был заменён переводом: только такие главы
    # пересериализуются при save(), остальные уходят в книгу исходными байтами.
    changed: bool = False

    def texts(self) -> list[str]:
        return [template.text for template in self.templates]

    def replace_block(self, index: int, translated: str, template: Template | None = None) -> None:
        """Переписать один блок. Шаблон можно взять из другой главы (исходника)."""
        template = template or self.templates[index]
        try:
            nodes = rebuild(translated, template, self.soup)
        except InlineMismatch:
            nodes = [strip_tokens(translated, template.literals())]
        if not "".join(
            node if isinstance(node, str) else node.get_text() for node in nodes
        ).strip():
            # Блок без видимого текста выпадает из следующего извлечения
            # (`elements` берёт непустые), и номера остальных блоков съезжают:
            # аудит и правка стали бы искать не те абзацы. Лучше уж оставить
            # то, что было — перевод приходит на следующий прогон.
            return
        element = self.elements[index]
        element.clear()
        for node in nodes:
            element.append(node)
        self.changed = True

    def apply(self, translations: list[str]) -> None:
        if len(translations) != len(self.elements):
            raise ValueError(
                f"{self.name}: ожидалось {len(self.elements)} переводов, получено {len(translations)}"
            )
        for index, translated in enumerate(translations):
            self.replace_block(index, translated)


def _freeze_content(item, raw: bytes) -> None:
    """Отдавать документ как есть при записи книги.

    ebooklib на каждый вызов `get_content()` строит XHTML заново из своего
    шаблона: пустой head (стили главы теряются), body без id/class, комментарии
    вычищать приходилось бы отдельным проходом. Подмена метода на уровне
    экземпляра оставляет байты, которые читались или которые построил суп.
    """

    def get_content(default=None):
        return raw

    item.get_content = get_content


class EpubDocument:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"Файл не найден: {self.path}")
        check_zip_archive(self.path, "EPUB")
        self.book = epub.read_epub(str(self.path))
        self.chapters: list[Chapter] = []
        for item in self._reading_order():
            # Сырые байты, а не `item.get_content()`: ebooklib строит XHTML
            # заново из шаблона и теряет head и атрибуты body ещё до парсинга.
            soup = BeautifulSoup(item.content, "lxml")
            blocks = soup.find_all(BLOCK_TAGS)
            elements = [element for element in blocks if not element.find(BLOCK_TAGS)]
            # Код и листинги переводить нельзя: модель ломает отступы и символы.
            # Такой абзац целиком пропускаем, чтобы он остался в книге как есть.
            # Смотрим и вверх: <p> внутри <pre> остаётся частью листинга.
            elements = [
                element
                for element in elements
                if not element.find(OPAQUE_TAGS) and not element.find_parent(OPAQUE_TAGS)
            ]
            elements = [element for element in elements if element.get_text(strip=True)]
            if not elements:
                continue
            uncovered = _uncovered(soup, elements)
            # Заголовок главы берётся из тела, как раньше: <title> в head теперь
            # тоже доезжает (суп строится из сырых байтов), но у книг он бывает
            # обобщённым («Глава»), а h1 — фактическим названием.
            heading = soup.find(["h1", "h2", "h3"]) or soup.find("title")
            title = _clean(heading.get_text()) if heading else item.get_name()
            self.chapters.append(
                Chapter(
                    name=item.get_name(),
                    title=title or item.get_name(),
                    soup=soup,
                    elements=elements,
                    item=item,
                    templates=[build_template(element) for element in elements],
                    uncovered=uncovered,
                )
            )

    def _reading_order(self) -> list:
        """Порядок чтения: spine, затем документы вне spine в порядке manifest.

        Порядок manifest расходится со spine даже у половины книг библиотеки:
        обложки и раздачи редакций стоят в manifest не там, где их листает читалка.
        Нелинейные itemref (linear="no") — часть порядка чтения. Документы вне
        spine (оглавления, страницы раздачи) идут в конце: молча оставаться
        исходником они не должны. Навигация пропускается всегда.
        """
        order: list = []
        seen: set[int] = set()
        for entry in self.book.spine:
            idref = entry[0] if isinstance(entry, (list, tuple)) else entry
            item = self.book.get_item_with_id(idref) if isinstance(idref, str) else idref
            if item is None or item.get_type() != ITEM_DOCUMENT or isinstance(item, epub.EpubNav):
                continue
            if id(item) in seen:
                continue
            seen.add(id(item))
            order.append(item)
        for item in self.book.get_items_of_type(ITEM_DOCUMENT):
            if isinstance(item, epub.EpubNav) or id(item) in seen:
                continue
            seen.add(id(item))
            order.append(item)
        return order

    def metadata(self, name: str) -> str:
        values = self.book.get_metadata("DC", name)
        return values[0][0].strip() if values else ""

    def save(self, destination: str | Path) -> Path:
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        changed = {id(chapter.item) for chapter in self.chapters if chapter.changed}
        for chapter in self.chapters:
            if not chapter.changed:
                continue
            raw = str(chapter.soup).encode("utf-8")
            chapter.item.content = raw
            _freeze_content(chapter.item, raw)
        for item in self.book.get_items_of_type(ITEM_DOCUMENT):
            if isinstance(item, epub.EpubNav) or id(item) in changed:
                continue
            _freeze_content(item, item.content)
        # Пишем рядом и подменяем только после проверки: сбой посреди записи
        # не должен уничтожить уже готовый перевод.
        handle, temporary = tempfile.mkstemp(
            prefix=f".{destination.stem}.", suffix=".epub", dir=destination.parent
        )
        os.close(handle)
        try:
            # epub3_pages выключен: сборщик page-list падает на комментариях в
            # body — lxml возвращает None вместо дефолта у Comment, re.split
            # бросает TypeError. Page-list переведённой книге не нужен, а без
            # него комментарии переживают запись без вычищения.
            ok = epub.write_epub(
                temporary, self.book, {"raise_exceptions": True, "epub3_pages": False}
            )
            if ok is False:
                raise RuntimeError(f"EPUB не сохранён: {destination}")
            check = epub.read_epub(temporary)
            if not list(check.get_items()):
                raise RuntimeError(f"EPUB не сохранён: {destination}")
            os.replace(temporary, destination)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise
        return destination
