from __future__ import annotations

import os
import tempfile
import warnings
from dataclasses import dataclass, field
from pathlib import Path

from bs4 import BeautifulSoup, Comment, XMLParsedAsHTMLWarning
from ebooklib import ITEM_DOCUMENT, epub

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


def _direct_text(element) -> str:
    """Текст самого элемента, без вложенных блоков."""
    parts = [
        str(child)
        for child in element.children
        if getattr(child, "name", None) is None and not isinstance(child, Comment)
    ]
    return _clean("".join(parts))


@dataclass
class Chapter:
    name: str
    title: str
    soup: BeautifulSoup
    elements: list
    item: object
    templates: list[Template] = field(default_factory=list)
    # Блоки, которые извлечение сознало не берёт: у них внутри свой блочный
    # элемент, а собственный текст остаётся в книге как есть. Без этого списка
    # случай тихий — ни аудит, ни правка его не видят.
    hidden: list[str] = field(default_factory=list)

    def texts(self) -> list[str]:
        return [template.text for template in self.templates]

    def replace_block(self, index: int, translated: str, template: Template | None = None) -> None:
        """Переписать один блок. Шаблон можно взять из другой главы (исходника)."""
        template = template or self.templates[index]
        try:
            nodes = rebuild(translated, template, self.soup)
        except InlineMismatch:
            nodes = [strip_tokens(translated)]
        element = self.elements[index]
        element.clear()
        for node in nodes:
            element.append(node)

    def apply(self, translations: list[str]) -> None:
        if len(translations) != len(self.elements):
            raise ValueError(
                f"{self.name}: ожидалось {len(self.elements)} переводов, получено {len(translations)}"
            )
        for index, translated in enumerate(translations):
            self.replace_block(index, translated)


class EpubDocument:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"Файл не найден: {self.path}")
        self.book = epub.read_epub(str(self.path))
        self.chapters: list[Chapter] = []
        for item in self.book.get_items_of_type(ITEM_DOCUMENT):
            if isinstance(item, epub.EpubNav):
                continue
            soup = BeautifulSoup(item.get_content(), "lxml")
            blocks = soup.find_all(BLOCK_TAGS)
            hidden = [
                element.name
                for element in blocks
                if element.find(BLOCK_TAGS) and _direct_text(element)
            ]
            elements = [element for element in blocks if not element.find(BLOCK_TAGS)]
            # Код и листинги переводить нельзя: модель ломает отступы и символы.
            # Такой абзац целиком пропускаем, чтобы он остался в книге как есть.
            elements = [element for element in elements if not element.find(OPAQUE_TAGS)]
            elements = [element for element in elements if element.get_text(strip=True)]
            if not elements:
                continue
            heading = soup.find(["h1", "h2", "h3", "title"])
            title = _clean(heading.get_text()) if heading else item.get_name()
            self.chapters.append(
                Chapter(
                    name=item.get_name(),
                    title=title or item.get_name(),
                    soup=soup,
                    elements=elements,
                    item=item,
                    templates=[build_template(element) for element in elements],
                    hidden=hidden,
                )
            )

    def metadata(self, name: str) -> str:
        values = self.book.get_metadata("DC", name)
        return values[0][0].strip() if values else ""

    def save(self, destination: str | Path) -> Path:
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        for chapter in self.chapters:
            # ebooklib 0.21 падает в _get_nav (epub3_pages) на HTML-комментариях:
            # lxml возвращает None вместо дефолта у Comment, re.split бросает TypeError,
            # а write_epub без raise_exceptions молча оставляет обрезанный архив.
            for comment in chapter.soup.find_all(string=lambda text: isinstance(text, Comment)):
                comment.extract()
            chapter.item.set_content(str(chapter.soup).encode("utf-8"))
        # Пишем рядом и подменяем только после проверки: сбой посреди записи
        # не должен уничтожить уже готовый перевод.
        handle, temporary = tempfile.mkstemp(
            prefix=f".{destination.stem}.", suffix=".epub", dir=destination.parent
        )
        os.close(handle)
        try:
            ok = epub.write_epub(temporary, self.book, {"raise_exceptions": True})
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
