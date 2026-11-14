from __future__ import annotations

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


@dataclass
class Chapter:
    name: str
    title: str
    soup: BeautifulSoup
    elements: list
    item: object
    templates: list[Template] = field(default_factory=list)

    def texts(self) -> list[str]:
        return [template.text for template in self.templates]

    def apply(self, translations: list[str]) -> None:
        if len(translations) != len(self.elements):
            raise ValueError(
                f"{self.name}: ожидалось {len(self.elements)} переводов, получено {len(translations)}"
            )
        for element, template, translated in zip(self.elements, self.templates, translations):
            try:
                nodes = rebuild(translated, template, self.soup)
            except InlineMismatch:
                nodes = [strip_tokens(translated)]
            element.clear()
            for node in nodes:
                element.append(node)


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
            elements = [element for element in soup.find_all(BLOCK_TAGS) if not element.find(BLOCK_TAGS)]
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
        ok = epub.write_epub(str(destination), self.book, {"raise_exceptions": True})
        if ok is False:
            raise RuntimeError(f"EPUB не сохранён: {destination}")
        return destination
