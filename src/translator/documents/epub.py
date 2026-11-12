from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
from ebooklib import ITEM_DOCUMENT, epub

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


def _clean(text: str) -> str:
    return " ".join(text.split())


@dataclass
class Chapter:
    name: str
    title: str
    soup: BeautifulSoup
    elements: list
    item: object

    def texts(self) -> list[str]:
        return [_clean(element.get_text()) for element in self.elements]

    def apply(self, translations: list[str]) -> None:
        if len(translations) != len(self.elements):
            raise ValueError(
                f"{self.name}: ожидалось {len(self.elements)} переводов, получено {len(translations)}"
            )
        for element, text in zip(self.elements, translations):
            element.clear()
            element.append(text)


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
                )
            )

    def save(self, destination: str | Path) -> Path:
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        for chapter in self.chapters:
            chapter.item.set_content(str(chapter.soup).encode("utf-8"))
        epub.write_epub(str(destination), self.book)
        return destination
