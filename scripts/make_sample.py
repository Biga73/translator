from __future__ import annotations

import sys
from pathlib import Path

from ebooklib import epub

CHAPTER_ONE = """
<h1>The Lighthouse</h1>
<p>The wind had been rising since noon, and by evening it was <em>pressing</em> against the windows as if it wanted to come inside.</p>
<p>Mara stood at the door of the lighthouse and watched the sea turn from grey to iron. She had seen this colour before, on the night her father <a href="letter.xhtml#p1">did not come home</a>.</p>
<p>"You should sleep," said the <strong>keeper</strong>. "Nothing good ever happens on a night like this."</p>
"""

CHAPTER_TWO = """
<h1>What the Tide Left</h1>
<p>In the morning the beach was covered with wreckage: broken planks, a torn sail, and a single wooden box with no markings at all.</p>
<p>Mara opened it carefully. Inside lay a brass compass, a folded map, and a letter addressed to a name she did not recognise.</p>
"""


def build(path: Path) -> None:
    book = epub.EpubBook()
    book.set_identifier("sample-lighthouse-1")
    book.set_title("The Lighthouse")
    book.set_language("en")
    book.add_author("Sample Author")

    chapters = []
    for index, (title, html) in enumerate(
        [("The Lighthouse", CHAPTER_ONE), ("What the Tide Left", CHAPTER_TWO)], 1
    ):
        item = epub.EpubHtml(title=title, file_name=f"chapter{index}.xhtml", lang="en")
        item.content = html
        book.add_item(item)
        chapters.append(item)

    book.toc = tuple(chapters)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", *chapters]

    path.parent.mkdir(parents=True, exist_ok=True)
    epub.write_epub(str(path), book)
    print(f"Created {path}")


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/input/sample.epub")
    build(target)
