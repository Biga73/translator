from __future__ import annotations

import pytest
from bs4 import BeautifulSoup

from translator.documents.inline import (
    InlineMismatch,
    build_template,
    rebuild,
    strip_tokens,
)


def make_soup(html: str) -> BeautifulSoup:
    return BeautifulSoup(html, "lxml")


def test_template_marks_inline_tags():
    soup = make_soup("<p>Hello <em>big <strong>world</strong></em>!</p>")
    template = build_template(soup.p)
    assert template.text == "Hello ⟦1⟧big ⟦2⟧world⟦/2⟧⟦/1⟧!"
    assert template.order == [("", 1), ("", 2), ("/", 2), ("/", 1)]


def test_rebuild_restores_nested_tags():
    soup = make_soup("<p>Hello <em>big <strong>world</strong></em>!</p>")
    template = build_template(soup.p)
    nodes = rebuild("Привет, ⟦1⟧большой ⟦2⟧мир⟦/2⟧⟦/1⟧!", template, soup)
    paragraph = soup.new_tag("p")
    for node in nodes:
        paragraph.append(node)
    assert paragraph.em.strong.get_text() == "мир"
    assert paragraph.get_text() == "Привет, большой мир!"


def test_link_attributes_are_preserved():
    soup = make_soup('<p>Read <a href="notes.xhtml#n1" class="ref">this</a>.</p>')
    template = build_template(soup.p)
    nodes = rebuild("Читайте ⟦1⟧это⟦/1⟧.", template, soup)
    paragraph = soup.new_tag("p")
    for node in nodes:
        paragraph.append(node)
    link = paragraph.find("a")
    assert link["href"] == "notes.xhtml#n1"
    assert link["class"] == ["ref"]
    assert link.get_text() == "это"


def test_void_tags_survive():
    soup = make_soup('<p>One<br/>Two <img src="i.png" alt="pic"/> three</p>')
    template = build_template(soup.p)
    assert template.text == "One⟦1⟧Two ⟦2⟧ three"
    nodes = rebuild("Один⟦1⟧Два ⟦2⟧ три", template, soup)
    paragraph = soup.new_tag("p")
    for node in nodes:
        paragraph.append(node)
    assert paragraph.find("br") is not None
    assert paragraph.find("img")["src"] == "i.png"


def test_lost_marker_is_rejected():
    soup = make_soup("<p>Hello <em>world</em>.</p>")
    template = build_template(soup.p)
    with pytest.raises(InlineMismatch):
        rebuild("Привет, мир.", template, soup)


def test_strip_tokens_removes_markers():
    assert strip_tokens("Привет, ⟦1⟧мир⟦/1⟧.") == "Привет, мир."


def test_stray_marker_invalidates_template():
    soup = make_soup("<p>He could <em>not</em> go.</p>")
    template = build_template(soup.p)
    assert not template.is_valid("Он не мог ⟦1⟧не⟧⟦/1⟧ пойти.")
    assert template.is_valid("Он не мог ⟦1⟧не⟦/1⟧ пойти.")


def test_strip_tokens_removes_stray_markers():
    assert strip_tokens("Почему бы ⟦1⟧не⟧⟦/1⟧ задержаться?") == "Почему бы не задержаться?"
