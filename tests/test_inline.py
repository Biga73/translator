from __future__ import annotations

import pytest
from bs4 import BeautifulSoup

from translator.documents.inline import (
    InlineMismatch,
    build_template,
    leftover_markers,
    literal_markers,
    normalize_tokens,
    reconcile,
    rebuild,
    strip_tokens,
    visible,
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


def test_lookalike_tokens_restore_formatting():
    soup = make_soup("<p>THROUGH THE <span class=\"t6\">DOOR</span> of his office.</p>")
    template = build_template(soup.p)
    nodes = rebuild("ЧЕРЕЗ 〖1〗ДВЕРЬ〖/1〗 его кабинета.", template, soup)
    paragraph = soup.new_tag("p")
    for node in nodes:
        paragraph.append(node)
    assert paragraph.span.get_text() == "ДВЕРЬ"
    assert "〖" not in paragraph.get_text()


def test_strip_tokens_removes_lookalike_markers():
    assert strip_tokens("меня увидеть 〖1〗.〖/1〗") == "меня увидеть ."


def test_stray_lookalike_bracket_invalidates_template():
    soup = make_soup("<p>He could <em>not</em> go.</p>")
    template = build_template(soup.p)
    assert not template.is_valid("Он не мог 〖1〗не⟧ пойти.")


def test_malformed_closing_marker_is_restored():
    soup = make_soup("<p>He could <em>not</em> go.</p>")
    template = build_template(soup.p)
    assert template.is_valid("Он не мог ⟦1⟧не/1] пойти.")
    nodes = rebuild("Он не мог ⟦1⟧не/1] пойти.", template, soup)
    paragraph = soup.new_tag("p")
    for node in nodes:
        paragraph.append(node)
    assert paragraph.em.get_text() == "не"
    assert paragraph.get_text() == "Он не мог не пойти."


def test_strip_tokens_removes_malformed_closing_markers():
    assert strip_tokens("/1]] «Спасибо, мэм».") == "«Спасибо, мэм»."
    assert strip_tokens("Тайна silentium universi/1]], молчания Вселенной.") == (
        "Тайна silentium universi, молчания Вселенной."
    )
    assert strip_tokens("«Кэш/1]», — сказала Холмс.") == "«Кэш», — сказала Холмс."
    assert strip_tokens("[артефакт] остался.") == "[артефакт] остался."


def test_malformed_closing_without_opening_is_invalid():
    soup = make_soup("<p>He could <em>not</em> go.</p>")
    template = build_template(soup.p)
    assert not template.is_valid("Он не мог /1] пойти.")


def test_chunk_marker_in_translation_invalidates_template():
    soup = make_soup("<p>He could <em>not</em> go.</p>")
    template = build_template(soup.p)
    assert not template.is_valid("Он не мог ⟦1⟧не⟦/1⟧ пойти. [[1]]")


def test_fraction_in_brackets_is_not_a_marker():
    # [2/3] — обычная дробь в скобках. Без запрета на цифру перед слэшем
    # паттерн сломанного закрывающего маркера съедал «/3]», и strip_tokens
    # оставлял в книге обрубленный «[2».
    assert normalize_tokens("Взяли [2/3] партии.") == "Взяли [2/3] партии."
    assert normalize_tokens("См. [1/2] и [[3/4]]") == "См. [1/2] и [[3/4]]"
    assert strip_tokens("⟦1⟧Взяли [2/3] партии.⟦/1⟧") == "Взяли [2/3] партии."


def test_fraction_does_not_invalidate_the_template():
    soup = make_soup("<p>Take <em>half</em> [2/3].</p>")
    template = build_template(soup.p)
    assert template.is_valid("Возьмите ⟦1⟧половину⟦/1⟧ [2/3].")


def test_broken_closing_markers_are_still_restored():
    assert normalize_tokens("текст /1]]") == "текст ⟦/1⟧"
    assert normalize_tokens("текст [/1]") == "текст ⟦/1⟧"
    assert normalize_tokens("текст [[/1]]") == "текст ⟦/1⟧"


def as_paragraph(nodes, soup):
    paragraph = soup.new_tag("p")
    for node in nodes:
        paragraph.append(node)
    return paragraph


def test_structural_markers_are_the_untranslatable_ones():
    soup = make_soup('<p>One<br/>Two <a id="x"></a><em>three</em></p>')
    template = build_template(soup.p)
    # `br` и закладка без текста — шум для модели, их выбрасывают молча. `em`
    # переводится: его потеря меняет оформление, и чинить её по шаблону нельзя.
    assert template.structural() == {1, 2}


def test_dropped_line_breaks_return_to_their_places():
    soup = make_soup("<p>Red line<br/>Green line<br/>Blue line</p>")
    template = build_template(soup.p)
    restored = template.restore_structure("Красная строка Зелёная строка Синяя строка")
    assert restored == "Красная строка ⟦1⟧Зелёная строка ⟦2⟧Синяя строка"
    assert template.is_valid(restored)


def test_restored_marker_lands_between_words():
    soup = make_soup("<p>Alpha beta gamma delta<br/>Epsilon zeta eta theta</p>")
    template = build_template(soup.p)
    restored = template.restore_structure(
        "Первое второе третье четвёртое пятое шестое седьмое восьмое"
    )
    before, marker, after = restored.partition("⟦1⟧")
    assert marker
    assert before.endswith(" ")
    assert after[:1].isalpha()


def test_restored_bookmark_stays_whole():
    soup = make_soup('<p>Text <a id="x"></a>more words here</p>')
    template = build_template(soup.p)
    restored = template.restore_structure("Текст дальше ещё несколько слов")
    assert "⟦1⟧⟦/1⟧" in restored
    paragraph = as_paragraph(rebuild(restored, template, soup), soup)
    assert paragraph.find("a")["id"] == "x"
    assert paragraph.get_text() == "Текст дальше ещё несколько слов"


def test_lost_translatable_marker_is_not_restorable():
    soup = make_soup("<p>He could <em>not</em> go.</p>")
    template = build_template(soup.p)
    assert template.restore_structure("Он не мог не пойти.") is None


def test_reconcile_distinguishes_fixed_from_broken():
    soup = make_soup("<p>One<br/><em>two</em></p>")
    template = build_template(soup.p)
    text, valid = reconcile("Раз ⟦2⟧два⟦/2⟧", template)
    assert valid
    assert text == "Раз ⟦1⟧⟦2⟧два⟦/2⟧"
    assert reconcile("Раз два", template) == ("Раз два", False)
    assert reconcile("Раз два", None) == ("Раз два", True)


def test_source_literals_are_not_transport():
    """«⟦2⟧» и «【1】» в самом блоке — текст книги, а не наши маркеры."""
    soup = make_soup("<p>See ⟦2⟧ note and 【1】 about <em>x</em>.</p>")
    template = build_template(soup.p)
    assert template.order == [("", 1), ("/", 1)]
    assert template.literals() == ("⟦2⟧", "【1】")
    assert template.is_valid("См. ⟦2⟧ note и 【1】 про ⟦1⟧икс⟦/1⟧.")


def test_undeclared_marker_is_still_invalid():
    soup = make_soup("<p>See ⟦2⟧ note about <em>x</em>.</p>")
    template = build_template(soup.p)
    assert template.literals() == ("⟦2⟧",)
    assert not template.is_valid("См. ⟦2⟧ note про ⟦1⟧икс⟦/3⟧.")


def test_literal_chunk_marker_costs_no_retry():
    soup = make_soup("<p>Sources: [[1]] and [[2]].</p>")
    template = build_template(soup.p)
    assert template.literals() == ("[[1]]", "[[2]]")
    assert template.is_valid("Источники: [[1]] и [[2]].")
    assert reconcile("Источники: [[1]] и [[2]].", template) == (
        "Источники: [[1]] и [[2]].",
        True,
    )


def test_rebuild_keeps_literals_as_text():
    soup = make_soup("<p>See ⟦2⟧ note and 【1】 about <em>x</em>.</p>")
    template = build_template(soup.p)
    paragraph = as_paragraph(
        rebuild("См. ⟦2⟧ note и 【1】 про ⟦1⟧икс⟦/1⟧.", template, soup), soup
    )
    assert paragraph.find("em").get_text() == "икс"
    assert paragraph.get_text() == "См. ⟦2⟧ note и 【1】 про икс."


def test_strip_tokens_protects_literals_of_the_block():
    soup = make_soup("<p>Sources: [[1]] about <em>x</em>.</p>")
    template = build_template(soup.p)
    answer = "Источники: [[1]] про ⟦1⟧икс⟦/1⟧"
    assert strip_tokens(answer, template.literals()) == "Источники: [[1]] про икс"
    assert strip_tokens(answer) == "Источники: про икс"
    assert visible(answer, template.literals()) == "Источники: [[1]] про икс"


def test_leftover_markers_compares_shapes_with_the_source():
    assert leftover_markers("Sources: [[1]].", "Источники: [[1]].") is False
    assert leftover_markers("Sources: [[1]].", "Источники: [[1]] и [[2]].") is True
    assert leftover_markers("Plain line.", "Перевод [[1]].") is True
    assert leftover_markers("See ⟦2⟧ here.", "См. ⟦2⟧ тут.") is False
    assert leftover_markers("Plain line.", "Перевод ⟦1⟧⟦/1⟧.") is True


def test_visible_keeps_the_book_and_drops_the_protocol():
    assert visible("Текст ⟦1⟧икс⟦/1⟧", ()) == "Текст икс"
    assert visible("Текст ⟦2⟧", ("⟦2⟧",)) == "Текст ⟦2⟧"
    assert literal_markers("Текст ⟦2⟧", (1,)) == ("⟦2⟧",)
    assert literal_markers("Текст ⟦1⟧", (1,)) == ()
