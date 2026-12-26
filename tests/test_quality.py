from __future__ import annotations

from bs4 import BeautifulSoup

from translator.documents.chunker import Segment
from translator.documents.inline import build_template
from translator.quality.qa import MIN_RATIO, check


def test_short_heading_not_flagged_by_ratio():
    segments = [Segment(0, 0, "The Lighthouse")]
    issues = check(segments, ["Маяк"])
    assert issues == []


def test_long_segment_ratio_is_checked():
    source = "This is a fairly long paragraph that should be translated in full without dropping content."
    segments = [Segment(0, 0, source)]
    issues = check(segments, ["Коротко."])
    assert len(issues) == 1
    assert "слишком короткий" in issues[0].message


def test_untranslated_and_empty_are_flagged():
    segments = [Segment(0, 0, "Hello world, this line stays as is."), Segment(0, 1, "Another line.")]
    issues = check(segments, ["Hello world, this line stays as is.", "   "])
    messages = [issue.message for issue in issues]
    assert any("не переведено" in message for message in messages)
    assert any("пустой перевод" in message for message in messages)


def test_marker_only_answer_counts_as_empty():
    """Ответ из одной разметки непустой как строка, но в книге это пустой блок."""
    template = build_template(BeautifulSoup("<p><em>Sample</em></p>", "lxml").p)
    segments = [Segment(0, 0, template.text, template)]
    assert [issue.message for issue in check(segments, ["⟦1⟧⟦/1⟧"])] == ["пустой перевод"]


def test_ratio_is_measured_on_visible_text():
    soup = BeautifulSoup(
        "<p><em>This is a fairly long paragraph that should be translated in full.</em></p>",
        "lxml",
    )
    template = build_template(soup.p)
    segments = [Segment(0, 0, template.text, template)]
    stub = "⟦1⟧да⟦/1⟧ " * 6
    # Как строка огрызок длиннее порога — замечание даёт только замер по видимому тексту.
    assert len(stub) > len(template.text) * MIN_RATIO
    assert "слишком короткий" in check(segments, [stub])[0].message


def test_source_literals_do_not_count_as_empty_or_leaked():
    soup = BeautifulSoup("<p>Sources: [[1]] and [[2]] about <em>x</em>.</p>", "lxml")
    template = build_template(soup.p)
    assert template.literals() == ("[[1]]", "[[2]]")
    segments = [Segment(0, 0, template.text, template)]
    assert check(segments, ["Источники: [[1]] и [[2]] про ⟦1⟧икс⟦/1⟧."]) == []
