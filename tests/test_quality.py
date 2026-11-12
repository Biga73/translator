from __future__ import annotations

from translator.documents.chunker import Segment
from translator.quality.qa import check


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
