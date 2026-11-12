from __future__ import annotations

from translator.config import Config
from translator.documents.epub import EpubDocument
from translator.documents.chunker import Segment, chunk_indices, format_chunk, parse_marked


def test_extracts_chapters_and_blocks(sample_epub):
    document = EpubDocument(sample_epub)
    assert len(document.chapters) == 2
    first = document.chapters[0]
    assert len(first.elements) == 3
    assert first.texts() == ["Chapter One", "Hello world.", "Second paragraph."]
    assert len(document.chapters[1].elements) == 3


def test_apply_and_save_roundtrip(sample_epub, tmp_path):
    document = EpubDocument(sample_epub)
    chapter = document.chapters[0]
    chapter.apply(["Глава первая", "Привет, мир.", "Второй абзац."])
    output = document.save(tmp_path / "out.epub")

    reloaded = EpubDocument(output)
    assert len(reloaded.chapters) == 2
    assert reloaded.chapters[0].texts() == ["Глава первая", "Привет, мир.", "Второй абзац."]
    assert len(reloaded.chapters[0].elements) == 3


def test_apply_rejects_wrong_count(sample_epub):
    document = EpubDocument(sample_epub)
    try:
        document.chapters[0].apply(["only one"])
    except ValueError as exc:
        assert "ожидалось 3" in str(exc)
    else:
        raise AssertionError("ожидался ValueError")


def test_chunking_respects_limits():
    segments = [Segment(0, i, "x" * 40) for i in range(10)]
    indices = list(range(10))
    chunks = chunk_indices(indices, segments, max_chars=100, max_blocks=2)
    assert all(len(chunk) <= 2 for chunk in chunks)
    assert [index for chunk in chunks for index in chunk] == indices


def test_marker_roundtrip():
    segments = [Segment(0, i, text) for i, text in enumerate(["One.", "Two.", "Three."])]
    indices = [0, 1, 2]
    marked = format_chunk(indices, segments)
    assert marked.startswith("[[1]] One.")
    parsed = parse_marked("[[1]] Один.\n[[2]] Два.\n[[3]] Три.", 3)
    assert parsed == ["Один.", "Два.", "Три."]


def test_parse_marked_rejects_incomplete():
    assert parse_marked("[[1]] Один.\n[[3]] Три.", 3) is None
    assert parse_marked("без маркеров", 3) is None
    assert parse_marked("[[1]] Один.\n[[1]] Два.", 2) is None
