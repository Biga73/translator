from __future__ import annotations

from pathlib import Path

import pytest

from translator.glossary.loader import default_glossary_path
from translator.llm.prompts import ensure_lang
from translator.memory.analyzer import default_memory_path
from translator.quality.audit import _missing_numbers


def test_language_aliases_are_normalized():
    assert ensure_lang("UA") == "uk"
    assert ensure_lang("eng") == "en"
    with pytest.raises(ValueError):
        ensure_lang("xx")


def test_memory_path_is_per_language_pair(tmp_path, monkeypatch):
    monkeypatch.setattr("translator.memory.analyzer.PROJECT_ROOT", tmp_path)
    source = tmp_path / "input" / "book.epub"

    assert default_memory_path(source, "ru").name == "book.ru.yaml"
    assert default_memory_path(source, "uk").name == "book.uk.yaml"

    legacy = tmp_path / "data" / "memory" / "book.yaml"
    legacy.parent.mkdir(parents=True)
    legacy.write_text("characters: []", encoding="utf-8")
    assert default_memory_path(source, "ru") == legacy
    assert default_memory_path(source, "uk").name == "book.uk.yaml"


def test_glossary_path_is_per_language_pair(tmp_path, monkeypatch):
    monkeypatch.setattr("translator.glossary.loader.PROJECT_ROOT", tmp_path)
    glossary = tmp_path / "glossary"
    glossary.mkdir()

    assert default_glossary_path("en", "uk") is None

    legacy = glossary / "names.yaml"
    legacy.write_text("terms: {}\n", encoding="utf-8")
    assert default_glossary_path("en", "ru") == legacy
    assert default_glossary_path("en", "uk") is None

    pair = glossary / "names.en-uk.yaml"
    pair.write_text("terms: {}\n", encoding="utf-8")
    assert default_glossary_path("en", "uk") == pair


def test_ukrainian_numbers_and_time_are_not_reported_missing():
    assert _missing_numbers("five ships", "п'ять кораблів") == []
    assert _missing_numbers("at 5:00 p.m.", "о п'ятій вечора") == []
    assert _missing_numbers("at 5:00 p.m.", "о 17:00") == []
    assert _missing_numbers("3 ships", "три кораблі") == []
    assert _missing_numbers("3 ships", "кораблі") == ["3"]
