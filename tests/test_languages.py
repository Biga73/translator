from __future__ import annotations

from pathlib import Path

import pytest

from translator.glossary.loader import default_glossary_path
from translator.llm.prompts import ensure_lang
from translator.memory.analyzer import (
    default_memory_path,
    load_book_memory,
    memory_belongs_to,
    memory_file,
)
from translator.quality.audit import _missing_numbers


def test_language_aliases_are_normalized():
    assert ensure_lang("UA") == "uk"
    assert ensure_lang("eng") == "en"
    with pytest.raises(ValueError):
        ensure_lang("xx")


def test_memory_path_is_per_language_pair(tmp_path, monkeypatch):
    monkeypatch.setattr("translator.memory.analyzer.PROJECT_ROOT", tmp_path)
    source = tmp_path / "input" / "book.epub"

    assert default_memory_path(source, "ru").name == "book.epub.ru.yaml"
    assert default_memory_path(source, "uk").name == "book.epub.uk.yaml"


def test_memory_read_falls_back_to_old_names_without_touching_them(tmp_path, monkeypatch):
    """Память прежних имён читается, но писаться в неё ничего не должно.

    `book.yaml` до ключа формата belonged файлу с тем же stem — каким именно,
    знает только поле `source`, поэтому чужой файл остаётся чужим.
    """
    monkeypatch.setattr("translator.memory.analyzer.PROJECT_ROOT", tmp_path)
    base = tmp_path / "data" / "memory"
    base.mkdir(parents=True)
    source = tmp_path / "input" / "book.epub"

    assert memory_file(source, "ru") == base / "book.epub.ru.yaml"

    legacy = base / "book.yaml"
    legacy.write_text("characters: []\n", encoding="utf-8")
    assert memory_file(source, "ru") == legacy
    assert memory_file(source, "uk") == base / "book.epub.uk.yaml"

    paired = base / "book.uk.yaml"
    paired.write_text("characters: []\n", encoding="utf-8")
    assert memory_file(source, "uk") == paired


def test_memory_ownership_follows_the_recorded_source(tmp_path):
    """Чужая память не подмешивается; своя — подмешивается и при пересборке.

    Анализатор пишет в память имя файла без папки, поэтому одноимённые книги из
    разных каталогов различить нельзя — это остаётся за именем артефакта. Если же
    в поле `source` путь, он обязан совпасть с переводимым файлом.
    """
    from translator.memory.book import BookMemory

    mine = tmp_path / "series" / "dune.epub"
    other = tmp_path / "archive" / "dune.epub"
    mine.parent.mkdir()
    other.parent.mkdir()
    mine.write_bytes(b"x")
    other.write_bytes(b"y")

    by_name = tmp_path / "book.epub.ru.yaml"
    by_name.write_text("source: dune.epub\nstyle: [Реплики через тире]\n", encoding="utf-8")
    assert load_book_memory(by_name, mine) is not None
    assert load_book_memory(by_name, other) is not None, "имя без папки — совпадает"

    by_path = tmp_path / "other.epub.ru.yaml"
    by_path.write_text(
        f"source: {other.as_posix()}\nstyle: [Реплики через тире]\n", encoding="utf-8"
    )
    assert load_book_memory(by_path, mine) is None
    assert load_book_memory(by_path, other) is not None

    # память из версии без поля `source` считаем своей
    assert memory_belongs_to(BookMemory(), mine) is True


def test_memory_of_another_pair_is_not_used(tmp_path):
    """Ручная память другой пары не подмешивается: RU-имена в UK-переводе — брак.

    Явно переданный файл памяти другого языка не отвергался: термины с русскими
    переводами попадали в промпт украинского прогона. Память без записанной пары
    (прежние версии) остаётся годной.
    """
    memory_file = tmp_path / "book.epub.uk.yaml"
    memory_file.write_text(
        "source: dune.epub\n"
        "source_lang: en\n"
        "target_lang: ru\n"
        "terms:\n  - original: sandworm\n    translation: песчаный червь\n",
        encoding="utf-8",
    )
    source = tmp_path / "dune.epub"
    source.write_bytes(b"x")

    messages: list[str] = []
    assert (
        load_book_memory(
            memory_file, source, progress=messages.append, source_lang="en", target_lang="uk"
        )
        is None
    ), "память RU-пары не подмешивается в UK-перевод"
    assert messages and "en→ru" in messages[0], "причина отказа обязана называть обе пары"

    # память прежних версий без полей пары — годна
    legacy = tmp_path / "legacy.yaml"
    legacy.write_text("source: dune.epub\nstyle: [Реплики через тире]\n", encoding="utf-8")
    assert load_book_memory(legacy, source, source_lang="en", target_lang="uk") is not None

    # та же пара — годна
    assert load_book_memory(memory_file, source, source_lang="en", target_lang="ru") is not None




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
