from __future__ import annotations

import json

import pytest

from translator.config import Config
from translator.documents.epub import EpubDocument
from translator.llm.client import ChatResult
from translator.memory.analyzer import analyze_book, build_material, parse_json
from translator.memory.book import (
    Character,
    BookMemory,
    Term,
    load_memory,
    memory_from_dict,
    save_memory,
)
from translator.pipeline.runner import translate_chapters


def make_memory() -> BookMemory:
    return BookMemory(
        characters=[
            Character(
                name="Polostan",
                translation="Полостан",
                gender="f",
                speech="terse",
                aliases=["Polly"],
            ),
            Character(name="Unmentioned", translation="Неупомянутый"),
        ],
        terms=[
            Term(original="Bomb Light", translation="Свет бомбы"),
            Term(original="Heavy Water", translation="Тяжёлая вода"),
        ],
        style=["Past tense, dry ironic tone."],
        dialogue=["Use dashes, not quotation marks."],
    )


def test_prompt_block_matches_only_mentioned_entries():
    block = make_memory().prompt_block("Polostan saw the Bomb Light and nothing else.")
    assert "Bomb Light → Свет бомбы" in block
    assert "Heavy Water" not in block
    assert "Unmentioned" not in block
    assert "Polly" in block
    assert "Style:" in block
    assert "Dialogue:" in block


def test_prompt_block_empty_when_nothing_matches():
    assert make_memory().prompt_block("Plain unrelated sentence.") != ""
    empty = BookMemory(style=[], dialogue=[])
    empty.terms = [Term(original="Heavy Water", translation="Тяжёлая вода")]
    assert empty.prompt_block("Plain unrelated sentence.") == ""


def test_prompt_block_is_capped():
    memory = BookMemory()
    memory.terms = [Term(original=f"Term{i}", translation=f"Термин{i}") for i in range(500)]
    text = " ".join(f"Term{i}" for i in range(500))
    block = memory.prompt_block(text, max_chars=300)
    assert len(block) <= 320
    assert block.endswith("…[truncated]")


def test_memory_roundtrip(tmp_path):
    path = tmp_path / "book.yaml"
    save_memory(make_memory(), path)
    loaded = load_memory(path)
    assert loaded is not None
    assert loaded.characters[0].translation == "Полостан"
    assert loaded.characters[0].aliases == ["Polly"]
    assert loaded.terms[1].translation == "Тяжёлая вода"
    assert loaded.dialogue == ["Use dashes, not quotation marks."]


def test_load_missing_or_empty_returns_none(tmp_path):
    path = tmp_path / "empty.yaml"
    path.write_text("characters: []\nterms: []\nstyle: []\ndialogue: []\n", encoding="utf-8")
    assert load_memory(path) is None


def test_memory_from_dict_skips_invalid_entries():
    memory = memory_from_dict(
        {
            "characters": [{"name": ""}, "junk", {"name": "Ann", "speech": "gruff"}],
            "terms": [{"original": ""}, {"original": "Light", "translation": "Свет"}],
            "style": ["Short sentences."],
            "dialogue": [],
            "chapter_summaries": ["One"],
        }
    )
    assert [character.name for character in memory.characters] == ["Ann"]
    assert memory.characters[0].speech == "gruff"
    assert [term.original for term in memory.terms] == ["Light"]
    assert memory.chapter_summaries == ["One"]


def test_parse_json_accepts_fences_and_prose():
    raw = 'Here you go:\n```json\n{"style": ["dry"]}\n```\nThanks.'
    assert parse_json(raw) == {"style": ["dry"]}


def test_parse_json_rejects_garbage():
    with pytest.raises(ValueError, match="не JSON"):
        parse_json("I cannot do that.")


def test_build_material_marks_chapters_and_caps(sample_epub):
    document = EpubDocument(sample_epub)
    material = build_material(document.chapters, budget=1200, per_chapter_cap=300)
    assert "## Chapter 1: Chapter One" in material
    assert "## Chapter 2: Chapter Two" in material
    assert "Hello world" in material
    assert len(material) < 2000


class AnalyzerClient:
    def __init__(self) -> None:
        self.model = "fake-model"
        self.payloads = []

    def chat(self, system: str, user: str, json_format: bool = False) -> ChatResult:
        self.payloads.append((system, user, json_format))
        text = json.dumps(
            {
                "characters": [{"name": "Ann", "translation": "Энн"}],
                "terms": [{"original": "Bomb Light", "translation": "Свет бомбы"}],
                "style": ["Dry."],
                "dialogue": ["Dashes."],
                "chapter_summaries": ["Start."],
            }
        )
        return ChatResult(text=text, seconds=1.0)


def test_analyze_book_formats_target_language(sample_epub):
    document = EpubDocument(sample_epub)
    client = AnalyzerClient()
    memory = analyze_book(
        document.chapters, "Sample Book", "A. Writer", client, target_lang="ru"
    )
    system, user, json_format = client.payloads[0]
    assert json_format is True
    assert "Russian" in system
    assert "Russian" in user
    assert "Sample Book" in user
    assert "Chapter 1: Chapter One" in user
    assert memory.characters[0].translation == "Энн"
    assert memory.model == "fake-model"
    assert memory.created_at


class ContextCapturingClient:
    def __init__(self) -> None:
        self.prompts = []

    def chat(self, system: str, user: str) -> ChatResult:
        self.prompts.append(user)
        return ChatResult(text="Проза.", seconds=0.1)


def test_runner_injects_memory_into_prompt(sample_epub, tmp_path):
    document = EpubDocument(sample_epub)
    cfg = Config(max_chars=10000, max_blocks=10, tm_path=str(tmp_path / "tm.sqlite3"))
    client = ContextCapturingClient()
    memory = BookMemory(
        terms=[Term(original="the site", translation="этот сайт")],
        style=["Past tense."],
        dialogue=["Dashes."],
    )
    translate_chapters(document.chapters, cfg, client=client, memory=memory)
    joined = "\n".join(client.prompts)
    assert "BOOK MEMORY" in joined
    assert "the site → этот сайт" in joined
    assert "Past tense." in joined
