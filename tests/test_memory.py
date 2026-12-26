from __future__ import annotations

import json

import pytest

from translator.config import Config
from translator.documents.epub import EpubDocument
from translator.llm.client import ChatResult, estimate_tokens
from translator.memory.analyzer import (
    ANALYZER_SYSTEM,
    MATERIAL_BUDGET,
    analyzer_num_ctx,
    analyzer_output_budget,
    analyze_book,
    build_material,
    parse_json,
)
from translator.memory.book import (
    Character,
    BookMemory,
    Term,
    load_memory,
    memory_from_dict,
    merge_memory,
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


def test_prompt_block_keeps_style_when_terms_do_not_fit():
    memory = BookMemory(
        style=["Past tense, dry tone."],
        dialogue=["Use dashes."],
        terms=[
            Term(original=f"Term{i}", translation="Очень длинный перевод термина")
            for i in range(200)
        ],
    )
    text = " ".join(f"Term{i}" for i in range(200))
    block = memory.prompt_block(text, max_chars=250)
    assert "Style: Past tense, dry tone." in block
    assert "Dialogue: Use dashes." in block
    assert block.endswith("…[truncated]")
    assert len(block) <= 270


def test_merge_memory_keeps_manual_edits():
    existing = BookMemory(
        sha256="abc",
        characters=[
            Character(
                name="Ann",
                translation="Энн",
                speech="gruff",
                aliases=["Annie"],
                description="Ручное описание",
            )
        ],
        terms=[Term(original="Light", translation="Свет ручной", notes="ручная заметка")],
        style=["Manual rule."],
        dialogue=["Manual dialogue."],
        chapter_summaries=["old summary"],
    )
    fresh = BookMemory(
        sha256="abc",
        characters=[Character(name="ann", translation="Анна"), Character(name="Bob", translation="Боб")],
        terms=[Term(original="light", translation="Свет"), Term(original="Dark", translation="Тьма")],
        style=["Fresh rule.", "Manual rule."],
        dialogue=[],
        chapter_summaries=["new summary"],
    )
    merged = merge_memory(existing, fresh)

    ann = next(character for character in merged.characters if character.name.casefold() == "ann")
    assert ann.translation == "Энн"
    assert ann.speech == "gruff"
    assert ann.aliases == ["Annie"]
    assert ann.description == "Ручное описание"
    assert any(character.name == "Bob" for character in merged.characters)

    assert [term.original for term in merged.terms] == ["Light", "Dark"]
    assert merged.terms[0].translation == "Свет ручной"
    assert merged.terms[0].notes == "ручная заметка"
    assert merged.style == ["Manual rule.", "Fresh rule."]
    assert merged.dialogue == ["Manual dialogue."]
    assert merged.chapter_summaries == ["new summary"]


def test_memory_roundtrip(tmp_path):
    path = tmp_path / "book.yaml"
    save_memory(make_memory(), path)
    loaded = load_memory(path)
    assert loaded is not None
    assert loaded.characters[0].translation == "Полостан"
    assert loaded.characters[0].aliases == ["Polly"]
    assert loaded.terms[1].translation == "Тяжёлая вода"
    assert loaded.dialogue == ["Use dashes, not quotation marks."]


def test_failed_memory_write_keeps_the_previous_file(tmp_path, monkeypatch):
    """Файл памяти правят руками: оборванная запись не съедает ручные правки."""
    import translator.memory.book as book_module

    path = tmp_path / "book.epub.ru.yaml"
    save_memory(make_memory(), path)
    before = path.read_text(encoding="utf-8")
    path.write_text(before + "# ручная правка перевода\n", encoding="utf-8")
    hand_edited = path.read_text(encoding="utf-8")

    def explode(fd):
        raise OSError("диск кончился")

    monkeypatch.setattr(book_module.os, "fsync", explode)
    with pytest.raises(OSError):
        save_memory(make_memory(), path)

    assert path.read_text(encoding="utf-8") == hand_edited
    assert [item.name for item in tmp_path.iterdir() if item.name.startswith(".")] == []


def test_memory_write_is_checked_by_reading_it_back(tmp_path, monkeypatch):
    """Усечённый YAML пишется «успешно», но не перечитывается целиком."""
    import yaml

    import translator.memory.book as book_module

    path = tmp_path / "book.epub.ru.yaml"
    save_memory(make_memory(), path)
    hand_edited = path.read_text(encoding="utf-8") + "# правка руками\n"
    path.write_text(hand_edited, encoding="utf-8")
    real_dump = yaml.safe_dump

    def cut(data, **kwargs):
        return "\n".join(real_dump(data, **kwargs).splitlines()[:-1]) + "\n"

    monkeypatch.setattr(book_module.yaml, "safe_dump", cut)
    with pytest.raises(ValueError):
        save_memory(make_memory(), path)

    assert path.read_text(encoding="utf-8") == hand_edited
    assert [item.name for item in tmp_path.iterdir() if item.name.startswith(".")] == []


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


def test_memory_from_dict_tolerates_wrong_field_types():
    """Файл памяти правят руками: число вместо списка не должно ронять загрузку.

    aliases: 42 ловился TypeError'ом выше любого перехвата — `translator
    translate` умирал с трейсом вместо чтения остальной памяти.
    """
    memory = memory_from_dict(
        {
            "characters": [
                {"name": "Ann", "aliases": 42},
                {"name": "Bob", "aliases": "Bobek"},
            ],
            "terms": [{"original": "Light", "translation": "Свет", "count": "many"}],
            "style": "Короткие фразы",
            "dialogue": 7,
        }
    )
    assert [character.name for character in memory.characters] == ["Ann", "Bob"]
    assert memory.characters[0].aliases == [], "число — мусор"
    assert memory.characters[1].aliases == ["Bobek"], "строка — один элемент, а не буквы"
    assert memory.style == ["Короткие фразы"]
    assert memory.dialogue == []
    assert memory.terms[0].count == 0, "счётчик словом — ноль, не падение"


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


class _TextChapter:
    def __init__(self, title: str, texts: list[str]) -> None:
        self.title = title
        self._texts = texts

    def texts(self) -> list[str]:
        return list(self._texts)


def test_build_material_keeps_global_budget():
    """200 глав при «минимуме 300 на главу» давали 60k символов вместо бюджета
    48k: пол выжимал бюджет вверх. Теперь глава берёт долю остатка, и вся
    выжимка — заголовки и стыковочные переносы включительно — укладывается
    в бюджет."""
    chapters = [_TextChapter(f"Ch {number}", ["word " * 200]) for number in range(200)]
    material = build_material(chapters, budget=MATERIAL_BUDGET)
    assert len(material) <= MATERIAL_BUDGET
    assert material.count("## Chapter") == 200, "список глав не режется"
    assert "## Chapter 200" in material


def test_build_material_reads_long_block_partially():
    """Первый абзац длиннее лимита главы раньше выбрасывался целиком: глава
    состояла из одного «[truncated]» без единого знака содержания. Теперь
    читается начало блока до лимита."""
    long_text = "It began in the mine shaft. " * 100
    chapters = [
        _TextChapter("Long", [long_text]),
        _TextChapter("Short", ["A short line."]),
    ]
    material = build_material(chapters, budget=1200, per_chapter_cap=300)
    first = material.split("## Chapter 2")[0]
    assert "It began in the mine shaft." in first, "начало блока читается"
    assert "…[truncated]" in first, "пометка об обрезке остаётся"
    assert "A short line." in material


def test_analyzer_num_ctx_covers_prompt_and_answer():
    """Окно слота считается из фактической выжимки и плана ответа: прежняя
    константа 16384 полной выжимке на 48k символов вместе с ответом не
    влезала, а короткой книге брала вдвое больше окна, чем нужно."""
    full = "word " * 9_600  # 48k символов — полный бюджет
    need_full = analyzer_num_ctx(full, chapters=200)
    assert need_full >= estimate_tokens(full) + analyzer_output_budget(200)
    short = analyzer_num_ctx("word " * 1_000, chapters=5)
    assert short < 16_384
    assert estimate_tokens(ANALYZER_SYSTEM) > 0


class AnalyzerClient:
    def __init__(self) -> None:
        self.model = "fake-model"
        self.payloads = []

    def chat(
        self,
        system: str,
        user: str,
        json_format: bool = False,
        max_tokens: int | None = None,
    ) -> ChatResult:
        self.payloads.append((system, user, json_format, max_tokens))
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
    system, user, json_format, max_tokens = client.payloads[0]
    assert json_format is True
    assert "Russian" in system
    assert "Russian" in user
    assert "Sample Book" in user
    # Предел генерации от числа глав, а не от размера промпта: паре «выжимка +
    # ответ» нужно влезть в окно слота (см. analyzer_num_ctx).
    assert max_tokens == analyzer_output_budget(len(document.chapters))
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
