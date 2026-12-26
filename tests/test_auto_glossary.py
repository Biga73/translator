from __future__ import annotations

import json
import re

from translator.llm.client import ChatResult
from translator.memory.book import load_memory, save_memory
from translator.memory.glossary import build_glossary
from translator.memory.index import Candidate, lowercase_candidates


CANDIDATE_LINE = re.compile(r"^\d+\. (.+?) \| [^|]+ \| \d+ \|", re.MULTILINE)


class FakeClient:
    model = "fake-model"

    def __init__(self, responder) -> None:
        self.responder = responder
        self.calls = []

    def chat(self, system: str, user: str, json_format: bool = False) -> ChatResult:
        self.calls.append((system, user, json_format))
        return ChatResult(text=self.responder(user), seconds=0.1)


def originals(user: str) -> list[str]:
    return CANDIDATE_LINE.findall(user)


def entry(original: str, kind: str, translation: str, **extra) -> dict:
    return {"original": original, "kind": kind, "translation": translation, **extra}


def test_builds_memory_from_batches(tmp_path):
    candidates = [
        Candidate("Owen", 5, "word", contexts=["Owen arrived early."]),
        Candidate("heavy water", 9, "term", contexts=["The heavy water was cold."]),
        Candidate("the hotel", 8, "term", contexts=["The hotel was empty."]),
    ]

    def responder(user):
        answers = {
            "Owen": entry("Owen", "character", "Оуэн", gender="m", aliases=["Owen Crisp-Upjohn"]),
            "heavy water": entry("Heavy water", "term", "тяжёлая вода"),
            "the hotel": entry("the hotel", "skip", "", note="обычное слово"),
        }
        return json.dumps({"entries": [answers[name] for name in originals(user)]}, ensure_ascii=False)

    checkpoint = tmp_path / "glossary.partial.json"
    result = build_glossary(
        candidates,
        FakeClient(responder),
        target_lang="ru",
        source="book.epub",
        sha256="abc",
        checkpoint=checkpoint,
        batch_size=2,
        log=lambda _: None,
    )

    assert [character.name for character in result.memory.characters] == ["Owen"]
    assert result.memory.characters[0].translation == "Оуэн"
    assert result.memory.characters[0].gender == "m"
    assert result.memory.characters[0].aliases == ["Owen Crisp-Upjohn"]
    assert result.memory.characters[0].count == 5
    assert [term.original for term in result.memory.terms] == ["heavy water"]
    assert result.memory.terms[0].translation == "тяжёлая вода"
    assert result.memory.terms[0].kind == "term"
    assert result.kept == 2
    assert result.skipped == 1
    assert result.batches == 2
    assert checkpoint.exists()

    path = tmp_path / "book.yaml"
    save_memory(result.memory, path)
    loaded = load_memory(path)
    assert loaded is not None
    assert loaded.characters[0].count == 5


def test_resume_skips_processed_candidates(tmp_path):
    candidates = [Candidate("Owen", 5, "word", contexts=["Owen arrived."])]
    client = FakeClient(
        lambda user: json.dumps({"entries": [entry("Owen", "character", "Оуэн")]})
    )
    checkpoint = tmp_path / "partial.json"

    build_glossary(
        candidates, client, sha256="abc", checkpoint=checkpoint, log=lambda _: None
    )
    first_calls = len(client.calls)

    result = build_glossary(
        candidates, client, sha256="abc", checkpoint=checkpoint, log=lambda _: None
    )
    assert len(client.calls) == first_calls
    assert result.memory.characters[0].translation == "Оуэн"


def test_resume_is_ignored_for_another_file_version(tmp_path):
    candidates = [Candidate("Owen", 5, "word", contexts=["Owen arrived."])]
    client = FakeClient(
        lambda user: json.dumps({"entries": [entry("Owen", "character", "Оуэн")]})
    )
    checkpoint = tmp_path / "partial.json"

    build_glossary(candidates, client, sha256="old", checkpoint=checkpoint, log=lambda _: None)
    build_glossary(candidates, client, sha256="new", checkpoint=checkpoint, log=lambda _: None)
    assert len(client.calls) == 2


def test_resume_is_ignored_for_another_model(tmp_path):
    """Записи прежней модели не выдаются за классификацию новой: происхождение
    в памяти книги должно быть правдой, иначе смена модели незаметна.
    """
    candidates = [Candidate("Owen", 5, "word", contexts=["Owen arrived."])]
    client = FakeClient(
        lambda user: json.dumps({"entries": [entry("Owen", "character", "Оуэн")]})
    )
    checkpoint = tmp_path / "partial.json"

    build_glossary(
        candidates, client, sha256="abc", model="gemma4-31b", checkpoint=checkpoint, log=lambda _: None
    )
    result = build_glossary(
        candidates,
        client,
        sha256="abc",
        model="translategemma-27b",
        checkpoint=checkpoint,
        log=lambda _: None,
    )

    assert len(client.calls) == 2, "смена модели пересобирает классификацию"
    assert result.memory.model == "translategemma-27b"


def test_resume_is_ignored_for_another_language_pair(tmp_path):
    candidates = [Candidate("Owen", 5, "word", contexts=["Owen arrived."])]
    client = FakeClient(
        lambda user: json.dumps({"entries": [entry("Owen", "character", "Оуэн")]})
    )
    checkpoint = tmp_path / "partial.json"

    build_glossary(
        candidates,
        client,
        sha256="abc",
        source_lang="en",
        target_lang="ru",
        checkpoint=checkpoint,
        log=lambda _: None,
    )
    result = build_glossary(
        candidates,
        client,
        sha256="abc",
        source_lang="en",
        target_lang="uk",
        checkpoint=checkpoint,
        log=lambda _: None,
    )

    assert len(client.calls) == 2, "контрольная точка не переезжает между парами"
    assert result.memory.target_lang == "uk"


def test_wrong_field_types_are_dropped_not_fatal():
    """Валидный JSON с мусорным типом поля не валит сборку.

    aliases: 42 раньше уходило TypeError'ом мимо перехвата ValueError — батч
    не дробился и не сообщал проблему; строка разворачивалась в буквы A/B/C.
    """
    candidates = [Candidate("Owen", 5, "word"), Candidate("Aurora", 3, "word")]

    def responder(user):
        answers = {
            "Owen": entry("Owen", "character", "Оуэн", aliases=42),
            "Aurora": entry("Aurora", "character", "Аврора", aliases="Jo"),
        }
        return json.dumps({"entries": [answers[name] for name in originals(user)]})

    result = build_glossary(candidates, FakeClient(responder), log=lambda _: None)

    assert [character.name for character in result.memory.characters] == ["Owen", "Aurora"]
    assert result.memory.characters[0].aliases == [], "число — мусор"
    assert result.memory.characters[1].aliases == ["Jo"], (
        "строка — один элемент, а не буквы A/B/C"
    )


def test_drops_invented_entries_and_empty_translations():
    candidates = [Candidate("Owen", 5, "word"), Candidate("Aurora", 3, "word")]
    client = FakeClient(
        lambda user: json.dumps(
            {
                "entries": [
                    entry("Owen", "character", ""),
                    entry("Ghost", "character", "Призрак"),
                    entry("Aurora", "character", "Аврора"),
                ]
            }
        )
    )
    result = build_glossary(candidates, client, log=lambda _: None)
    assert [character.name for character in result.memory.characters] == ["Aurora"]


def test_invalid_json_is_split_and_reported():
    candidates = [Candidate(f"Name{i}", 2, "word") for i in range(4)]
    client = FakeClient(lambda user: "I cannot do that")

    result = build_glossary(candidates, client, log=lambda _: None)

    assert len(result.failed) == 4
    assert not result.memory.characters
    assert len(client.calls) == 7


def test_dead_server_fails_candidates_instead_of_killing_the_run():
    """LlamaError — тот же «батч не разобран»: батч дробится, одиночки уходят
    в failed с причиной. Обрыв по лимиту генерации дробится тем же путём."""
    from translator.llm.server import LlamaError

    class DeadClient:
        model = "fake-model"

        def chat(self, system: str, user: str, json_format: bool = False) -> ChatResult:
            raise LlamaError("llama-server недоступен по адресу http://127.0.0.1:8081")

    candidates = [Candidate(f"Name{i}", 2, "word") for i in range(4)]
    result = build_glossary(candidates, DeadClient(), log=lambda _: None)

    assert len(result.failed) == 4
    assert all("llama-server недоступен" in message for message in result.failed)
    assert not result.memory.characters


def test_omitted_candidates_are_reported():
    candidates = [Candidate("Owen", 5, "word"), Candidate("Aurora", 3, "word")]
    client = FakeClient(
        lambda user: json.dumps({"entries": [entry("Owen", "character", "Оуэн")]})
    )
    result = build_glossary(candidates, client, log=lambda _: None)
    assert result.unanswered == ["Aurora"]


def test_lowercase_candidates_find_multiword_terms():
    text = "The heavy water was cold. " * 9 + "He drank heavy water daily. " * 2
    found = {candidate.text: candidate.count for candidate in lowercase_candidates(text)}
    assert found.get("heavy water", 0) >= 8
    assert "the heavy water" not in found


def test_lowercase_candidates_skip_common_speech():
    text = "I don't know what he said. " * 9
    found = {candidate.text for candidate in lowercase_candidates(text)}
    assert "don't know" not in found
    assert "know what" not in found


def test_ngram_requires_adjacent_words():
    """Заглавный токен между словами разрывает n-грамму: «heavy John water»
    не даёт «heavy water» — слова не соседи исходника."""
    text = "It was heavy John water after the rain. " * 8
    found = {candidate.text for candidate in lowercase_candidates(text)}
    assert "heavy water" not in found


def test_ngram_does_not_cross_punctuation():
    """Знак между словами — тоже разрыв: «heavy, cold water» не собирает
    «heavy cold» и «heavy water» из несмежных слов."""
    text = "The heavy, cold water rose. " * 8
    found = {candidate.text for candidate in lowercase_candidates(text)}
    assert "heavy water" not in found
    assert "heavy cold" not in found


def test_ngram_does_not_cross_block_boundary():
    """Блоки склеиваются переносом строки: слова по разные стороны границы
    не соседи, и термин через неё не собирается."""
    text = "The mine was heavy\nwater flooded the shaft. " * 8
    found = {candidate.text for candidate in lowercase_candidates(text)}
    assert "heavy water" not in found
