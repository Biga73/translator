from __future__ import annotations

import re

from translator.config import Config
from translator.documents.epub import EpubDocument
from translator.llm.client import ChatResult, OllamaError
from translator.pipeline.runner import translate_chapters
from translator.tm.store import TranslationMemory


class FakeClient:
    def __init__(self, mode: str = "chunk") -> None:
        self.mode = mode
        self.calls = 0

    def chat(self, system: str, user: str) -> ChatResult:
        self.calls += 1
        if self.mode == "chunk" and "[[" in user:
            markers = re.findall(r"\[\[(\d+)\]\]\s*(.+)", user)
            text = "\n".join(f"[[{number}]] RU:{content}" for number, content in markers)
        elif self.mode == "garbage" and "[[" in user:
            text = "Извините, не могу."
        else:
            text = "RU:" + user.strip().splitlines()[-1]
        return ChatResult(text=text, seconds=0.1, prompt_tokens=10, eval_tokens=10)


class ExplodingClient:
    def chat(self, system: str, user: str) -> ChatResult:
        raise AssertionError("TM должна была отдать переводы без вызова модели")


class FailingClient:
    def chat(self, system: str, user: str) -> ChatResult:
        raise OllamaError("Ollama недоступна")


class RefusingClient:
    def chat(self, system: str, user: str) -> ChatResult:
        return ChatResult(text="I cannot do that", seconds=0.1, prompt_tokens=10, eval_tokens=10)


class EchoClient:
    def chat(self, system: str, user: str) -> ChatResult:
        markers = re.findall(r"^\[\[(\d+)\]\]\s*(.+)$", user, re.MULTILINE)
        if markers:
            text = "\n".join(f"[[{number}]] {content}" for number, content in markers)
        else:
            text = user.strip().splitlines()[-1]
        return ChatResult(text=text, seconds=0.1, prompt_tokens=10, eval_tokens=10)


def make_config(tmp_path) -> Config:
    return Config(
        max_chars=10000,
        max_blocks=10,
        tm_path=str(tmp_path / "tm.sqlite3"),
    )


def test_translates_all_segments(sample_epub, tmp_path):
    document = EpubDocument(sample_epub)
    tm = TranslationMemory(tmp_path / "tm.sqlite3")
    stats, targets = translate_chapters(
        document.chapters, make_config(tmp_path), client=FakeClient(), tm=tm
    )
    flat = [text for chapter in targets for text in chapter]
    assert len(flat) == stats.segments
    assert all(text.startswith("RU:") for text in flat)
    assert stats.cached == 0
    assert tm.count() == stats.segments
    tm.close()


def test_second_run_uses_tm(sample_epub, tmp_path):
    document = EpubDocument(sample_epub)
    cfg = make_config(tmp_path)
    tm = TranslationMemory(tmp_path / "tm.sqlite3")
    translate_chapters(document.chapters, cfg, client=FakeClient(), tm=tm)
    tm.close()

    tm = TranslationMemory(tmp_path / "tm.sqlite3")
    stats, targets = translate_chapters(
        document.chapters, cfg, client=ExplodingClient(), tm=tm
    )
    assert stats.cached == stats.segments
    assert stats.translated == 0
    tm.close()


class CountingTM(TranslationMemory):
    def __init__(self, path) -> None:
        super().__init__(path)
        self.commits = 0

    def commit(self) -> None:
        self.commits += 1
        super().commit()


def test_tm_is_committed_after_each_chunk(sample_epub, tmp_path):
    document = EpubDocument(sample_epub)
    cfg = Config(max_chars=10000, max_blocks=1, tm_path=str(tmp_path / "tm.sqlite3"))
    tm = CountingTM(tmp_path / "tm.sqlite3")
    stats, _ = translate_chapters(document.chapters, cfg, client=FakeClient(), tm=tm)
    assert stats.translated == stats.segments
    assert tm.commits >= stats.segments
    tm.close()


def test_model_failure_does_not_write_source_into_tm(sample_epub, tmp_path):
    document = EpubDocument(sample_epub)
    tm = TranslationMemory(tmp_path / "tm.sqlite3")
    stats, _ = translate_chapters(
        document.chapters, make_config(tmp_path), client=FailingClient(), tm=tm
    )
    assert stats.failed == stats.segments
    assert stats.translated == 0
    assert tm.count() == 0
    tm.close()


def test_refusal_is_not_cached(sample_epub, tmp_path):
    document = EpubDocument(sample_epub)
    tm = TranslationMemory(tmp_path / "tm.sqlite3")
    stats, targets = translate_chapters(
        document.chapters, make_config(tmp_path), client=RefusingClient(), tm=tm
    )
    assert stats.failed == stats.segments
    assert stats.translated == 0
    assert tm.count() == 0
    assert all("I cannot" not in text for chapter in targets for text in chapter)
    tm.close()


def test_untranslated_answer_is_not_cached(sample_epub, tmp_path):
    document = EpubDocument(sample_epub)
    tm = TranslationMemory(tmp_path / "tm.sqlite3")
    stats, _ = translate_chapters(
        document.chapters, make_config(tmp_path), client=EchoClient(), tm=tm
    )
    assert stats.failed == stats.segments
    assert tm.count() == 0
    tm.close()


def test_failed_segments_are_retried_on_next_run(sample_epub, tmp_path):
    document = EpubDocument(sample_epub)
    cfg = make_config(tmp_path)
    tm = TranslationMemory(tmp_path / "tm.sqlite3")
    translate_chapters(document.chapters, cfg, client=FailingClient(), tm=tm)
    tm.close()

    tm = TranslationMemory(tmp_path / "tm.sqlite3")
    stats, _ = translate_chapters(document.chapters, cfg, client=FakeClient(), tm=tm)
    assert stats.cached == 0
    assert stats.translated == stats.segments
    assert tm.count() == stats.segments
    tm.close()


def test_fallback_when_markers_broken(sample_epub, tmp_path):
    document = EpubDocument(sample_epub)
    stats, targets = translate_chapters(
        document.chapters,
        make_config(tmp_path),
        client=FakeClient(mode="garbage"),
        tm=None,
    )
    assert stats.fallbacks == stats.segments
    flat = [text for chapter in targets for text in chapter]
    assert all(text.startswith("RU:") for text in flat)
