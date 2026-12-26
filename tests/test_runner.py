from __future__ import annotations

import re

from ebooklib import epub

from translator.config import Config
from translator.documents.epub import EpubDocument
from translator.llm import prompts
from translator.llm.client import ChatResult, LlamaError
from translator.quality.qa import Issue
from translator.pipeline.runner import Stats, translate_chapters
from translator.tm.store import TranslationMemory


def write_book(path, blocks: list[str]) -> None:
    book = epub.EpubBook()
    book.set_identifier("verbatim-book")
    book.set_title("Verbatim Book")
    book.set_language("en")
    chapter = epub.EpubHtml(title="Chapter", file_name="ch1.xhtml", lang="en")
    chapter.content = "".join(f"<p>{text}</p>" for text in blocks)
    book.add_item(chapter)
    book.toc = (chapter,)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", chapter]
    epub.write_epub(str(path), book)


class FakeClient:
    def __init__(self, mode: str = "chunk") -> None:
        self.mode = mode
        self.calls = 0

    def chat(self, system: str, user: str) -> ChatResult:
        self.calls += 1
        if self.mode == "chunk" and "[[" in user:
            markers = re.findall(r"\[\[(\d+)\]\]\s*(.+)", user)
            text = "\n".join(f"[[{number}]] РУ:{content}" for number, content in markers)
        elif self.mode == "garbage" and "[[" in user:
            text = "Извините, не могу."
        else:
            text = "РУ:" + user.strip().splitlines()[-1]
        return ChatResult(text=text, seconds=0.1, prompt_tokens=10, eval_tokens=10)


class ExplodingClient:
    def chat(self, system: str, user: str) -> ChatResult:
        raise AssertionError("TM должна была отдать переводы без вызова модели")


class FailingClient:
    def chat(self, system: str, user: str) -> ChatResult:
        raise LlamaError("сервер недоступен")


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


class MalformedMarkerClient:
    def __init__(self, translation: str) -> None:
        self.translation = translation

    def chat(self, system: str, user: str) -> ChatResult:
        markers = re.findall(r"^\[\[(\d+)\]\]", user, re.MULTILINE)
        if markers:
            text = "\n".join(f"[[{number}]] {self.translation}" for number in markers)
        else:
            text = self.translation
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
    assert all(text.startswith("РУ:") for text in flat)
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


def test_verbatim_blocks_are_cached_and_not_retried(tmp_path):
    path = tmp_path / "verbatim.epub"
    write_book(
        path,
        [
            "44",
            "v3.1",
            "www.randomhouse.ca",
            "Copyright © 2013 1310945 Ontario Inc.",
        ],
    )
    document = EpubDocument(path)
    cfg = make_config(tmp_path)
    tm = TranslationMemory(tmp_path / "tm.sqlite3")
    stats, _ = translate_chapters(document.chapters, cfg, client=EchoClient(), tm=tm)
    assert stats.verbatim == 4
    assert stats.failed == 0
    assert tm.count() == 4
    tm.close()

    tm = TranslationMemory(tmp_path / "tm.sqlite3")
    stats, _ = translate_chapters(document.chapters, cfg, client=ExplodingClient(), tm=tm)
    assert stats.cached == 4
    assert stats.translated == 0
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
    assert all(text.startswith("РУ:") for text in flat)


def test_malformed_closing_marker_is_normalized(tmp_path):
    path = tmp_path / "inline.epub"
    write_book(path, ["He could <em>not</em> go."])
    document = EpubDocument(path)
    tm = TranslationMemory(tmp_path / "tm.sqlite3")
    stats, targets = translate_chapters(
        document.chapters,
        make_config(tmp_path),
        client=MalformedMarkerClient("Он не мог ⟦1⟧не/1] пойти."),
        tm=tm,
    )
    assert stats.translated == 1
    assert targets[0][0] == "Он не мог ⟦1⟧не⟦/1⟧ пойти."
    assert tm.get("He could ⟦1⟧not⟦/1⟧ go.", "en", "ru") == targets[0][0]
    tm.close()


def test_malformed_closing_marker_is_not_cached(tmp_path):
    path = tmp_path / "inline.epub"
    write_book(path, ["Thank you, ma’am."])
    document = EpubDocument(path)
    tm = TranslationMemory(tmp_path / "tm.sqlite3")
    stats, targets = translate_chapters(
        document.chapters,
        make_config(tmp_path),
        client=MalformedMarkerClient("/1]] «Спасибо, мэм»."),
        tm=tm,
    )
    assert stats.translated == 1
    assert "/1]" not in targets[0][0]
    assert "/1]" not in (tm.get("Thank you, ma’am.", "en", "ru") or "")
    tm.close()


def test_cached_malformed_marker_is_retranslated(tmp_path):
    path = tmp_path / "inline.epub"
    write_book(path, ["Thank you, ma’am."])
    document = EpubDocument(path)
    cfg = make_config(tmp_path)
    tm = TranslationMemory(tmp_path / "tm.sqlite3")
    tm.put("Thank you, ma’am.", "/1]] «Спасибо, мэм».", "en", "ru")
    tm.commit()
    stats, targets = translate_chapters(
        document.chapters, cfg, client=FakeClient(), tm=tm
    )
    assert stats.cached == 0
    assert stats.translated == 1
    assert targets[0][0].startswith("РУ:")
    tm.close()


class LatinClient:
    """Ответ модели — латиницей и без шаблонной фразы отказа."""

    def chat(self, system: str, user: str) -> ChatResult:
        return ChatResult(text="Go quickly.", seconds=0.1, prompt_tokens=10, eval_tokens=10)


def test_latin_answer_never_reaches_the_tm(tmp_path):
    source = "The door opened slowly, and he stepped out into the rain."
    path = tmp_path / "latin.epub"
    write_book(path, [source])
    document = EpubDocument(path)
    tm = TranslationMemory(tmp_path / "tm.sqlite3")
    stats, targets = translate_chapters(
        document.chapters, make_config(tmp_path), client=LatinClient(), tm=tm
    )
    assert stats.failed == 1
    assert tm.get(source, "en", "ru") is None
    assert targets[0][0] == source
    assert any(issue.message == "в переводе нет кириллицы" for issue in stats.issues)
    tm.close()


class MarkerLossClient:
    """Ответ чанка — без маркеров inline, повтор одного блока — как настроено."""

    def __init__(self, retry_keeps: bool) -> None:
        self.retry_keeps = retry_keeps
        self.retry_prompts: list[str] = []

    def chat(self, system: str, user: str) -> ChatResult:
        markers = re.findall(r"^\[\[(\d+)\]\]", user, re.MULTILINE)
        if markers:
            text = "\n".join(f"[[{number}]] Он не мог не пойти." for number in markers)
        else:
            self.retry_prompts.append(user)
            text = (
                "Он не мог ⟦1⟧не⟦/1⟧ пойти."
                if self.retry_keeps
                else "Он не мог вовсе не пойти."
            )
        return ChatResult(text=text, seconds=0.1, prompt_tokens=10, eval_tokens=10)


def inline_stats(tmp_path, client):
    path = tmp_path / "inline.epub"
    write_book(path, ["He could <em>not</em> go."])
    document = EpubDocument(path)
    tm = TranslationMemory(tmp_path / "tm.sqlite3")
    stats, targets = translate_chapters(
        document.chapters, make_config(tmp_path), client=client, tm=tm
    )
    tm.close()
    return stats, targets


def test_lost_inline_markers_are_retried_once(tmp_path):
    client = MarkerLossClient(retry_keeps=True)
    stats, targets = inline_stats(tmp_path, client)

    assert stats.inline_retried == 1
    assert stats.inline_kept == 1
    assert targets[0][0] == "Он не мог ⟦1⟧не⟦/1⟧ пойти."
    assert not [issue for issue in stats.issues if "inline" in issue.message]
    # Напоминание про маркеры должно быть в самом повторном запросе.
    assert "⟦1⟧" in client.retry_prompts[0]


def test_retried_inline_block_is_cached_with_markers(tmp_path):
    path = tmp_path / "inline.epub"
    write_book(path, ["He could <em>not</em> go."])
    document = EpubDocument(path)
    cfg = make_config(tmp_path)
    tm = TranslationMemory(tmp_path / "tm.sqlite3")
    translate_chapters(document.chapters, cfg, client=MarkerLossClient(True), tm=tm)
    tm.close()

    tm = TranslationMemory(tmp_path / "tm.sqlite3")
    stats, targets = translate_chapters(document.chapters, cfg, client=ExplodingClient(), tm=tm)
    assert stats.cached == 1
    assert targets[0][0] == "Он не мог ⟦1⟧не⟦/1⟧ пойти."
    tm.close()


def test_inline_retry_falls_back_to_stripped_text(tmp_path):
    client = MarkerLossClient(retry_keeps=False)
    stats, targets = inline_stats(tmp_path, client)

    assert stats.inline_retried == 1
    assert stats.inline_kept == 0
    assert "⟦" not in targets[0][0]
    assert [issue.message for issue in stats.issues if "inline" in issue.message] == [
        "inline-разметка не сохранена"
    ]


def test_block_with_markers_kept_is_not_retried(tmp_path):
    path = tmp_path / "inline.epub"
    write_book(path, ["He could <em>not</em> go."])
    document = EpubDocument(path)
    stats, _ = translate_chapters(
        document.chapters,
        make_config(tmp_path),
        client=MalformedMarkerClient("Он не мог ⟦1⟧не⟦/1⟧ пойти."),
        tm=None,
    )
    assert stats.inline_retried == 0


def test_single_prompt_reminds_about_markers_only_when_present():
    with_markers = prompts.single_user_prompt("He could ⟦1⟧not⟦/1⟧ go.", "ru")
    plain = prompts.single_user_prompt("He could not go.", "ru")

    assert "⟦1⟧" in with_markers.split("He could")[0]
    assert "⟦1⟧" not in plain


def test_stats_journal_shape_is_published_by_the_runner_itself():
    """Один формат журнала на CLI и студию: две копии разъезжаются молча.

    Наборе полей тут проверяется не порядок, а состав: по журналу нужно суметь
    сказать, чем один ночной прогон отличался от другого.
    """
    stats = Stats(
        chapters=2, segments=30, cached=4, translated=24, verbatim=2, pending=6,
        fallbacks=1, inline_retried=3, inline_kept=2, failed=1,
        seconds=10.0, llm_seconds=30.0, prompt_tokens=1200, eval_tokens=600,
    )
    stats.issues.append(Issue(0, 0, "нет перевода"))
    record = stats.as_dict()

    assert record == {
        "chapters": 2, "segments": 30, "cached": 4, "translated": 24, "verbatim": 2,
        "pending": 6, "fallbacks": 1, "inline_retried": 3, "inline_kept": 2, "failed": 1,
        "seconds": 10.0, "llm_seconds": 30.0, "tokens_per_second": 60.0,
        "prompt_tokens": 1200, "eval_tokens": 600, "issues": 1, "cancelled": False,
    }
    # Wall time и сумма запросов — разные числа при parallel > 1; без второго поля
    # нельзя сказать, упор был в GPU или в нитях.
    assert record["llm_seconds"] == 3 * record["seconds"]


def test_stats_journal_of_an_empty_run_still_has_every_key():
    assert set(Stats().as_dict()) == set(Stats(seconds=1.0).as_dict())
    assert Stats().as_dict()["tokens_per_second"] == 0.0, "нулевой прогон не делит на ноль"
