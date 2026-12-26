from __future__ import annotations

from dataclasses import asdict

import pytest
from ebooklib import epub

from translator.llm.client import ChatResult, LlamaError
from translator.quality import semantic
from translator.quality.audit import Finding, block_pairs
from translator.quality.repair import select_findings
from translator.quality.semantic import count_sentences, scan_semantic, verdict


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # многоточие с пробелами внутри фразы — не три конца предложения
        (
            "‘Honestly, darling,’ Marta said. ‘The way you arranged the shelf, "
            "the colours . . . it all looks lovely. Where did you find them?’",
            3,
        ),
        ("At 8:30 a.m. Pacific Time, a team was dispatched.", 1),
        ("He met Dr. Smith and Mr. Blake. They left.", 2),
        ("Version v3.1 cost 12.5 dollars. Done.", 2),
        ("Wait… go on. J. R. R. Tolkien wrote it.", 2),
        ("One. Two. Three!", 3),
        # «?!» и «…» — один конец фразы: на репликах завышенный счёт читался пропуском
        ("What?! Now what?", 2),
        ("Wait… there is more.", 1),
        # строчные украинские буквы вне `а-яё` тоже начинают фразу, а не продолжают её
        ("Він закінчив. і вийшов.", 1),
        ("No. I agree with her.", 2),
        (
            "«Честно, дорогая», — сказала Марта. «То, как ты расставила полки… "
            "это выглядит чудесно. Где ты их взяла?»",
            3,
        ),
        ("No change here", 1),
        ("", 0),
    ],
)
def test_count_sentences_ignores_dots_that_do_not_end_a_sentence(text, expected):
    assert count_sentences(text) == expected


def write_chapters(path, chapters: list[list[str]]) -> None:
    book = epub.EpubBook()
    book.set_identifier("semantic-book")
    book.set_title("Semantic Book")
    book.set_language("en")
    html = []
    for index, blocks in enumerate(chapters):
        chapter = epub.EpubHtml(
            title=f"Chapter {index}", file_name=f"ch{index}.xhtml", lang="en"
        )
        chapter.content = "".join(f"<p>{text}</p>" for text in blocks)
        book.add_item(chapter)
        html.append(chapter)
    book.toc = tuple(html)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", *html]
    epub.write_epub(str(path), book)


class FakeClient:
    model = "fake-judge"

    def __init__(self, responder) -> None:
        self.responder = responder
        self.calls: list[str] = []

    def chat(self, system: str, user: str, json_format: bool = False) -> ChatResult:
        self.calls.append(user)
        answer = self.responder(user)
        if isinstance(answer, BaseException):
            raise answer
        return ChatResult(text=answer, seconds=0.01)


def run(monkeypatch, pairs, responder, **kwargs):
    monkeypatch.setattr(semantic, "block_pairs", lambda *args, **kwargs_: pairs)
    return scan_semantic("source.epub", "target.epub", FakeClient(responder), **kwargs)


def test_judge_prompt_treats_a_merged_pair_as_complete():
    # Без этой оговорки судья помечал склейку двух коротких фраз как пропуск: 13 пометок
    # из 34 на живой книге. Правка формулировки — это замер на GPU, а не косметика.
    assert "joins two English sentences" in semantic.judge_system("en", "ru")


def test_judge_prompt_names_the_language_of_the_pair():
    # Прежний текст жёстко говорил «Russian»: на украинском переводе годная пара
    # попадала под правило «перевод не на том языке» и ловила отказ на каждом блоке.
    english = semantic.judge_system("en", "ru")
    assert "You compare English text with its Russian translation." in english
    assert "Ukrainian" not in english
    ukrainian = semantic.judge_system("en", "uk")
    assert "You compare English text with its Ukrainian translation." in ukrainian
    assert "its Russian translation" not in ukrainian


def test_verdict_reads_the_first_word():
    assert verdict("yes") == "yes"
    assert verdict("Yes.") == "yes"
    assert verdict("no") == "no"
    assert verdict("No, because the translation answers the question.") == "no"
    assert verdict("") == "unknown"
    assert verdict("I think it is fine") == "unknown"
    # Первое слово целиком, а не первая буква: «yesterday» и «not sure» — не вердикты.
    assert verdict("Yesterday was fine.") == "unknown"
    assert verdict("Not sure, but probably.") == "unknown"
    assert verdict("**Yes**") == "yes"
    assert verdict("да") == "yes"
    assert verdict("ні") == "no"


def test_user_label_is_the_pair_code(monkeypatch):
    monkeypatch.setattr(
        semantic,
        "block_pairs",
        lambda *args, **kwargs: [(0, 0, "One. Two.", "Один. Два.")],
    )
    client = FakeClient(lambda user: "yes")
    scan_semantic("source.epub", "target.epub", client)
    assert "EN (2 sentences): One. Two." in client.calls[0]
    assert "RU (2 sentences): Один. Два." in client.calls[0]

    monkeypatch.setattr(
        semantic,
        "block_pairs",
        lambda *args, **kwargs: [(0, 0, "One. Two.", "Один. Два.")],
    )
    ukrainian = FakeClient(lambda user: "yes")
    scan_semantic("source.epub", "target.epub", ukrainian, target_lang="uk")
    assert "UK (2 sentences): Один. Два." in ukrainian.calls[0]
    assert "RU (" not in ukrainian.calls[0]


def test_finding_detail_names_the_pair(monkeypatch):
    result = run(monkeypatch, [(0, 0, "Hello.", "Привіт.")], lambda user: "no", target_lang="uk")
    assert result.findings[0].detail.endswith("(en→uk)")


def test_block_pairs_pairs_blocks_in_order(tmp_path):
    source = tmp_path / "source.epub"
    target = tmp_path / "target.epub"
    write_chapters(source, [["Hello.", "World."]])
    write_chapters(target, [["Привет.", "Мир."]])
    assert block_pairs(source, target) == [
        (0, 0, "Hello.", "Привет."),
        (0, 1, "World.", "Мир."),
    ]


def test_block_pairs_skips_chapter_with_other_block_count(tmp_path):
    source = tmp_path / "source.epub"
    target = tmp_path / "target.epub"
    write_chapters(source, [["Hello.", "World."]])
    write_chapters(target, [["Привет."]])
    assert block_pairs(source, target) == []


def test_block_pairs_honours_chapter_limit(tmp_path):
    source = tmp_path / "source.epub"
    target = tmp_path / "target.epub"
    write_chapters(source, [["One."], ["Two."]])
    write_chapters(target, [["Один."], ["Два."]])
    assert block_pairs(source, target, chapter_limit=1) == [(0, 0, "One.", "Один.")]


def test_answer_no_becomes_a_warning(tmp_path, monkeypatch):
    result = run(
        monkeypatch,
        [(2, 7, "You left the engine running?", "И это всё?")],
        lambda user: "no",
    )
    assert result.checked == 1
    assert len(result.findings) == 1
    finding = result.findings[0]
    assert finding.kind == semantic.KIND
    assert finding.severity == "warning"
    assert (finding.chapter, finding.block) == (2, 7)
    assert finding.source == "You left the engine running?"
    assert finding.target == "И это всё?"


def test_answer_yes_is_not_reported(monkeypatch):
    result = run(
        monkeypatch,
        [(0, 0, "‘Soon,’ the guard warned her.", "«Скоро», — предупредила её охрана.")],
        lambda user: "yes",
    )
    assert result.findings == []
    assert result.checked == 1


def test_empty_and_identical_blocks_never_reach_the_judge(monkeypatch):
    client_pairs = [(0, 0, "Hello.", ""), (0, 1, "Hello.", "hello."), (0, 2, "In.", "Вдох.")]
    monkeypatch.setattr(semantic, "block_pairs", lambda *args, **kwargs: client_pairs)
    client = FakeClient(lambda user: "no")
    result = scan_semantic("source.epub", "target.epub", client)
    assert result.checked == 1
    assert len(result.findings) == 1
    assert result.findings[0].block == 2
    assert len(client.calls) == 1
    assert "In." in client.calls[0]
    assert "Вдох." in client.calls[0]


def test_request_error_is_counted_but_not_reported(monkeypatch):
    result = run(monkeypatch, [(0, 0, "Hello.", "Привет.")], lambda user: LlamaError("boom"))
    assert result.findings == []
    assert result.errors == 1
    assert result.checked == 1
    # Ошибка запроса — это непроверенная пара, а не чистая: иначе прогон, где судья
    # упал на всём, отдаёт пустой список замечаний и успех.
    assert result.answered == 0
    assert result.coverage == 0.0
    assert result.complete is False


def test_answer_without_yes_or_no_is_counted_as_unknown(monkeypatch):
    result = run(
        monkeypatch, [(0, 0, "Hello.", "Привет.")], lambda user: "Оба варианта верны"
    )
    assert result.findings == []
    assert result.unknown == 1
    assert result.checked == 1
    assert result.answered == 0
    assert result.complete is False


def test_partial_coverage_is_visible_in_the_report(monkeypatch):
    pairs = [(0, index, f"Sentence {index}.", f"Предложение {index}.") for index in range(4)]
    result = run(
        monkeypatch, pairs, lambda user: LlamaError("boom") if "Sentence 2." in user else "yes"
    )
    assert (result.checked, result.answered, result.errors) == (4, 3, 1)
    assert result.coverage == 0.75
    assert result.complete is False
    data = result.as_dict()
    assert data["coverage"] == 0.75
    assert data["complete"] is False
    assert data["pair"] == "en-ru"
    assert data["suspects"] == 0


def test_clean_pass_is_complete_and_empty_book_counts_as_covered(monkeypatch):
    result = run(
        monkeypatch, [(0, 0, "Hello.", "Привет."), (0, 1, "Bye.", "")], lambda user: "yes"
    )
    assert (result.pairs, result.skipped, result.checked) == (2, 1, 1)
    assert result.complete is True
    assert result.coverage == 1.0
    empty = run(monkeypatch, [(0, 0, "Hello.", "")], lambda user: "yes")
    assert empty.checked == 0
    assert empty.complete is True


def test_semantic_warning_is_not_auto_fixed_but_can_be_selected():
    finding = asdict(
        Finding(
            chapter=0,
            block=4,
            kind=semantic.KIND,
            detail="судья: перевод не передаёт смысл исходника (en→ru)",
            severity="warning",
            source="You left it running?",
            target="И это все?",
        )
    )
    assert select_findings([finding]) == []
    assert len(select_findings([finding], severity="all")) == 1
    assert len(select_findings([finding], severity="all", kinds="смысл")) == 1
    assert select_findings([finding], severity="all", kinds="числа") == []