from __future__ import annotations

from ebooklib import epub

from translator.memory.book import BookMemory, Character, Term
from translator.quality.audit import audit_books


def write_book(path, blocks: list[str]) -> None:
    book = epub.EpubBook()
    book.set_identifier("audit-book")
    book.set_title("Audit Book")
    book.set_language("en")
    chapter = epub.EpubHtml(title="Chapter", file_name="ch1.xhtml", lang="en")
    chapter.content = "".join(f"<p>{text}</p>" for text in blocks)
    book.add_item(chapter)
    book.toc = (chapter,)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", chapter]
    epub.write_epub(str(path), book)


def audit(tmp_path, source_blocks, target_blocks, memory=None):
    source = tmp_path / "source.epub"
    target = tmp_path / "target.epub"
    write_book(source, source_blocks)
    write_book(target, target_blocks)
    return audit_books(source, target, memory=memory)


def kinds(report) -> list[str]:
    return [finding.kind for finding in report.findings]


def test_clean_translation_has_no_errors(tmp_path):
    report = audit(
        tmp_path,
        ["In 1939 he left.", "Hello world."],
        ["В 1939 году он уехал.", "Привет, мир."],
    )
    assert report.errors == []
    assert report.checked_blocks == 2
    assert report.source_blocks == report.output_blocks


def test_untranslated_block_is_an_error(tmp_path):
    report = audit(
        tmp_path,
        ["In 1939 he left the city and never came back to see his family again.", "Hello world."],
        ["In 1939 he left the city and never came back to see his family again.", "Привет, мир."],
    )
    assert "не переведено" in kinds(report)
    assert len(report.errors) == 1


def test_short_name_block_kept_as_is_is_only_a_warning(tmp_path):
    report = audit(
        tmp_path,
        ["Termination Shock", "www.harpercollins.com"],
        ["Termination Shock", "www.harpercollins.com"],
    )
    assert report.errors == []
    assert kinds(report).count("не переведено") == 2


def test_missing_number_is_an_error(tmp_path):
    report = audit(
        tmp_path,
        ["In 1939 he left.", "Hello world."],
        ["Он уехал.", "Привет, мир."],
    )
    finding = next(finding for finding in report.findings if finding.kind == "числа")
    assert "1939" in finding.detail


def test_structure_mismatch_is_an_error(tmp_path):
    report = audit(
        tmp_path,
        ["One.", "Two."],
        ["Один."],
    )
    assert any(finding.kind == "структура" for finding in report.findings)
    assert report.errors


def test_marker_leakage_is_an_error(tmp_path):
    report = audit(
        tmp_path,
        ["Hello world."],
        ["⟦1⟧Привет, мир.⟦/1⟧"],
    )
    assert "маркеры" in kinds(report)


def test_prompt_leakage_is_an_error(tmp_path):
    report = audit(
        tmp_path,
        ["Only echoes returned."],
        ["ПАМЯТЬ КНИГИ (следует соблюдать точно):\nТермины:\n- век → век"],
    )
    assert "промпт" in kinds(report)
    assert len(report.errors) == 1


def test_glossary_miss_is_a_warning(tmp_path):
    memory = BookMemory(terms=[Term(original="Bomb Light", translation="Ядерный свет")])
    report = audit(
        tmp_path,
        ["The Bomb Light shone."],
        ["Огонь горел."],
        memory=memory,
    )
    assert "глоссарий" in kinds(report)
    assert report.errors == []
    assert report.glossary[0].missed == 1


def test_glossary_matches_inflected_translation(tmp_path):
    memory = BookMemory(
        terms=[Term(original="heavy water", translation="тяжёлая вода")],
        characters=[Character(name="Owen", translation="Оуэн")],
    )
    report = audit(
        tmp_path,
        ["Heavy water boiled. Owen’s coat was wet."],
        ["Тяжёлая вода кипела. Пальто Оуэна намокло."],
        memory=memory,
    )
    assert "глоссарий" not in kinds(report)
    assert report.glossary_matched == report.glossary_mentioned == 2


def test_repeated_target_is_a_warning(tmp_path):
    long_source_one = "The first long paragraph about the harbour and the ships."
    long_source_two = "A completely different paragraph about the mountain road."
    long_target = (
        "Очень длинный перевод, который почему-то оказался одинаковым для двух "
        "совершенно разных абзацев этой книги, и это подозрительно."
    )
    report = audit(tmp_path, [long_source_one, long_source_two], [long_target, long_target])
    assert "повтор" in kinds(report)
    assert report.errors == []
