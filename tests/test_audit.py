from __future__ import annotations

import json

from ebooklib import epub

from translator.memory.book import BookMemory, Character, Term
from translator.quality.audit import audit_books, format_report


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


def audit(tmp_path, source_blocks, target_blocks, memory=None, keep=()):
    source = tmp_path / "source.epub"
    target = tmp_path / "target.epub"
    write_book(source, source_blocks)
    write_book(target, target_blocks)
    return audit_books(source, target, memory=memory, keep=keep)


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


def test_short_name_is_a_warning_and_url_is_verbatim(tmp_path):
    report = audit(
        tmp_path,
        ["Termination Shock", "www.harpercollins.com"],
        ["Termination Shock", "www.harpercollins.com"],
    )
    assert report.errors == []
    assert kinds(report).count("не переведено") == 1


def test_copyright_notice_kept_as_is_is_not_flagged(tmp_path):
    line = "Copyright © 2013 1310945 Ontario Inc."
    report = audit(tmp_path, [line], [line])
    assert report.errors == []
    assert kinds(report) == []


def test_missing_number_is_an_error(tmp_path):
    report = audit(
        tmp_path,
        ["In 1939 he left.", "Hello world."],
        ["Он уехал.", "Привет, мир."],
    )
    finding = next(finding for finding in report.findings if finding.kind == "числа")
    assert "1939" in finding.detail


def test_thousands_separators_do_not_count_as_lost_numbers(tmp_path):
    report = audit(
        tmp_path,
        [
            "The map was 1:24,000 scale and the reportable limit was $10,000.",
            "He kept the sum of $220,000 after the last transfers.",
        ],
        [
            "Карта была масштаба 1:24 000, а предел для отчёта — 10 000 долларов.",
            "После последних переводов он оставил себе 220 000 долларов.",
        ],
    )
    assert "числа" not in kinds(report)
    assert report.errors == []


def test_number_inside_latin_term_is_not_required(tmp_path):
    report = audit(
        tmp_path,
        ["Wild 3D art hung on the walls of the room."],
        ["На стенах комнаты висели необычные трёхмерные картины."],
    )
    assert "числа" not in kinds(report)


def test_decade_suffix_is_not_a_lost_number(tmp_path):
    report = audit(
        tmp_path,
        ["He was buried alive in the 1930s and found again in the 1960s."],
        ["Его похоронили заживо в 1930-х годах и снова нашли в 1960-х."],
    )
    assert "числа" not in kinds(report)


def test_number_in_hyphenated_term_is_not_required(tmp_path):
    report = audit(
        tmp_path,
        ["Four carbon-14 runs show this sample is two thousand years old."],
        ["Четыре анализа по методу радиоуглеродного датирования показывают возраст в две тысячи лет."],
    )
    assert "числа" not in kinds(report)


def test_number_inside_unit_term_is_not_required(tmp_path):
    # «.50-cal» → «крупнокалиберный», «7.62-mm» → «семимиллиметровый»: цифра
    # переходит в составное слово.
    report = audit(
        tmp_path,
        [
            "He raised the .50-cal and fired past the ridge.",
            "The 7.62-mm round tore through the door.",
        ],
        [
            "Он поднял крупнокалиберный пулемёт и ударил через гребень.",
            "Патрон разорвал дверь насквозь.",
        ],
    )
    assert "числа" not in kinds(report)
    assert report.errors == []


def test_hyphen_between_digits_is_not_a_term(tmp_path):
    report = audit(
        tmp_path,
        ["The score ended 3-5 in the final round."],
        ["В финале счёт оказался не в их пользу."],
    )
    assert "числа" in kinds(report)


def test_slash_date_pair_is_not_a_lost_number(tmp_path):
    report = audit(
        tmp_path,
        ["The 9/11 attacks changed the country forever."],
        ["Атаки 11 сентября навсегда изменили страну."],
    )
    assert "числа" not in kinds(report)


def test_number_written_as_word_counts_as_translated(tmp_path):
    report = audit(
        tmp_path,
        ["A half dozen of his books reached the #1 position on the list."],
        ["Полдюжины его книг достигли первой строчки в списке."],
    )
    assert "числа" not in kinds(report)


def test_apostrophe_year_expanded_to_full_year_is_not_a_loss(tmp_path):
    report = audit(
        tmp_path,
        ["His old man had a scar from a raid near Da Nang in ’68."],
        ["У его отца был шрам от рейда под Данангом в 1968 году."],
    )
    assert "числа" not in kinds(report)
    assert report.errors == []


def test_apostrophe_year_only_expands_a_year_written_in_full(tmp_path):
    # Год пропал совсем — остаётся ошибкой.
    lost = audit(tmp_path, ["He came back in ’68, that winter."], ["Он вернулся той зимой."])
    assert "числа" in kinds(lost)
    # Без апострофа перед цифрами это не сокращение года: «68» → «1968» — подмена.
    replaced = audit(tmp_path, ["He counted 68 crates in the yard."], ["Во дворе 1968 ящиков."])
    assert "числа" in kinds(replaced)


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


def test_lookalike_marker_leakage_is_an_error(tmp_path):
    report = audit(
        tmp_path,
        ["Through the half-open door he looked out."],
        ["Через 〖1〗полуоткрытую〖/1〗 дверь он выглянул."],
    )
    assert "маркеры" in kinds(report)


def test_malformed_closing_marker_leakage_is_an_error(tmp_path):
    report = audit(
        tmp_path,
        ["“Thank you, ma’am.”"],
        ["/1]] «Спасибо, мэм»."],
    )
    assert "маркеры" in kinds(report)
    assert report.errors


def test_marker_only_block_is_reported_empty(tmp_path):
    """Блок из одних маркеров собрался пустым — числа блоков это не замечают."""
    report = audit(
        tmp_path,
        ["<em>Sample</em>", "Second paragraph of the book."],
        ["⟦1⟧⟦/1⟧", "Второй абзац книги."],
    )
    assert "пустой перевод" in kinds(report)


def test_source_citation_is_not_marker_leakage(tmp_path):
    report = audit(
        tmp_path,
        ["Sources: [[1]] and [[2]]."],
        ["Источники: [[1]] и [[2]]."],
    )
    assert "маркеры" not in kinds(report)
    assert "пустой перевод" not in kinds(report)
    assert report.errors == []


def test_extra_bracket_in_answer_is_marker_leakage(tmp_path):
    report = audit(
        tmp_path,
        ["Sources: [[1]]."],
        ["Источники: [[1]] и [[2]]."],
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


def test_translated_prompt_header_is_an_error(tmp_path):
    report = audit(
        tmp_path,
        ["Only echoes returned."],
        ["ПАМЯТЬ О КНИГЕ (следует соблюдать точно):\nПерсонажи:\n- Пит → Пит (м)"],
    )
    assert "промпт" in kinds(report)


def test_advice_to_follow_rules_is_not_a_prompt_leak(tmp_path):
    report = audit(
        tmp_path,
        ["Swimmers must follow the safety rules."],
        ["Купальщикам необходимо соблюдать правила безопасности."],
    )
    assert "промпт" not in kinds(report)


def test_decimal_comma_and_magnitude_suffix_are_the_same_number(tmp_path):
    report = audit(
        tmp_path,
        ["Bid: $48.6M US was accepted."],
        ["Ставка: 48,6 млн долларов США была принята."],
    )
    assert "числа" not in kinds(report)


def test_twelve_hour_time_is_compared_as_a_clock(tmp_path):
    report = audit(
        tmp_path,
        ["The last mile ended at 5:39 P.M. sharp."],
        ["Последняя миля закончилась ровно в 17:39."],
    )
    assert "числа" not in kinds(report)


def test_zero_minutes_may_be_written_as_a_word(tmp_path):
    report = audit(
        tmp_path,
        ["At 3:00 he left the station.", "At 10:00 the lights went out."],
        ["В 3 часа он ушёл со станции.", "В десять погас свет."],
    )
    assert "числа" not in kinds(report)


def test_dot_time_with_meridiem_is_compared_as_a_clock(tmp_path):
    report = audit(
        tmp_path,
        ["By 9.30 p.m., Hunter’s eyes were watering from squinting."],
        ["К 9:30 вечера глаза Хантера слезились от щуренья."],
    )
    assert "числа" not in kinds(report)


def test_hour_compound_written_as_one_word_is_not_a_lost_number(tmp_path):
    report = audit(
        tmp_path,
        ["He loved the 24-hour reading room at the Powell Library."],
        ["Он любил круглосуточный зал для чтения в библиотеке Пауэлла."],
    )
    assert "числа" not in kinds(report)
    assert report.errors == []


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


def write_raw(path, html: str, identifier: str) -> None:
    book = epub.EpubBook()
    book.set_identifier(identifier)
    book.set_title("Raw Book")
    book.set_language("en")
    chapter = epub.EpubHtml(title="Chapter", file_name="ch1.xhtml", lang="en")
    chapter.content = html
    book.add_item(chapter)
    book.toc = (chapter,)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", chapter]
    epub.write_epub(str(path), book)


def audit_raw(tmp_path, source_html: str, output_html: str):
    source = tmp_path / "source-raw.epub"
    target = tmp_path / "target-raw.epub"
    write_raw(source, source_html, "source-raw")
    write_raw(target, output_html, "target-raw")
    return audit_books(source, target)


def inline_severity(report) -> str | None:
    for finding in report.findings:
        if finding.kind == "inline-разметка":
            return finding.severity
    return None


def test_lost_link_or_image_is_an_error(tmp_path):
    # Пропавший узел, который текстом не выразить, правка обязана увидеть как
    # ошибку: она собирает inline-узлы по шаблону исходника и может вернуть его.
    source = '<p>See <a href="ch2.xhtml">the map</a> and read the note.</p>'
    lost = "<p>Посмотрите карту и прочитайте заметку.</p>"
    report = audit_raw(tmp_path, source, lost)
    assert inline_severity(report) == "error"

    source_image = '<p>Figure <img src="i.png" alt="pic"/> follows below here.</p>'
    report = audit_raw(tmp_path, source_image, "<p>Рисунок приведён ниже.</p>")
    assert inline_severity(report) == "error"


def test_lost_emphasis_and_br_are_warnings(tmp_path):
    source = "<p>He could <em>not</em> go<br/>and stayed home instead.</p>"
    report = audit_raw(tmp_path, source, "<p>Он не мог пойти и остался дома.</p>")
    assert inline_severity(report) == "warning"
    assert report.errors == []


def test_renamed_link_target_is_an_error(tmp_path):
    source = '<p>See <a href="ch2.xhtml">the map</a> and read the note.</p>'
    report = audit_raw(tmp_path, source, '<p>Смотрите <a href="ch3.xhtml">карту</a>.</p>')
    assert inline_severity(report) == "error"


def test_presentational_wrapper_difference_is_not_reported(tmp_path):
    # Обёртка ради класса — типографика, а не содержимое абзаца. Из-за таких
    # различий вкладка «Качество» тонет в сотнях нечинимых строк.
    source = '<p>Text with <span class="x1">a styled</span> phrase.</p>'
    report = audit_raw(tmp_path, source, "<p>Текст со стилизованным выражением.</p>")
    assert inline_severity(report) is None
    assert report.findings == []


def test_lost_emphasis_next_to_a_dropped_span_is_still_reported(tmp_path):
    source = '<p>Plain <em>word</em> and <span class="x1">style</span> here.</p>'
    report = audit_raw(tmp_path, source, "<p>Просто <span>слово</span> и стиль тут.</p>")
    assert inline_severity(report) == "warning"
    detail = next(f.detail for f in report.findings if f.kind == "inline-разметка")
    assert "span" not in detail


def test_untranslated_text_around_a_nested_block_is_reported(tmp_path):
    # Смешанный блок: вложенный элемент переведён, собственный текст родителя
    # извлечение не берёт — случай обязан быть виден аудитом.
    html = "<ul><li>Intro text<ul><li>Nested item here</li></ul></li></ul>"
    translated = "<ul><li>Intro text<ul><li>Вложенный пункт</li></ul></li></ul>"
    report = audit_raw(tmp_path, html, translated)
    structure = [
        finding for finding in report.findings if finding.kind == "структура"
    ]
    assert len(structure) == 1
    assert structure[0].severity == "warning"
    assert structure[0].detail == (
        f"текст вне переведённых блоков остался исходником — {len('Intro text')} зн.: "
        f"li — {len('Intro text')} зн."
    )
    assert report.errors == []


def test_listing_text_is_not_counted_as_uncovered(tmp_path):
    # Код и листинги не переводятся сознательно: писать о них как о потере —
    # значит тонуть в строках, которые правка всё равно не починит.
    html = "<pre><code>result = run()\nprint(result)</code></pre><p>Ordinary text here.</p>"
    translated = (
        "<pre><code>result = run()\nprint(result)</code></pre>"
        "<p>Обычный текст.</p>"
    )
    report = audit_raw(tmp_path, html, translated)
    assert [f for f in report.findings if f.kind == "структура"] == []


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


def test_keep_names_are_judged_as_the_run_judged_them(tmp_path):
    """Имя из глоссария прогона не всплывает замечанием: перевод его принял.

    Без `keep` аудит расходился с пайплайном: блок принят по глоссарию, а
    замечание уводило его в `fix` — и модель переводила имя заново.
    """
    report = audit(tmp_path, ["Bomb Light"], ["Bomb Light"])
    assert [f.kind for f in report.findings] == ["не переведено"]
    assert report.findings[0].severity == "warning"

    kept = audit(tmp_path, ["Bomb Light"], ["Bomb Light"], keep=["Bomb Light"])
    assert kept.findings == []


def test_ambiguous_abbreviation_stays_a_warning_with_reason(tmp_path):
    report = audit(tmp_path, ["NO"], ["NO"])
    assert len(report.findings) == 1
    finding = report.findings[0]
    assert finding.kind == "не переведено"
    assert finding.severity == "warning"
    assert "аббревиатур" in finding.detail
    assert report.errors == []


def test_isbn_with_check_digit_x_is_not_untranslated(tmp_path):
    report = audit(tmp_path, ["ISBN 0-14-044926-X"], ["ISBN 0-14-044926-X"])
    assert report.findings == []


def test_short_latin_block_is_reported(tmp_path):
    # Метрика «латиница» требует ≥20 букв и трёх служебных слов; такой блок короче.
    report = audit(tmp_path, ["The door opened slowly."], ["Go quickly."])
    assert "латиница" in kinds(report)


def test_block_left_in_another_script_is_not_reported(tmp_path):
    # Арабская вывеска в переводной книге — не латиница и не непереведённый блок.
    report = audit(tmp_path, ["! تدخل لا – محظورة"], ["! لا تدخل – محظورة"])
    assert "латиница" not in kinds(report)


def test_block_without_letters_is_an_empty_translation(tmp_path):
    report = audit(tmp_path, ['"Wait there!" she called.'], ["«»"])
    details = [f.detail for f in report.findings]
    assert "в блоке не осталось букв" in details
    assert report.errors


def test_empty_block_on_both_sides_is_not_reported(tmp_path):
    report = audit(tmp_path, ["", "Hello world."], ["", "Привет, мир."])
    assert report.errors == []
    assert [f.kind for f in report.findings if f.kind != "структура"] == []


def test_report_shows_the_judge_coverage(tmp_path):
    # Судья, который не ответил ни на одной паре, раньше печатался как чистая
    # проверка; строка «Смысл» обязана показывать покрытие и неполноту.
    report = audit(tmp_path, ["Hello world."], ["Привет, мир."])
    assert "Смысл:" not in format_report(report)
    report.semantic = {
        "pairs": 10,
        "skipped": 2,
        "checked": 8,
        "answered": 6,
        "errors": 1,
        "unknown": 1,
        "coverage": 0.75,
        "complete": False,
        "suspects": 0,
        "seconds": 3.5,
        "pair": "en-ru",
    }
    text = format_report(report)
    assert "Смысл: пар 10, без ответа 1, ошибок запроса 1, покрытие 75.0% — проверка неполная" in text
    assert "complete" in json.dumps(report.to_dict()["semantic"], ensure_ascii=False)


def test_report_examples_label_the_texts_without_a_language_code(tmp_path):
    # «EN»/«RU» на украинском переводе называют строки не тем, чем они являются.
    report = audit(
        tmp_path, ["The engine was left running."], ["The engine was left running."]
    )
    text = format_report(report, max_examples=5)
    assert "исходник:" in text and "перевод:" in text
    assert "EN:" not in text and "RU:" not in text
