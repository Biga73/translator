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


def audit(tmp_path, source_blocks, target_blocks, memory=None, keep=(), terms=None):
    source = tmp_path / "source.epub"
    target = tmp_path / "target.epub"
    write_book(source, source_blocks)
    write_book(target, target_blocks)
    return audit_books(source, target, memory=memory, keep=keep, terms=terms)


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


def test_strict_rule_in_prose_is_not_a_prompt_leak(tmp_path):
    # «Приказ соблюдать строго» — обычная проза; раньше глагол с наречием сам
    # по себе считался утечкой промпта.
    report = audit(
        tmp_path,
        ["The order was to observe the strict silence."],
        ["Приказ было соблюдать строго."],
    )
    assert "промпт" not in kinds(report)


def test_parenthesized_strict_rule_is_a_prompt_leak(tmp_path):
    # В скобках после служебной фразы — тот же переведённый заголовок надставки.
    report = audit(
        tmp_path,
        ["Only echoes returned."],
        ["Приказ (соблюдать строго): Термины:"],
    )
    assert "промпт" in kinds(report)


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


def test_hour_without_minutes_is_compared_as_a_clock(tmp_path):
    # «4 P.M.» без минут — отметка времени: иначе перевод в 24-часовой формат
    # давал бы и «пропали числа: 4», и «лишние числа: 16» в одном блоке.
    report = audit(
        tmp_path,
        ["The meeting is at 4 P.M.", "Doors close at 11pm."],
        ["Встреча в 16:00.", "Двери закрываются в 23:00."],
    )
    assert "числа" not in kinds(report)


def test_time_header_without_letters_is_not_an_empty_translation(tmp_path):
    # Заголовок сцены: буквы значка времени уходят намеренно, текст не потерян.
    report = audit(tmp_path, ["2 P.M.", "2:45 P.M."], ["14:00.", "14:45."])
    details = [f.detail for f in report.findings]
    assert "в блоке не осталось букв" not in details
    assert "числа" not in kinds(report)


def test_empty_block_with_a_prose_source_is_still_reported(tmp_path):
    # Обходка часовой не снимает замечание с блока, где букв больше, чем в времени:
    # «Wait there!» → ««»» теряет реплику целиком.
    report = audit(tmp_path, ["Wait there! 2 P.M."], ["«» 14:00."])
    assert "в блоке не осталось букв" in [f.detail for f in report.findings]


def test_wrong_clock_conversion_is_still_a_number_miss(tmp_path):
    report = audit(tmp_path, ["The meeting is at 4 P.M."], ["Встреча в 09:00."])
    assert "числа" in kinds(report)


def test_timestamp_with_a_spaced_colon_is_the_same_clock(tmp_path):
    # «21: 44:59» в исходнике и «21:44:59» в переводе — одна отметка: пробел после
    # двоеточия остался от вёрстки стенограммы, и без него время не сходилось.
    report = audit(
        tmp_path,
        ["Recording from October 8, 21: 44:59."],
        ["Запись от 8 октября, 21:44:59."],
    )
    assert "числа" not in kinds(report)


def test_minutes_and_seconds_are_not_a_clock_time(tmp_path):
    # «44:59» — таймер, а не час: вне диапазона часов цифра остаётся числом,
    # иначе пропавший таймер уходил бы молча под видом времени суток.
    report = audit(tmp_path, ["The timer read 44:59."], ["Таймер."])
    assert "пропали числа: 44, 59" in [f.detail for f in report.findings]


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


def test_echo_with_lost_image_is_reported(tmp_path):
    # Эхо-ответ раньше выходил по return раньше сверки inline: «не переведено»
    # было, потеря картинки — нет.
    source = '<p>Figure <img src="i.png" alt="pic"/> follows below here.</p>'
    report = audit_raw(tmp_path, source, "<p>Figure follows below here.</p>")
    assert inline_severity(report) == "error"
    assert "не переведено" in kinds(report)


def test_verbatim_block_with_lost_link_is_reported(tmp_path):
    # Дословный адрес разрешено оставлять как есть, но не терять ссылку:
    # раньше причина «дословно» возвращала бланк-мимо сверки inline.
    source = '<p><a href="https://example.org/book">https://example.org/book</a></p>'
    report = audit_raw(tmp_path, source, "<p>https://example.org/book</p>")
    assert inline_severity(report) == "error"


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


# --- A-15: обратная сторона чисел — цифры, которых исходник не объясняет ---


def test_extra_number_is_a_warning(tmp_path):
    report = audit(tmp_path, ["He left the station."], ["Он уехал со станции в 1939."])
    numbers = [finding for finding in report.findings if finding.kind == "числа"]
    assert len(numbers) == 1
    assert numbers[0].severity == "warning"
    assert "лишние числа: 1939" in numbers[0].detail
    assert report.errors == []


def test_word_number_in_source_waives_surplus_digit(tmp_path):
    report = audit(tmp_path, ["Twenty-two crates arrived."], ["22 ящика прибыли."])
    assert "числа" not in kinds(report)


def test_ordinal_target_form_is_not_a_surplus(tmp_path):
    # «7th» токеном не становится, а «7-й» в переводе цифрой обязан быть.
    report = audit(tmp_path, ["He counted the 7th wave aloud."], ["Он вслух считал 7-ю волну."])
    assert "числа" not in kinds(report)


def test_month_date_in_target_is_not_a_surplus(tmp_path):
    report = audit(tmp_path, ["The ninth of September came quietly."], ["Тихо пришло 9 сентября."])
    assert "числа" not in kinds(report)


def test_decimal_split_across_words_is_not_a_loss(tmp_path):
    # «$34.62» → «34 доллара 62 цента»: дробь разъехалась на целое и остаток.
    report = audit(tmp_path, ["It cost $34.62 in total."], ["Всего это стоило 34 доллара 62 цента."])
    assert "числа" not in kinds(report)


def test_military_time_in_source_is_not_a_surplus(tmp_path):
    report = audit(tmp_path, ["The call came at 0817hrs."], ["Звонок пришёл в 08:17."])
    assert "числа" not in kinds(report)


def test_full_time_with_same_minutes_is_not_a_loss(tmp_path):
    # «Around 5:40» → «около 17:40» — то же мгновение в другом формате.
    report = audit(tmp_path, ["Around 5:40 in the afternoon he called."], ["Около 17:40 он позвонил."])
    assert "числа" not in kinds(report)


def test_cyrillic_hyphen_term_is_not_a_token(tmp_path):
    # «Stegano-1» и «Стегано-1» — одна и та же примета составного термина;
    # кириллица перед дефисом исключает цифру наравне с латиницей.
    report = audit(tmp_path, ["The Stegano-1 device hummed."], ["Устройство Стегано-1 гудело."])
    assert "числа" not in kinds(report)


def test_marker_leak_mutes_surplus_noise(tmp_path):
    # Протухший маркер роняет блок в «маркеры» целиком; лишние цифры в нём —
    # шум той же поломки, не отдельное замечание.
    report = audit(tmp_path, ["Thank you, ma’am."], ["/1]] Спасибо, мэм."])
    assert any(finding.kind == "маркеры" for finding in report.findings)
    assert not any("лишние" in finding.detail for finding in report.findings)


def test_one_word_covers_one_occurrence(tmp_path):
    # Словесная форма гасит одно вхождение: вторая цифра 2 остаётся пропажей.
    report = audit(tmp_path, ["He had 2 coins and 2 rings."], ["У него было два кольца."])
    numbers = [finding for finding in report.findings if finding.kind == "числа"]
    assert len(numbers) == 1
    assert "пропали" in numbers[0].detail


# --- A-16: глоссарий аудита — все пропуски, все координаты, термины и алиасы ---


def test_partial_phrase_translation_is_a_miss(tmp_path):
    # «радиационный контроль» засчитывается только целиком: стоящий рядом
    # «контроль» не легализует пропущенное слово.
    memory = BookMemory(
        terms=[Term(original="radiation control", translation="радиационный контроль")]
    )
    whole = audit(
        tmp_path,
        ["The radiation control room."],
        ["Комната радиационного контроля."],
        memory=memory,
    )
    assert "глоссарий" not in kinds(whole)
    partial = audit(
        tmp_path,
        ["The radiation control room."],
        ["Комната контроля."],
        memory=memory,
    )
    assert "глоссарий" in kinds(partial)


def test_every_miss_is_reported(tmp_path):
    memory = BookMemory(terms=[Term(original="heavy water", translation="тяжёлая вода")])
    report = audit(
        tmp_path,
        ["Heavy water boiled."] * 3,
        ["Вода кипела."] * 3,
        memory=memory,
    )
    misses = [finding for finding in report.findings if finding.kind == "глоссарий"]
    assert len(misses) == 3
    assert {finding.block for finding in misses} == {0, 1, 2}


def test_inflected_name_is_not_a_miss(tmp_path):
    # Русская флексия — та же форма имени: «мама» стоит в тексте и как «маме»,
    # «Илай» — как «Илая», «Таша» — как «Таши». Прежнее правило (совпадение по
    # четырём буквам = целое слово) писало пропуск в каждом косвенном падеже.
    memory = BookMemory(characters=[
        Character(name="Mom", translation="Мама"),
        Character(name="Eli", translation="Илай"),
        Character(name="Tasha", translation="Таша"),
    ])
    report = audit(
        tmp_path,
        ["Mom waited.", "Eli left.", "Tasha saw it."],
        ["У мамы болели руки.", "Илая нигде не было.", "Про Ташу никто не спросил."],
        memory=memory,
    )
    assert "глоссарий" not in kinds(report)
    assert [stat.missed for stat in report.glossary] == [0, 0, 0]


def test_plural_and_fleeting_e_are_not_misses(tmp_path):
    # «Бермуды» живут во «на Бермудах», «неандерталец» — в «неандертальцев»,
    # «отец» — в «у отца»: у слова на -ец беглая «е» выпадает или становится
    # «ь», и оба стебля перебираются.
    memory = BookMemory(terms=[
        Term(original="Bermuda", translation="Бермуды"),
        Term(original="Neander", translation="неандерталец"),
        Term(original="Dad", translation="Отец"),
    ])
    report = audit(
        tmp_path,
        ["They reached Bermuda.", "A Neander watched.", "Dad left."],
        ["Мы добирались на Бермудах неделю.", "Среди неандертальцев был один старый.",
         "У отца не было времени."],
        memory=memory,
    )
    assert "глоссарий" not in kinds(report)


def test_adjective_and_compound_forms_are_not_misses(tmp_path):
    # Окончание прилагательного меняется в косвенных падежах («латексные
    # перчатки» → «латексных перчаток»), греческое имя на -ос теряет стебель
    # («Христос» → «Христа»), а дефисное название склоняется по половинкам
    # («Звезда-Цель» → «звезды-цели»).
    memory = BookMemory(terms=[
        Term(original="latex gloves", translation="латексные перчатки"),
        Term(original="Christ", translation="Христос"),
        Term(original="Destination Star", translation="Звезда-Цель"),
    ])
    report = audit(
        tmp_path,
        ["He put on latex gloves.", "Christ was everywhere.", "The Destination Star waited."],
        ["Он натянул пару латексных перчаток.", "Про Христа говорили вполголоса.",
         "Звезды-цели стояли на карте."],
        memory=memory,
    )
    assert "глоссарий" not in kinds(report)


def test_half_a_compound_term_is_still_a_miss(tmp_path):
    # Расщепление по дефису не отменяет требование: найдена только «звезда» —
    # термина в тексте нет.
    memory = BookMemory(terms=[Term(original="Destination Star", translation="Звезда-Цель")])
    report = audit(
        tmp_path,
        ["The Destination Star waited."],
        ["Звезды на карте стояли чужие."],
        memory=memory,
    )
    assert "глоссарий" in kinds(report)


def test_similar_word_is_not_an_inflection(tmp_path):
    # Стебель не укорачивается: «негр» — не «него», «мать» — не «материал»,
    # иначе настоящий пропуск прятался бы под похожее слово.
    memory = BookMemory(terms=[
        Term(original="Negro", translation="негр"),
        Term(original="Mother", translation="мать"),
    ])
    report = audit(
        tmp_path,
        ["The Negro came late.", "Mother slept."],
        ["Рядом с ним не было никого при него.", "У материала не было названия."],
        memory=memory,
    )
    misses = [finding for finding in report.findings if finding.kind == "глоссарий"]
    assert len(misses) == 2


def test_other_spelling_is_a_miss(tmp_path):
    # Правило строже прежнего префикса там, где варианты пишутся по-разному:
    # «Абелл» не находится в «абелль» — и это ровно то, ради чего сверка есть.
    memory = BookMemory(characters=[Character(name="Abell", translation="Абелл")])
    report = audit(
        tmp_path,
        ["Abell waited outside."],
        ["Абелль ждала снаружи."],
        memory=memory,
    )
    assert "глоссарий" in kinds(report)


def test_duplicate_copies_all_reported(tmp_path):
    targets = [
        "Очень длинный перевод, который почему-то оказался одинаковым для "
        "совершенно разных абзацев этой книги, и это подозрительно.",
    ] * 3
    report = audit(
        tmp_path,
        ["The first long paragraph about the harbour.",
         "A different paragraph about the mountain road.",
         "Another paragraph about the city streets."],
        targets,
    )
    duplicates = [finding for finding in report.findings if finding.kind == "повтор"]
    assert len(duplicates) == 2
    assert {finding.block for finding in duplicates} == {1, 2}


def test_glossary_file_terms_are_audited(tmp_path):
    # Термины глоссария файла проверяются наравне с памятью: перевод принял
    # и их тоже, и термин без перевода не должен проходить молча.
    report = audit(
        tmp_path,
        ["He held a dosimeter."],
        ["Он держал измеритель."],
        terms={"dosimeter": "дозиметр"},
    )
    assert "глоссарий" in kinds(report)
    assert report.glossary[0].original == "dosimeter"
    assert report.glossary[0].missed == 1


def test_keep_name_is_not_audited_as_a_term(tmp_path):
    # keep сильнее терминов: имя перевод вправе оставить дословно.
    report = audit(
        tmp_path,
        ["Bomb Light"],
        ["Bomb Light"],
        keep=["Bomb Light"],
        terms={"Bomb Light": "Бомбовый свет"},
    )
    assert report.findings == []


def test_alias_is_audited(tmp_path):
    memory = BookMemory(
        characters=[Character(name="Marcus", translation="Марк", aliases=["Mark"])]
    )
    found = audit(tmp_path, ["Mark arrived late."], ["Поздно приехал гость."], memory=memory)
    assert "глоссарий" in kinds(found)
    matched = audit(tmp_path, ["Mark arrived late."], ["Марк приехал поздно."], memory=memory)
    assert "глоссарий" not in kinds(matched)


def test_variant_spelling_is_not_a_miss(tmp_path):
    # Алиасы связывают персонажей в одну личность: у «Mazelle/Мазель» и
    # «Mazy/Мэйзи» один человек за двумя написаниями. Блок переведён, назван
    # вторым вариантом — замечание остаётся, но это не пропуск термина.
    memory = BookMemory(
        characters=[
            Character(name="Mazelle", translation="Мазель", aliases=["Mazy"]),
            Character(name="Mazy", translation="Мэйзи", aliases=["Mazelle"]),
        ]
    )
    report = audit(tmp_path, ["Mazy looked up."], ["Мэйзи подняла глаза."], memory=memory)
    assert "названо иначе" in kinds(report)
    assert "глоссарий" not in kinds(report)
    stat = next(item for item in report.glossary if item.original == "Mazy")
    assert (stat.mentioned, stat.matched, stat.renamed, stat.missed) == (1, 0, 1, 0)
    # Покрытие остаётся строгим: вариант памяти не превращается в совпадение,
    # иначе книга с двумя написаниями выглядела бы чистой.
    assert report.glossary_coverage == 0.0
    assert "«Мэйзи»" in report.findings[0].detail

    missing = audit(tmp_path, ["Mazy looked up."], ["Девочка подняла глаза."], memory=memory)
    assert "глоссарий" in kinds(missing)
    assert "названо иначе" not in kinds(missing)


def test_report_counts_renamed_terms(tmp_path):
    memory = BookMemory(
        characters=[
            Character(name="Mazelle", translation="Мазель", aliases=["Mazy"]),
            Character(name="Mazy", translation="Мэйзи", aliases=["Mazelle"]),
        ]
    )
    report = audit(tmp_path, ["Mazy looked up."], ["Мэйзи подняла глаза."], memory=memory)
    text = format_report(report)
    assert "названо иначе 1" in text


def test_report_shows_errors_first(tmp_path):
    # Примеры в человекочитаемом отчёте: ошибки раньше предупреждений,
    # порядок внутри групп прежний.
    report = audit(
        tmp_path,
        ["He left the station.", "In 1939 he left."],
        ["Он уехал со станции в 1939.", "Он уехал."],
    )
    lines = format_report(report).splitlines()
    error_index = next(i for i, line in enumerate(lines) if line.lstrip().startswith("!"))
    warning_index = next(i for i, line in enumerate(lines) if line.lstrip().startswith("~"))
    assert error_index < warning_index


def test_grouped_number_before_slash_is_not_a_date_pair(tmp_path):
    # «SOL 39,853/1347HRS» → «СОЛ 39 853 / 13:47»: слеш режет военное время,
    # а разрядная группа не половина даты.
    report = audit(tmp_path, ["SOL 39,853/1347HRS"], ["СОЛ 39 853 / 13:47."])
    assert "числа" not in kinds(report)


def test_spoken_time_with_oh_prefix_is_not_a_surplus(tmp_path):
    # «oh-three-twenty-nine» — произнесённые 03:29; «oh» — ноль, не разрыв цепочки.
    report = audit(
        tmp_path,
        ["She arrived at oh-three-twenty-nine, give or take."],
        ["Она приехала в 03:29, с небольшим."],
    )
    assert "числа" not in kinds(report)


def test_hundred_hours_wording_is_not_a_surplus(tmp_path):
    # «twenty-two hundred hours» → «22:00» — то же время словами.
    report = audit(
        tmp_path,
        ["Shortly after twenty-two hundred hours, the call came."],
        ["Вскоре после 22:00 позвонили."],
    )
    assert "числа" not in kinds(report)


def test_wrong_minutes_in_time_are_caught(tmp_path):
    # Обратная сторона: «2003HRS» → «20:00» — перевод перепутал минуты,
    # и лишнее @20:00 всплывает предупреждением.
    report = audit(tmp_path, ["SOL 39,858/2003HRS"], ["СОЛ 39 858 / 20:00."])
    numbers = [finding for finding in report.findings if finding.kind == "числа"]
    assert len(numbers) == 1
    assert "@20:00" in numbers[0].detail
