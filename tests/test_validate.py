from __future__ import annotations

from translator.pipeline.validate import translation_problem
from translator.verbatim import (
    REASON_ABBREVIATION,
    is_ambiguous_word,
    is_verbatim,
    verbatim_reason,
)


def test_inline_markup_does_not_hide_echo():
    assert (
        translation_problem("Hello ⟦1⟧world⟦/1⟧.", "Hello world.")
        == "не переведено (совпадает с исходником)"
    )


def test_normal_translation_passes():
    assert translation_problem("Hello ⟦1⟧world⟦/1⟧.", "Привет, ⟦1⟧мир⟦/1⟧.") is None


def test_chunk_markers_are_rejected():
    assert translation_problem("One.", "[[1]] Один.") is not None


def test_malformed_inline_markers_are_rejected():
    assert translation_problem("Thank you, ma’am.", "/1]] «Спасибо, мэм».") == (
        "в переводе остались служебные маркеры"
    )
    assert translation_problem("I was so careful.", "Я был такой/1] осторожный.") == (
        "в переводе остались служебные маркеры"
    )


def test_refusal_in_source_is_allowed():
    source = "He said: I cannot help you."
    assert translation_problem(source, "Он сказал: я не могу вам помочь.") is None


def test_prompt_scaffolding_is_rejected():
    # Реальный дефект из готовой книги: вместо перевода выведен блок памяти.
    assert translation_problem("Also by Chris Carter", "ПАМЯТЬ КНИГ (следуйте точно): Термины: - Facebook → Facebook - Great Britain → Великобритания") == (
        "в переводе подсказка вместо перевода"
    )


def test_scaffolding_prefix_before_real_translation_is_rejected():
    target = (
        "ПАМЯТЬ О КНИГЕ (следует соблюдать точно): Персонажи: - Пит → Пит (м) "
        "Пит вывалился из магазина, всё ещё тяжело дыша."
    )
    assert translation_problem("Pete fell out of the shop.", target) == (
        "в переводе подсказка вместо перевода"
    )


def test_arrow_without_scaffolding_header_passes():
    assert translation_problem("Pick a path.", "Выбери путь: → вперёд.") is None


def test_scaffolding_header_without_arrow_passes():
    assert translation_problem("See the terms below.", "См. Термины: ниже.") is None


def test_refusal_answer_is_rejected():
    assert (
        translation_problem("Hello.", "I cannot translate this.")
        == "модель отказалась переводить"
    )


def test_russian_refusal_answer_is_rejected():
    assert (
        translation_problem("Hello.", "К сожалению, я не могу перевести этот текст.")
        == "модель отказалась переводить"
    )


def test_english_boilerplate_without_task_words_is_rejected():
    assert (
        translation_problem("Hello world.", "I cannot do that")
        == "модель отказалась переводить"
    )


def test_short_russian_answer_is_not_a_refusal():
    assert translation_problem("I can’t go.", "Я не могу пойти.") is None


def test_unable_in_the_middle_of_a_translation_is_not_a_refusal():
    # «Unfortunately, I can’t—» в голосовом приветствии: отказ здесь — это
    # смысл реплики, а не поведение модели.
    source = "‘Hello, you’ve reached the front desk of the Marlow Clinic. Unfortunately, I can’t—’"
    target = "«Здравствуйте, вы позвонили на ресепшн клиники Марлоу. К сожалению, я не могу…»"
    assert translation_problem(source, target) is None


def test_refusal_words_in_translated_prose_are_not_a_refusal():
    source = (
        "‘What I’m going to ask you to do is picture the room again, but "
        "unfortunately, I can’t tell you which year it was.’"
    )
    target = (
        "«Я попрошу вас мысленно вернуться в ту комнату, но, к сожалению, "
        "не могу сказать, какой это был год.»"
    )
    assert translation_problem(source, target) is None


def test_dialogue_lead_with_task_word_in_next_sentence_is_allowed():
    # Реплика «Не могу сказать.» открывает блок, а слово из списка отказов
    # («текст») встречается дальше — в пересказе того, что герой сделал.
    source = (
        "“Can’t tell you.” He took out a sheet torn from the accounting text "
        "and pushed the pile of notes across the table."
    )
    target = (
        "— Не могу сказать. Он достал листок, оторванный от бухгалтерского "
        "текста, и придвинул стопку купюр через стол."
    )
    assert translation_problem(source, target) is None


def test_book_word_alone_is_not_a_task_word():
    assert translation_problem(
        "“I can’t remember the price.”", "— Не могу вспомнить цену этих книг."
    ) is None


def test_verbatim_blocks_are_recognised():
    assert is_verbatim("44")
    assert is_verbatim("v3.1")
    assert is_verbatim("www.randomhouse.ca")
    assert is_verbatim("FSS")
    assert is_verbatim("USA")
    assert is_verbatim("Copyright © 2013 1310945 Ontario Inc.")
    assert is_verbatim("⟦1⟧⟦/1⟧⟦2⟧⟦/2⟧FSS")
    assert is_verbatim("Bomb Light", keep=["Bomb Light"])


def test_prose_is_not_verbatim():
    assert not is_verbatim("PART ONE")
    assert not is_verbatim("in 44")
    assert not is_verbatim("He was 44.")
    assert not is_verbatim("Copyright law changed in 2013.")
    assert not is_verbatim("Termination Shock")
    assert not is_verbatim("VICTORY")
    assert not is_verbatim("ACKNOWLEDGEMENTS")
    assert not is_verbatim("I")


def test_publisher_addresses_and_handles_are_verbatim():
    assert is_verbatim("grandcentralpublishing.com")
    assert is_verbatim("SimonandSchuster.com")
    assert is_verbatim("EMILYBESTLERBOOKS.COM")
    assert is_verbatim("twitter.com/grandcentralpub")
    assert is_verbatim("Authors.SimonandSchuster.com/Chris-Carter")
    assert is_verbatim("@ChrisCarterBooksOfficial")
    assert is_verbatim("Facebook.com/EmilyBestler @EmilyBestler")


def test_isbn_and_chapter_labels_are_verbatim():
    assert is_verbatim("ISBN 978-1-4767-6571-6")
    assert is_verbatim("ISBN: 978-1-59780-293-2")
    assert is_verbatim("CRUSH: 1011.")
    assert is_verbatim("STRETCH: 3351.")


def test_service_identifiers_are_verbatim():
    assert is_verbatim("E3-20230718-JV-NF-ORI")
    assert is_verbatim("122001FOBRhino")
    assert is_verbatim("DOPS1207102375")
    assert is_verbatim("3g2uptkl78pq6kufa9m")


def test_addresses_do_not_swallow_prose():
    # Точка внутри слова — адрес, но не любой блок с точкой: «End.» и «U.S.»
    # переводом остаются, а «Warning: 5» не ярлык капсом, поэтому не метка.
    assert not is_verbatim("End.")
    assert not is_verbatim("U.S.")
    assert not is_verbatim("Warning: 5")
    assert not is_verbatim("Note: 3")
    assert not is_verbatim("123 Main St")
    assert not is_verbatim("Termination")
    assert not is_verbatim("The Publishing House")
    # Класс адреса ASCII-only: кириллица адресом не считается.
    assert not is_verbatim("слово.точка")


def test_verbatim_echo_is_accepted():
    assert translation_problem("v3.1", "v3.1") is None
    assert translation_problem("ISBN: 978-1-59780-293-2", "ISBN: 978-1-59780-293-2") is None
    assert translation_problem("CRUSH: 1011.", "CRUSH: 1011.") is None
    assert translation_problem("SimonandSchuster.com", "SimonandSchuster.com") is None
    assert (
        translation_problem("Hello.", "Hello.")
        == "не переведено (совпадает с исходником)"
    )


def test_latin_answer_without_refusal_words_is_not_a_translation():
    # Ответ без единой кирилличной буквы — не перевод, даже если шаблонной
    # фразы отказа в начале нет. Прежняя проверка сидела внутри ветки отказа.
    assert translation_problem("The door opened.", "Go quickly.") == (
        "в переводе нет кириллицы"
    )
    assert translation_problem(
        "В комнате показывали фильм.", "In the room they showed language films."
    ) == "в переводе нет кириллицы"


def test_latin_answer_is_allowed_for_a_latin_target():
    assert translation_problem("Привет.", "Hello there.", target_lang="en") is None


def test_verbatim_answer_without_cyrillic_is_accepted():
    # Дословный блок из правила №2: имя из keep остаётся латиницей.
    assert translation_problem("Bomb Light", "Bomb Lights", keep=["Bomb Light"]) is None


def test_token_only_answer_is_an_empty_translation():
    # ⟦1⟧⟦/1⟧ без текста: видимого содержимого нет, узел соберётся пустым
    # и на следующем извлечении блок исчезнет вовсе.
    assert translation_problem("He could <not> go.", "⟦1⟧⟦/1⟧") == "пустой перевод"


def test_fraction_in_answer_is_not_a_service_marker():
    assert translation_problem("Take [2/3] of it.", "Возьмите [2/3] этого.") is None


def test_source_citation_survives_validation():
    """«[[1]]» в исходнике — номер сноски: перевод обязан сохранить его, а не потерять."""
    assert translation_problem(
        "Sources: [[1]] and [[2]].", "Источники: [[1]] и [[2]]."
    ) is None
    assert translation_problem("See ⟦2⟧ note about him.", "См. ⟦2⟧ note о нём.") is None


def test_extra_marker_without_a_source_bracket_is_rejected():
    assert translation_problem("One plain line.", "Перевод [[1]].") == (
        "в переводе остались служебные маркеры"
    )
    assert translation_problem("Sources: [[1]].", "Источники: [[1]] и [[2]].") == (
        "в переводе остались служебные маркеры"
    )


def test_prose_about_artificial_intelligence_is_translated():
    """Фраза об ИИ в ответе про ИИ — перевод, а не слова модели о себе."""
    assert (
        translation_problem(
            "The exhibit explained artificial intelligence.",
            "Экспозиция объясняла искусственный интеллект.",
        )
        is None
    )
    assert (
        translation_problem(
            "The AI woke up in the dark.",
            "Искусственный интеллект проснулся в темноте.",
        )
        is None
    )
    assert (
        translation_problem("Her name was Ai.", "Её звали Ай.") is None
    )


def test_ai_identity_refusal_is_positional():
    assert (
        translation_problem(
            "Translate the passage.",
            "As an AI language model, I cannot translate this text.",
        )
        == "модель отказалась переводить"
    )
    assert (
        translation_problem(
            "Переведи абзац.", "Как языковая модель, я не могу это перевести."
        )
        == "модель отказалась переводить"
    )
    # Хвост ответа — тоже край блока: перевод кончился, началась модель.
    assert (
        translation_problem(
            "The door opened.",
            "Дверь открылась. As an AI, I cannot continue.",
        )
        == "модель отказалась переводить"
    )


def test_service_phrase_around_the_translation_is_rejected():
    assert (
        translation_problem(
            "The door opened.", "Here is the translation: Дверь открылась."
        )
        == "модель добавила служебную фразу"
    )
    assert (
        translation_problem(
            "The door opened.",
            "Дверь открылась. Tell me if you need anything else.",
        )
        == "модель добавила служебную фразу"
    )
    # Одиночное «Sure!» и цитата латиницей — текст книги, а не надставка модели.
    assert translation_problem("Sure! I am coming.", "Sure! Я сейчас подойду.") is None
    assert (
        translation_problem(
            'He said "Never give up!" and left.',
            'Он сказал «Never give up!» и вышел.',
        )
        is None
    )


def test_target_script_is_the_alphabet_of_the_target_language():
    assert translation_problem("! تدخل لا – محظورة", "! لا تدخل – محظورة") is None
    assert (
        translation_problem("Привет.", "Здравствуй!", target_lang="en")
        == "в переводе нет латиницы"
    )


def test_verbatim_reason_names_the_class():
    assert verbatim_reason("44") == "только цифры и знаки"
    assert verbatim_reason("www.randomhouse.ca") == "адрес или почта"
    assert verbatim_reason("v3.1") == "номер версии"
    assert verbatim_reason("Bomb Light", keep=["Bomb Light"]) == "имя из глоссария"
    assert verbatim_reason("Copyright © 2013 Apress Inc.") == "копирайт"
    assert verbatim_reason("ISBN 0-14-044926-X") == "номер ISBN"
    assert verbatim_reason("CRUSH: 1011.") == "метка с номером"
    assert verbatim_reason("E3-20230718-JV-NF-ORI") == "служебный идентификатор"
    assert verbatim_reason("FSS") == REASON_ABBREVIATION
    assert verbatim_reason("Termination Shock") is None


def test_ambiguous_abbreviation_is_distinguished_from_a_code():
    assert is_ambiguous_word("NO")
    assert is_ambiguous_word("IT")
    assert not is_ambiguous_word("FSS")
    assert not is_ambiguous_word("ISBN 978-1-4767-6571-6")
