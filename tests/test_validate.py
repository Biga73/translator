from __future__ import annotations

from translator.pipeline.validate import translation_problem
from translator.verbatim import is_verbatim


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


def test_verbatim_echo_is_accepted():
    assert translation_problem("v3.1", "v3.1") is None
    assert (
        translation_problem("Hello.", "Hello.")
        == "не переведено (совпадает с исходником)"
    )
