from __future__ import annotations

from translator.pipeline.validate import translation_problem


def test_inline_markup_does_not_hide_echo():
    assert (
        translation_problem("Hello ⟦1⟧world⟦/1⟧.", "Hello world.")
        == "не переведено (совпадает с исходником)"
    )


def test_normal_translation_passes():
    assert translation_problem("Hello ⟦1⟧world⟦/1⟧.", "Привет, ⟦1⟧мир⟦/1⟧.") is None


def test_chunk_markers_are_rejected():
    assert translation_problem("One.", "[[1]] Один.") is not None


def test_refusal_in_source_is_allowed():
    source = "He said: I cannot help you."
    assert translation_problem(source, "Он сказал: я не могу вам помочь.") is None


def test_refusal_answer_is_rejected():
    assert (
        translation_problem("Hello.", "I cannot translate this.")
        == "модель отказалась переводить"
    )
