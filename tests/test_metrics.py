from __future__ import annotations

import pytest

from translator.evaluation import metrics


def test_chrf_identical_is_100():
    chrf = metrics.Chrf()
    chrf.add("Ветер стих к вечеру.", "Ветер стих к вечеру.")
    assert chrf.score() == pytest.approx(100.0)


def test_chrf_unrelated_is_low():
    chrf = metrics.Chrf()
    chrf.add("Совершенно другой текст про море", "Гэтсби устроил приём в саду")
    assert chrf.score() < 30


def test_chrf_partial_change_is_between():
    chrf = metrics.Chrf()
    chrf.add("Ветер стих к вечеру и стало тихо", "Ветер стих к вечеру и стало холодно")
    assert 50 < chrf.score() < 100


def test_chrf_corpus_accumulates():
    chrf = metrics.Chrf()
    chrf.add("Привет мир", "Привет мир")
    chrf.add("Второй абзац", "Второй абзац")
    assert chrf.score() == pytest.approx(100.0)

    chrf.add("совсем другое", "непохожий текст")
    assert 0 < chrf.score() < 100


def test_bleu_identical_and_disjoint():
    bleu = metrics.Bleu()
    bleu.add("the wind was rising all afternoon", "the wind was rising all afternoon")
    assert bleu.score() == pytest.approx(100.0)

    other = metrics.Bleu()
    other.add("совершенно иной русский текст", "the wind was rising all afternoon")
    assert other.score() == 0.0


def test_latin_ratio_counts_english_words():
    assert metrics.latin_ratio("Привет world") == pytest.approx(0.5)
    assert metrics.latin_ratio("Всё переведено") == 0.0
    assert metrics.latin_ratio("Mr. Gatsby came") == 1.0
    assert metrics.latin_ratio("") == 0.0


def test_numbers_recall():
    assert metrics.numbers_recall("in 1922 there were 45 guests", "в 1922 году было 45 гостей") == 1.0
    assert metrics.numbers_recall("in 1922 there were 45 guests", "в 1922 году") == pytest.approx(0.5)
    assert metrics.numbers_recall("no digits here", "без цифр") is None


def test_dialogue_detection_and_style():
    assert metrics.is_dialogue("“Hello!” she cried.")
    assert not metrics.is_dialogue("She cried loudly.")
    assert metrics.dialogue_style_ok("— Здравствуйте! — завопил я.", "«Здравствуйте!» — завопил я.")
    assert not metrics.dialogue_style_ok("— Здравствуйте! — завопил я.", "Здравствуйте, завопил я.")
    assert metrics.dialogue_style_ok("Он пришёл домой.", "Он пришёл домой.")


def test_memorization_flags_copied_reference():
    reference = "Она вышла из дома и остановилась на верхней ступеньке мраморной лестницы"
    share, longest = metrics.memorization(reference, reference)
    assert share == 1.0
    assert longest == len(metrics.words(reference))

    share, longest = metrics.memorization("Совсем другой вариант того же отрывка", reference)
    assert share == 0.0
    assert longest < 4


def test_memorization_short_group_is_zero():
    share, _ = metrics.memorization("Коротко", "Тоже коротко")
    assert share == 0.0


def test_length_ratio():
    assert metrics.length_ratio("одно два три", "один два три") == pytest.approx(1.0)
    assert metrics.length_ratio("", "два слова") == 0.0
    assert metrics.length_ratio("длинный текст из многих слов", "коротко") > 2
