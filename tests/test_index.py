from __future__ import annotations

from translator.memory.index import index_text, split_sentences


def by_text(text: str, min_count: int = 2) -> dict[str, int]:
    return {candidate.text: candidate.count for candidate in index_text(text, min_count=min_count)}


def test_merges_possessives_and_keeps_full_name():
    text = (
        "Owen Crisp-Upjohn arrived early. Owen’s coat was wet. "
        "Owen said nothing. Owen left. Owen Crisp-Upjohn sighed."
    )
    counts = by_text(text)
    assert counts["Owen"] == 3
    assert counts["Owen Crisp-Upjohn"] == 2


def test_drops_sentence_start_noise_without_dropping_names():
    text = (
        "But he was late. The Germans came. The Germans left. He waited. "
        "The Swede laughed. The Swede left. Owen waited. Owen left."
    )
    counts = by_text(text)
    assert "But" not in counts
    assert "He" not in counts
    assert "The Germans" in counts
    assert "The Swede" in counts
    assert "Owen" in counts


def test_keeps_acronyms_and_titles_split_correctly():
    text = (
        "Mr. Smith arrived. The NKVD came. NKVD left. Smith waited. "
        "The NKVD returned. NKVD headquarters."
    )
    counts = by_text(text)
    assert counts["NKVD"] == 4
    assert counts["Smith"] == 2
    assert "Mr" not in counts
    assert "The NKVD" not in counts


def test_multiword_places_with_connectors():
    text = (
        "He worked at the Institut du Radium in Paris. "
        "The Institut du Radium was famous. "
        "She lived on Plaça de Catalunya. Plaça de Catalunya was crowded."
    )
    counts = by_text(text)
    assert counts["Institut du Radium"] == 2
    assert counts["Plaça de Catalunya"] == 2


def test_min_count_filters_rare_candidates():
    text = "Aurora spoke once. Brandt spoke once. Brandt spoke twice."
    counts = by_text(text, min_count=2)
    assert "Brandt" in counts
    assert "Aurora" not in counts


def test_contexts_are_recorded():
    candidates = index_text("Owen arrived early. Owen left late.", min_count=2)
    owen = next(candidate for candidate in candidates if candidate.text == "Owen")
    assert owen.contexts
    assert "Owen" in owen.contexts[0]


def test_split_sentences_keeps_abbreviations():
    parts = split_sentences("Mr. Smith arrived. He met Dr. Owen. They left.")
    assert len(parts) == 3
    assert parts[0].startswith("Mr. Smith")


def test_strips_trailing_possessive_apostrophe():
    text = (
        "Suffolks’ house was old. Suffolks’ car was new. "
        "Joliot-Curies’ laboratory. Joliot-Curies’ daughter."
    )
    counts = by_text(text)
    assert counts["Suffolks"] == 2
    assert counts["Joliot-Curies"] == 2
    assert "Suffolks’" not in counts
    assert "Joliot-Curies’" not in counts


def test_lowercase_common_word_is_not_a_glossary_entry():
    text = "The hotel was full. Another hotel opened. The hotel closed."
    counts = by_text(text, min_count=2)
    assert "The hotel" not in counts
    assert "hotel" not in counts
