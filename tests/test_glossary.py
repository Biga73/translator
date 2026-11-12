from __future__ import annotations

from translator.glossary.loader import load_glossary


def test_glossary_only_matches_present_terms(tmp_path):
    path = tmp_path / "g.yaml"
    path.write_text(
        "terms:\n  Heavy Water: Тяжёлая вода\n  Polostan: Полостан\n"
        "keep:\n  - Bomb Light\n",
        encoding="utf-8",
    )
    glossary = load_glossary(path)
    block = glossary.prompt_block("We need Heavy Water and Bomb Light now.")
    assert "Heavy Water → Тяжёлая вода" in block
    assert "Polostan" not in block
    assert "Bomb Light" in block


def test_empty_glossary_returns_none(tmp_path):
    path = tmp_path / "empty.yaml"
    path.write_text("terms: {}\nkeep: []\n", encoding="utf-8")
    assert load_glossary(path) is None
    assert load_glossary(None) is None
