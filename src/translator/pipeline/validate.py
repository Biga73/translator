from __future__ import annotations

import re

CHUNK_MARKER_RE = re.compile(r"\[\[\d+\]\]")
INLINE_TOKEN_RE = re.compile(r"⟦/?\d+⟧")
REFUSAL_RE = re.compile(
    r"(?:as an ai|i(?:'m| am) (?:sorry|unable)|i cannot (?:translate|comply|help|do that)|"
    r"i can['’]t (?:translate|comply|help)|"
    r"извините,? (?:я )?не могу|к сожалению,? (?:я )?не могу|"
    r"не могу (?:перевести|выполнить))",
    re.IGNORECASE,
)


def _normalized(text: str) -> str:
    return " ".join(text.split())


def _plain(text: str) -> str:
    return _normalized(INLINE_TOKEN_RE.sub("", text))


def translation_problem(source: str, translation: str) -> str | None:
    """Причина, по которой ответ модели нельзя считать переводом."""
    text = _normalized(translation)
    if not text:
        return "пустой перевод"
    if CHUNK_MARKER_RE.search(text):
        return "в переводе остались служебные маркеры [[n]]"
    if _plain(source).casefold() == _plain(translation).casefold():
        return "не переведено (совпадает с исходником)"
    if REFUSAL_RE.search(text) and not REFUSAL_RE.search(_plain(source)):
        return "модель отказалась переводить"
    return None
