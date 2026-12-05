from __future__ import annotations

import re
from collections.abc import Iterable

from .documents.inline import TOKEN_RE

URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"[^\s@]+@[^\s@]+\.[^\s@]+")
VERSION_RE = re.compile(r"v?\d+(?:\.\d+)+", re.IGNORECASE)
COPYRIGHT_START_RE = re.compile(r"^(?:copyright\b|©|\(c\))", re.IGNORECASE)
COPYRIGHT_MARK_RE = re.compile(
    r"©|\(c\)|\ball rights reserved\b|\binc\.?\b|\bltd\.?\b|\bllc\b", re.IGNORECASE
)
YEAR_RE = re.compile(r"\b(?:1[5-9]\d{2}|20\d{2})\b")
WORD_RE = re.compile(r"[^\W\d_]+")
MAX_COPYRIGHT_LENGTH = 200


def _plain(text: str) -> str:
    return " ".join(TOKEN_RE.sub("", text).split())


def same_translation(source: str, translation: str) -> bool:
    return _plain(source).casefold() == _plain(translation).casefold()


def is_verbatim(text: str, keep: Iterable[str] = ()) -> bool:
    """Блок, который в переводе допустимо оставить дословно.

    Правило намеренно узкое: цифры и знаки, URL, версии, одиночные
    аббревиатуры, копирайт и имена из списка keep. Проза, даже короткая,
    сюда не попадает — иначе непереведённый текст закэшировался бы навсегда.
    """
    plain = _plain(text)
    if not plain:
        return True
    if not any(character.isalpha() for character in plain):
        return True
    if URL_RE.fullmatch(plain) or EMAIL_RE.fullmatch(plain):
        return True
    if VERSION_RE.fullmatch(plain):
        return True
    folded = plain.casefold()
    if any(folded == str(name).strip().casefold() for name in keep if str(name).strip()):
        return True
    if (
        len(plain) <= MAX_COPYRIGHT_LENGTH
        and COPYRIGHT_START_RE.match(plain)
        and YEAR_RE.search(plain)
        and COPYRIGHT_MARK_RE.search(plain)
    ):
        return True
    words = WORD_RE.findall(plain)
    if len(words) != 1:
        return False
    word = words[0]
    if len(word) < 2 or not word.isupper():
        return False
    # Длинное слово капсом — это, скорее всего, заголовок («VICTORY»),
    # который нужно перевести; оставляем только короткие аббревиатуры.
    return len(word) <= 3 or not re.search(r"[AEIOU]", word)
