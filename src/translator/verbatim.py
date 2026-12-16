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
# Выходные данные: адрес без схемы и «www.» («grandcentralpublishing.com»,
# «twitter.com/grandcentralpub»), соцсеть («@EmilyBestler») и номер ISBN. В прозе
# точка внутри слова не встречается, поэтому класс ASCII-only: кириллица сюда
# не попадёт. Без последней точки в домене «End.» адресом не считается.
DOMAIN_RE = re.compile(r"[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+(?:/\S*)?")
HANDLE_RE = re.compile(r"@[A-Za-z0-9._-]+")
ISBN_RE = re.compile(r"^ISBN\b[\s:]*[-\d\s]+$", re.IGNORECASE)
# Метка главы или упражнения: ярлык капсом, двоеточие и номер («CRUSH: 1011.»).
# Регистр обязателен: «Warning: 5» под правило не попадает, потому что «arning»
# строчные, а класс допускает только заглавные и цифры.
LABEL_RE = re.compile(r"[A-Z][A-Z0-9]*(?: [A-Z][A-Z0-9]*)?: \d{1,6}\.?$")
# Только цифры и знаки: номер страницы, тире, многоточие.
PUNCTUATION_RE = re.compile(r"[\W\d]+")
MIN_ID_LENGTH = 10


def _plain(text: str) -> str:
    return " ".join(TOKEN_RE.sub("", text).split())


def same_translation(source: str, translation: str) -> bool:
    return _plain(source).casefold() == _plain(translation).casefold()


def _tokens_are_addresses(text: str) -> bool:
    """Каждый токен — адрес, номер или знак, но не слово."""
    tokens = text.split()
    if not tokens:
        return True
    for token in tokens:
        if PUNCTUATION_RE.fullmatch(token):
            continue
        if DOMAIN_RE.fullmatch(token) or HANDLE_RE.fullmatch(token):
            continue
        if URL_RE.fullmatch(token) or EMAIL_RE.fullmatch(token):
            continue
        return False
    return True


def _looks_like_id(text: str) -> bool:
    """Служебный идентификатор издателя: «DOPS1207102375», «15052004MNF-I»."""
    if len(text) < MIN_ID_LENGTH or " " in text:
        return False
    return any(character.isdigit() for character in text) and any(
        character.isalpha() for character in text
    )


def is_verbatim(text: str, keep: Iterable[str] = ()) -> bool:
    """Блок, который в переводе допустимо оставить дословно.

    Правило намеренно узкое: цифры и знаки, URL, версии, одиночные
    аббревиатуры, копирайт и имена из списка keep. Проза, даже короткая,
    сюда не попадает — иначе непереведённый текст закэшировался бы навсегда.

    С 16.12.2026 сюда же относятся выходные данные, которых в прозе быть не
    может: адреса без схемы и соцсети, ISBN, метки глав вида «Слово: число» и
    служебные идентификаторы издателя. Раньше модель оставляла их без изменений
    (и была права), но проверка считала это непереводом, блок не кэшировался и
    каждый прогон спрашивал модель заново.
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
    if ISBN_RE.fullmatch(plain) or LABEL_RE.fullmatch(plain):
        return True
    if _tokens_are_addresses(plain):
        return True
    if _looks_like_id(plain):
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
