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
# Контрольная цифра ISBN-10 — буква X («0-14-044926-X»), поэтому она разрешена на
# конце; класс без неё отвергал такой номер и блок спрашивался у модели каждый прогон.
# Требование цифры впереди отсекает «ISBN X» и «ISBN: —».
ISBN_RE = re.compile(r"^ISBN\b[\s:]*(?=[\d\s-]*\d)[\d\s-]*X?$", re.IGNORECASE)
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


# Класс, у которого два прочтения: «NO» — и аббревиатура, и слово «нет».
# Остальные классы однозначны, предупреждение нужно только этому.
REASON_ABBREVIATION = "аббревиатура"

# Слова, которые в английской прозе встречаются чаще, чем в списках
# сокращений: по ним аудит и различает «аббревиатуру» от «не переведено».
# Здесь только слова из трёх букв и меньше — они и выглядят как сокращение;
# `ENGLISH_WORDS` аудита шире и отвечает на другой вопрос — «похож ли весь блок
# на английскую прозу».
COMMON_WORDS = {
    "a", "an", "and", "as", "at", "be", "but", "by", "do", "for", "go", "he",
    "her", "his", "if", "in", "is", "it", "its", "me", "no", "not", "of", "on",
    "or", "our", "say", "she", "so", "the", "to", "up", "us", "we", "yes", "you",
}


def is_ambiguous_word(text: str) -> bool:
    """Одно капсово короткое слово, которое читается ещё и как английское."""
    words = WORD_RE.findall(_plain(text))
    return (
        len(words) == 1 and words[0].isupper() and words[0].casefold() in COMMON_WORDS
    )


def verbatim_reason(text: str, keep: Iterable[str] = ()) -> str | None:
    """Почему блок допустимо оставить дословно; None — блок нужно перевести.

    Правило намеренно узкое: цифры и знаки, URL, версии, одиночные
    аббревиатуры, копирайт и имена из списка keep. Проза, даже короткая,
    сюда не попадает — иначе непереведённый текст закэшировался бы навсегда.

    С 16.12.2026 сюда же относятся выходные данные, которых в прозе быть не
    может: адреса без схемы и соцсети, ISBN, метки глав вида «Слово: число» и
    служебные идентификаторы издателя. Раньше модель оставляла их без изменений
    (и была права), но проверка считала это непереводом, блок не кэшировался и
    каждый прогон спрашивал модель заново.

    Класс возвращается строкой, а не булем, потому что причины читают люди:
    аудит пишет её в замечание, и «имя из глоссария» и «аббревиатура» — разные
    предложения. `is_verbatim` — тот же ответ, свёрнутый в да/нет.
    """
    plain = _plain(text)
    if not plain:
        return "пустой блок"
    if not any(character.isalpha() for character in plain):
        return "только цифры и знаки"
    if URL_RE.fullmatch(plain) or EMAIL_RE.fullmatch(plain):
        return "адрес или почта"
    if VERSION_RE.fullmatch(plain):
        return "номер версии"
    folded = plain.casefold()
    if any(folded == str(name).strip().casefold() for name in keep if str(name).strip()):
        return "имя из глоссария"
    if (
        len(plain) <= MAX_COPYRIGHT_LENGTH
        and COPYRIGHT_START_RE.match(plain)
        and YEAR_RE.search(plain)
        and COPYRIGHT_MARK_RE.search(plain)
    ):
        return "копирайт"
    if ISBN_RE.fullmatch(plain):
        return "номер ISBN"
    if LABEL_RE.fullmatch(plain):
        return "метка с номером"
    if _tokens_are_addresses(plain):
        return "адрес или номер"
    if _looks_like_id(plain):
        return "служебный идентификатор"
    words = WORD_RE.findall(plain)
    if len(words) != 1:
        return None
    word = words[0]
    if len(word) < 2 or not word.isupper():
        return None
    # Длинное слово капсом — это, скорее всего, заголовок («VICTORY»),
    # который нужно перевести; оставляем только короткие аббревиатуры.
    if len(word) <= 3 or not re.search(r"[AEIOU]", word):
        return REASON_ABBREVIATION
    return None


def is_verbatim(text: str, keep: Iterable[str] = ()) -> bool:
    return verbatim_reason(text, keep) is not None
