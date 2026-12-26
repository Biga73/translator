from __future__ import annotations

import re
from collections.abc import Iterable

from ..documents.inline import leftover_markers, visible
from ..verbatim import WORD_RE, is_verbatim, same_translation

# Настоящий отказ — это мета-текст про сам перевод: шаблонная фраза стоит в
# начале ответа и в той же фразе называет задачу («translate», «перевести»,
# «текст»). В прозе «К сожалению, я не могу…» обычна («Unfortunately, I can’t—»),
# поэтому в середине ответа и без упоминания перевода она ничего не значит.
REFUSAL_LEAD_RE = re.compile(
    r"^\W*(?:"
    r"i(?:'m| am)?\s+(?:very\s+)?(?:sorry|unable|cannot|can['’]t|won['’]t|will not)"
    r"|as\s+an?\s+ai"
    r"|(?:извините|к\s+сожалению)[, ]+(?:я\s+)?не\s+(?:могу|смогу|получается|удастся)"
    r"|(?:я\s+)?(?:не\s+(?:могу|смогу|в\s+состоянии)|отказываюсь)"
    r")\b",
    re.IGNORECASE,
)
# «книг» из списка убран: в книгах это слово в каждой второй реплике
# («бухгалтерских книг»), а отказ без слова о переводе ловится и без него.
REFUSAL_TASK_RE = re.compile(
    r"translat|passage|excerpt|the text|this text"
    r"|переве|текст|отрывок|фрагмент",
    re.IGNORECASE,
)
AI_IDENTITY_RE = re.compile(
    r"as an ai|i(?:'m| am) an? ai|language model|языковая модель|искусственный интеллект",
    re.IGNORECASE,
)
# Та же лексика как тема книги: блок про искусственный интеллект переводится
# словами про искусственный интеллект. «AI» отдельно — сокращение, которого в
# узком списке нет, поэтому для исходника поле шире.
AI_TOPIC_RE = re.compile(
    r"\bA\.?I\.?\b|\bLLMs?\b|machine learning|artificial intelligence|нейросет",
    re.IGNORECASE,
)
# Служебная фраза вокруг перевода: «Sure! Вот перевод: …» или «… Tell me if you
# need anything else». Кириллица в ответе есть, поэтому правило «нет кириллицы»
# её не видит, а в память такая запись уносится с мусором на краю абзаца.
# Нужны два слова и слово о выдаче: одиночное «Sure!» — реплика персонажа.
META_PHRASE_RE = re.compile(
    r"\b(?:sure|certainly|okay|done|here(?:'s| is| are)|here you go|below|note"
    r"|translation|translated text|the text below|let me know|anything else"
    r"|hope this helps|want me to|would you like)\b",
    re.IGNORECASE,
)
# Подсказка вместо перевода. Блок памяти и глоссарий подаются моделью строками
# «- Оригинал → Перевод» под заголовком, и иногда ответ состоял из самой этой
# подсказки: 33 таких блока в одиннадцати готовых книгах, и каждый ушёл в память
# переводов, откуда расходился по остальным. Стрелки в прозе не бывает, но
# требование заголовка сужает ложные срабатывания; русские заголовки модель
# переворачивает по-своему («ПАМЯТЬ КНИГ», «ВОСПОМИНАНИЯ О КНИГЕ»), поэтому
# ловятся только «Термины:»/«Персонажи:» — они встречались во всех 33 блоках.
SCAFFOLD_ARROW = "→"
SCAFFOLD_HEADER_RE = re.compile(
    r"BOOK MEMORY|must be followed exactly"
    r"|fixed translations|do not translate these names"
    r"|Термины\s*:|Персонажи\s*:|Стиль\s*:|Диалог\s*:"
    r"|Terms\s*:|Characters\s*:|Style\s*:|Dialogue\s*:",
    re.IGNORECASE,
)
# Целевой язык проверяется по своему алфавиту: ответ без единой буквы целевого
# алфавита — не перевод, а фраза самой модели («I cannot do that») или оставшаяся
# латиница. Правило стоит отдельно от отказа: шаблонной фразы в начале нет, а
# непереведённый блок есть — и он уходил в память переводов. Для английского
# цели (обратный перевод поддержан README) требовать кириллицу нельзя.
CYRILLIC_RE = re.compile(r"[а-яёіїєґ]", re.IGNORECASE)
LATIN_RE = re.compile(r"[a-z]", re.IGNORECASE)
CYRILLIC_LANGS = {"ru", "uk"}
# (буквы цели, буквы исходника, название букв в родительном падеже): «в переводе
# нет кириллицы». Ответ судится по алфавиту — блок третьего письма (арабская
# вывеска, иероглифы) непереведённым не считается: правило ловит текст, который
# остался в алфавите исходника.
TARGET_SCRIPT: dict[str, tuple[re.Pattern[str], re.Pattern[str], str]] = {
    "ru": (CYRILLIC_RE, LATIN_RE, "кириллицы"),
    "uk": (CYRILLIC_RE, LATIN_RE, "кириллицы"),
    "en": (LATIN_RE, CYRILLIC_RE, "латиницы"),
}


def _normalized(text: str) -> str:
    return " ".join(text.split())


def _plain(text: str) -> str:
    """Видимая часть ответа: маркеры — не перевод и не знаки различия."""
    return _normalized(visible(text))


def _opening(text: str, limit: int = 200) -> str:
    """Первая фраза ответа — там, где у отказа стоит слово о переводе."""
    head = text[:limit]
    match = re.search(r"[!?…]|[.](?=\s|$)", head)
    return head[: match.end()] if match else head


def _sentences(text: str) -> list[str]:
    """Фразы ответа по концам предложений; двоеточие тоже разделяет — за ним у
    надставки обычно начинается сам перевод («Here is the translation: …»)."""
    return [
        part
        for part in (piece.strip() for piece in re.split(r"(?<=[!?…:])\s+|(?<=\.)\s+", text))
        if part
    ]


def _meta_phrase(fragment: str) -> bool:
    """Фраза без единой кирилличной буквы, называющая выдачу, а не её содержание."""
    return (
        bool(META_PHRASE_RE.search(fragment))
        and not CYRILLIC_RE.search(fragment)
        and len(WORD_RE.findall(fragment)) >= 2
    )


def _meta_frame(text: str) -> bool:
    """Надставка модели вокруг перевода — в первой фразе или в последней.

    Внутри ответа такая фраза ничего не значит: её не отделить от цитаты,
    заголовка или реплики, а ловить нужно края блока, где перевод кончается.
    """
    parts = _sentences(text)
    if len(parts) < 2:
        # Одна фраза — весь ответ: служебную фразу от перевода неотличить, а
        # ответ без букв целевого языка видит правило ниже.
        return False
    return _meta_phrase(parts[0]) or _meta_phrase(parts[-1])


def translation_problem(
    source: str,
    translation: str,
    keep: Iterable[str] = (),
    target_lang: str = "ru",
) -> str | None:
    """Причина, по которой ответ модели нельзя считать переводом."""
    text = _normalized(translation)
    if not text or not _plain(text):
        return "пустой перевод"
    if leftover_markers(source, text):
        # Сверка с исходником: «[[1]]» в сноске — текст книги, а огрызок
        # протокола — то, чего в блоке не было. Без сравнения валидатор отвергал
        # перевод любого блока с библиографической ссылкой, и он не переводился
        # никогда: в TM такая запись не лежала, и прогон спрашивал блок снова.
        return "в переводе остались служебные маркеры"
    if SCAFFOLD_ARROW in text and SCAFFOLD_HEADER_RE.search(text):
        return "в переводе подсказка вместо перевода"
    if same_translation(source, translation):
        if is_verbatim(source, keep):
            return None
        return "не переведено (совпадает с исходником)"
    if _refused(source, text):
        return "модель отказалась переводить"
    # Дословный блок (числа, URL, аббревиатура, имя из keep) букв не требует.
    if is_verbatim(source, keep):
        return None
    script, foreign, letters = TARGET_SCRIPT.get(target_lang, (None, None, ""))
    if script is None:
        return None
    plain_target = _plain(text)
    if not script.search(plain_target) and foreign.search(plain_target):
        # Шаблонная или служебная фраза объясняет, откуда взялась чужая графика.
        if REFUSAL_LEAD_RE.match(text) or _meta_frame(text):
            return "модель отказалась переводить"
        return f"в переводе нет {letters}"
    if target_lang in CYRILLIC_LANGS and _meta_frame(text):
        return "модель добавила служебную фразу"
    return None


def _refused(source: str, text: str) -> bool:
    # Слова модели о себе — отказ, только если стоят на краю ответа (первая или
    # последняя фраза) и если исходник об ИИ не говорит: рассказ про
    # искусственный интеллект переводится словами про искусственный интеллект, и
    # в середине абзаца эта фраза — текст книги. Раньше поиск шёл по всему
    # ответу, и валидатор отвергал перевод любого блока SF-прозы про ИИ.
    if _ai_self(text) and not _ai_topic(_plain(source)):
        return True
    if not REFUSAL_LEAD_RE.match(text):
        return False
    plain_source = _plain(source)
    if not REFUSAL_TASK_RE.search(_opening(text)):
        return False
    # Такая же конструкция в исходнике — реплика персонажа, её перевод и есть.
    return not (
        REFUSAL_LEAD_RE.match(plain_source) and REFUSAL_TASK_RE.search(plain_source)
    )


def _ai_self(text: str) -> bool:
    """Модель заговорила о себе — во фразе на краю ответа."""
    parts = _sentences(text)
    return any(AI_IDENTITY_RE.search(part) for part in parts[:1] + parts[-1:])


def _ai_topic(text: str) -> bool:
    """Исходник говорит об искусственном интеллекте — в любом написании."""
    return bool(AI_IDENTITY_RE.search(text) or AI_TOPIC_RE.search(text))
