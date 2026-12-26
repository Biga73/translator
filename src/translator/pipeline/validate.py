from __future__ import annotations

import re
from collections.abc import Iterable

from ..documents.inline import leftover_markers, visible
from ..verbatim import is_verbatim, same_translation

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
# Целевые языки пайплайна кириллические (ru, uk): ответ без единой кирилличной
# буквы — не перевод, а фраза самой модели («I cannot do that») или оставшаяся
# латиница. Правило стоит отдельно от отказа: шаблонной фразы в начале нет, а
# непереведённый блок есть — и он уходил в память переводов.
CYRILLIC_RE = re.compile(r"[а-яёіїєґ]", re.IGNORECASE)
CYRILLIC_LANGS = {"ru", "uk"}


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
    # Дословный блок (числа, URL, аббревиатура, имя из keep) кириллицы не требует.
    if target_lang in CYRILLIC_LANGS and not CYRILLIC_RE.search(_plain(text)):
        if not is_verbatim(source, keep):
            # Шаблонная фраза в начале объясняет, откуда взялась латиница.
            if REFUSAL_LEAD_RE.match(text):
                return "модель отказалась переводить"
            return "в переводе нет кириллицы"
    return None


def _refused(source: str, text: str) -> bool:
    if AI_IDENTITY_RE.search(text):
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
