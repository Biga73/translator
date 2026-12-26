from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

from ..config import PROJECT_ROOT
from ..documents.epub import Chapter
from ..documents.inline import strip_tokens
from ..llm.client import LlamaClient, estimate_tokens
from ..llm.prompts import lang_name
from ..quality.runlog import artifact_key, same_file
from .book import BookMemory, load_memory, memory_from_dict

MATERIAL_BUDGET = 48_000
PER_CHAPTER_CAP = 1_600
# Каркас промпта вокруг выжимки: правила, форма ответа, заголовок и автор.
PROMPT_SLACK_TOKENS = 1_024

ANALYZER_SYSTEM = (
    "You are a literary editor building a translation bible for one book. "
    "From chapter excerpts you extract names, recurring terms, style and "
    "dialogue conventions, and give their fixed {target} renderings. "
    "Reply with STRICT JSON only: no markdown, no commentary, no code fences."
)

ANALYZER_USER = """Build the translation bible for this book.

Reply with STRICT JSON only, exactly this shape:
{{
  "characters": [
    {{"name": "", "translation": "", "gender": "", "speech_style": "",
      "aliases": [], "description": ""}}
  ],
  "terms": [{{"original": "", "translation": "", "notes": ""}}],
  "style": [""],
  "dialogue": [""],
  "chapter_summaries": [""]
}}

Rules:
- "name" and "original" keep the exact source spelling.
- "translation" is the fixed {target} rendering of that name or term.
- "terms" covers places, organisations, ranks, invented words and recurring
  objects that must be translated the same way throughout the book.
- "speech_style" describes how the character talks (formal, gruff, archaic,
  slangy), "gender" is m/f.
- "style" lists 3-7 rules for the narrative voice (tense, register, tone).
- "dialogue" lists rules for dialogue: dash or quotation marks, punctuation,
  how inner speech and emphasis are marked.
- Write "style" and "dialogue" rules in {target}.
- "chapter_summaries": one short entry per chapter below, in the same order.
- Do not invent names or terms that are absent from the excerpts.
- Unknown fields: empty string or empty list.

BOOK TITLE: {title}
AUTHOR: {author}

BOOK MATERIAL (chapter excerpts):
{material}
"""


def default_memory_path(document_path: str | Path, target_lang: str = "ru") -> Path:
    """Куда класть память книги: имя с форматом файла и языком перевода."""
    return PROJECT_ROOT / "data" / "memory" / f"{artifact_key(document_path, target_lang)}.yaml"


def memory_file(document_path: str | Path, target_lang: str = "ru") -> Path:
    """Файл памяти для чтения: новый ключ, иначе одно из прежних имён книги.

    Старых имён два — без языка (`book.yaml`, только для ru) и без формата
    (`book.ru.yaml`). Пересобранный всегда уходит под новый ключ, поэтому
    чужой файл остаётся нетронутым: чья это память, решает `load_book_memory`.
    """
    base = PROJECT_ROOT / "data" / "memory"
    keyed = default_memory_path(document_path, target_lang)
    if keyed.exists():
        return keyed
    stem = Path(document_path).stem
    legacy = base / f"{stem}.{target_lang}.yaml"
    if legacy.exists():
        return legacy
    if target_lang == "ru":
        legacy = base / f"{stem}.yaml"
        if legacy.exists():
            return legacy
    return keyed


def source_matches(recorded: str, document_path: str | Path) -> bool:
    """Записанное в артефакте имя книги — про этот файл, а не про одноимённый другой.

    Анализатор пишет в память имя книги без папки, поэтому сверяем имя; если там
    всё же путь — сверяем путь целиком. Пустая строка — память из версии до
    появления поля: считаем своей, иначе вся собранная память стала бы чужой.
    """
    if not recorded:
        return True
    book = Path(document_path)
    if "/" in recorded or "\\" in recorded:
        return same_file(recorded, book)
    return Path(recorded).name.casefold() == book.name.casefold()


def memory_belongs_to(memory: BookMemory | None, document_path: str | Path) -> bool:
    """Память собрана по этой книге, а не по файлу с таким же именем."""
    return memory is None or source_matches(memory.source, document_path)


def load_book_memory(
    path: str | Path,
    document_path: str | Path,
    progress=None,
    *,
    source_lang: str = "",
    target_lang: str = "",
) -> BookMemory | None:
    """Память книги: чужую (по файлу или языковой паре) не подмешиваем.

    Пара проверяется, только если она записана в файле: память прежних версий
    без полей source_lang/target_lang остаётся годной.
    """
    memory = load_memory(path)
    if memory is not None and not memory_belongs_to(memory, document_path):
        if progress:
            progress(
                f"  Внимание: память {Path(path).name} собрана по файлу "
                f"{Path(memory.source).name} — не подмешиваю"
            )
        return None
    if memory is not None and source_lang and memory.source_lang:
        mismatch = memory.source_lang.casefold() != source_lang.casefold() or (
            bool(target_lang)
            and bool(memory.target_lang)
            and memory.target_lang.casefold() != target_lang.casefold()
        )
        if mismatch:
            if progress:
                progress(
                    f"  Внимание: память {Path(path).name} собрана для пары "
                    f"{memory.source_lang}→{memory.target_lang} — запрошена "
                    f"{source_lang}→{target_lang}, не подмешиваю"
                )
            return None
    return memory


TRUNCATED_MARK = " …[truncated]"
SEPARATOR = "\n\n"


def build_material(
    chapters: list[Chapter],
    budget: int = MATERIAL_BUDGET,
    per_chapter_cap: int = PER_CHAPTER_CAP,
) -> str:
    """Выжимка книги для анализатора в пределах общего бюджета.

    Бюджет общий на книгу: глава берёт долю **остатка** на оставшиеся главы, а
    не «минимум 300» — при 200 главах минимум давал 60k символов вместо 48k.
    Длинный блок читается частично (начало + пометка), а не выбрасывается
    целиком: иначе глава, чей первый абзац длиннее лимита, состояла из одного
    маркера «[truncated]» и анализатор не видел в ней ничего.
    """
    remaining = budget
    blocks: list[str] = []
    for number, chapter in enumerate(chapters, 1):
        left = len(chapters) - number + 1
        header = f"## Chapter {number}: {chapter.title}\n"
        # Заголовок и стыковочный перенос тоже расходуют бюджет: без них общая
        # выжимка превышала бы договоренность с окном слота.
        overhead = len(header) + (len(SEPARATOR) if blocks else 0)
        cap = min(per_chapter_cap, max(1, (remaining - overhead) // left))
        excerpt = ""
        for text in chapter.texts():
            text = strip_tokens(text)
            if not text:
                continue
            separator = SEPARATOR if excerpt else ""
            room = cap - len(excerpt) - len(separator) - len(TRUNCATED_MARK)
            if room <= 0:
                break
            if len(text) <= room:
                excerpt += separator + text
                continue
            excerpt += separator + text[:room] + TRUNCATED_MARK
            break
        blocks.append(header + excerpt)
        remaining -= overhead + len(excerpt)
    return SEPARATOR.join(blocks)


def analyzer_output_budget(chapters: int) -> int:
    """Предел генерации ответа анализатора в токенах.

    Summary по главе — короткая фраза, поэтому ответ растёт с числом глав, а
    не с размером выжимки. Плоский резерв больше плана вызова не учитывает:
    `completion_budget` просил бы у 48k-выжимки 32k токенов ответа, и пара
    «промпт + ответ» гарантированно не влезала в окно слота — JSON резался
    по краю контекста.
    """
    return min(12_288, max(4_096, 64 * max(chapters, 1)))


def analyzer_num_ctx(material: str, chapters: int) -> int:
    """Окно слота для запроса анализатора: промпт + запас на ответ.

    Прежняя константа 16384 бралась с потолка: полной выжимке на 48k символов
    вместе с ответом она не влезала, а книге с `--budget 20000` доставалось
    вдвое больше окна, чем нужно. Оценка токенов занижена намеренно
    (`estimate_tokens`) — для предела это безопасная сторона.
    """
    return (
        estimate_tokens(ANALYZER_SYSTEM)
        + estimate_tokens(material)
        + PROMPT_SLACK_TOKENS
        + analyzer_output_budget(chapters)
    )


def analyze_book(
    chapters: list[Chapter],
    title: str,
    author: str,
    client: LlamaClient,
    target_lang: str = "ru",
    source_lang: str = "en",
    source: str = "",
    sha256: str = "",
    budget: int = MATERIAL_BUDGET,
) -> BookMemory:
    material = build_material(chapters, budget)
    target = lang_name(target_lang)
    system = ANALYZER_SYSTEM.format(target=target)
    user = ANALYZER_USER.format(
        target=target,
        title=title or "unknown",
        author=author or "unknown",
        material=material,
    )
    result = client.chat(
        system,
        user,
        json_format=True,
        max_tokens=analyzer_output_budget(len(chapters)),
    )
    data = parse_json(result.text)
    memory = memory_from_dict(data)
    if memory.is_empty():
        raise ValueError("Анализатор вернул пустую память: нет ни персонажей, ни терминов")
    memory.source = source
    memory.sha256 = sha256
    memory.model = client.model
    memory.source_lang = source_lang
    memory.target_lang = target_lang
    memory.created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return memory


def parse_json(raw: str) -> dict:
    text = (raw or "").strip()
    text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError(f"Анализатор вернул не JSON: {text[:200]!r}")
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"Анализатор вернул битый JSON: {exc}; начало: {text[:200]!r}") from exc
    if not isinstance(data, dict):
        raise ValueError("Анализатор вернул JSON не того типа: ожидался объект")
    return data
