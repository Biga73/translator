from __future__ import annotations

LANG_NAMES = {
    "en": "English",
    "ru": "Russian",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
    "it": "Italian",
    "uk": "Ukrainian",
}


LANG_ALIASES = {
    "ua": "uk",
    "ukr": "uk",
    "eng": "en",
    "rus": "ru",
}


def normalize_lang(code: str) -> str:
    code = (code or "").strip().lower()
    return LANG_ALIASES.get(code, code)


def ensure_lang(code: str, field: str = "язык") -> str:
    code = normalize_lang(code)
    if code not in LANG_NAMES:
        raise ValueError(
            f"Неизвестный {field}: {code!r}. Доступны: {', '.join(sorted(LANG_NAMES))}"
        )
    return code


def lang_name(code: str) -> str:
    return LANG_NAMES.get(normalize_lang(code), code)


def system_prompt(source_lang: str, target_lang: str) -> str:
    return (
        f"You are a professional literary translator working from {lang_name(source_lang)} "
        f"into {lang_name(target_lang)}.\n"
        "Translate faithfully and naturally, preserving the author's tone.\n"
        "Rules:\n"
        "- Translate, do not reply: a block answering a question in the previous block\n"
        "  is still text to render, not a question to answer.\n"
        "- Never add, omit, merge, split, explain or summarize content.\n"
        "- Preserve names, numbers, dates, units and punctuation.\n"
        "- Keep the block structure: one translated block per source block.\n"
        "- Preserve inline markers such as ⟦1⟧ and ⟦/1⟧ exactly: never translate,\n"
        "  delete, duplicate or reorder them, and keep the text inside the same pair.\n"
        "- Output only translations, without notes, preambles or commentary."
    )


# Память книги и глоссарий подставляются до нумерованного текста, и TranslateGemma
# отвечал на такой запрос копией самой подсказки («ПАМЯТЬ КНИГИ … - Mazelle →
# Мазель») раньше первого маркера. Преамбула длиннее MAX_LEAD_CHARS, чанк не
# разбирался и уходил на добивку по одному блоку: на книге с собранной памятью
# 34 чанка из 42 и ~6 запросов вместо одного. Эта строка убирает копирование
# (проверка на живой модели: 6 чанков из 6 начинаются с [[1]]), поэтому
# парсер остаётся строгим и сдвинутую нумерацию по-прежнему ловит отказ.
NO_ECHO = "Start your reply with [[1]]: do not restate the reference block above."
NO_ECHO_SINGLE = "Output only the translation: do not restate the reference block above."


def chunk_user_prompt(marked_text: str, target_lang: str, context: str = "") -> str:
    parts = [
        f"Translate the numbered blocks below into {lang_name(target_lang)}.",
        "Keep every marker exactly as written, in order: [[1]], [[2]], ...",
    ]
    if context:
        parts.append(context)
        parts.append(NO_ECHO)
    parts.append("")
    parts.append(marked_text)
    return "\n".join(parts)


def single_user_prompt(text: str, target_lang: str, context: str = "") -> str:
    parts = [f"Translate the following text into {lang_name(target_lang)}."]
    if context:
        parts.append(context)
    if "⟦" in text:
        # Fallback идёт по одному блоку и без этой строки: модель держит маркеры,
        # только если ей напомнить в самом запросе.
        parts.append(
            "Keep every inline marker such as ⟦1⟧ and ⟦/1⟧ exactly as written, in order."
        )
    parts.append(NO_ECHO_SINGLE if context else "Output only the translation.")
    parts.append("")
    parts.append(text)
    return "\n".join(parts)
