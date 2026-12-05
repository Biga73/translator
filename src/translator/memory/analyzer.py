from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

from ..config import PROJECT_ROOT
from ..documents.epub import Chapter
from ..documents.inline import strip_tokens
from ..llm.client import OllamaClient
from ..llm.prompts import lang_name
from .book import BookMemory, memory_from_dict

MATERIAL_BUDGET = 48_000
PER_CHAPTER_CAP = 1_600
MEMORY_NUM_CTX = 16_384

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
    base = PROJECT_ROOT / "data" / "memory"
    stem = Path(document_path).stem
    if target_lang == "ru":
        # Память старых en-ru книг лежит без языка в имени: не теряем её.
        legacy = base / f"{stem}.yaml"
        if legacy.exists():
            return legacy
    return base / f"{stem}.{target_lang}.yaml"


def file_sha256(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def build_material(
    chapters: list[Chapter],
    budget: int = MATERIAL_BUDGET,
    per_chapter_cap: int = PER_CHAPTER_CAP,
) -> str:
    count = max(len(chapters), 1)
    cap = min(per_chapter_cap, max(300, budget // count))
    blocks: list[str] = []
    for number, chapter in enumerate(chapters, 1):
        excerpt = ""
        for text in chapter.texts():
            text = strip_tokens(text)
            if len(excerpt) + len(text) + 2 > cap:
                excerpt += " …[truncated]"
                break
            excerpt += ("\n\n" if excerpt else "") + text
        blocks.append(f"## Chapter {number}: {chapter.title}\n{excerpt}")
    return "\n\n".join(blocks)


def analyze_book(
    chapters: list[Chapter],
    title: str,
    author: str,
    client: OllamaClient,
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
    result = client.chat(system, user, json_format=True)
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
