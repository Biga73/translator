from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml


@dataclass
class Character:
    name: str
    translation: str = ""
    gender: str = ""
    speech: str = ""
    aliases: list[str] = field(default_factory=list)
    description: str = ""
    count: int = 0


@dataclass
class Term:
    original: str
    translation: str = ""
    notes: str = ""
    kind: str = ""
    count: int = 0


@dataclass
class BookMemory:
    """Память книги: имена, термины, стиль. Файл правится руками.

    В промпт попадают только записи, встречающиеся в текущем чанке: полный
    список на 8k контекста не влезает и размывает инструкции.
    """

    source: str = ""
    sha256: str = ""
    model: str = ""
    source_lang: str = ""
    target_lang: str = ""
    created_at: str = ""
    characters: list[Character] = field(default_factory=list)
    terms: list[Term] = field(default_factory=list)
    style: list[str] = field(default_factory=list)
    dialogue: list[str] = field(default_factory=list)
    chapter_summaries: list[str] = field(default_factory=list)

    def is_empty(self) -> bool:
        return not (self.characters or self.terms or self.style or self.dialogue)

    def prompt_block(self, text: str, max_chars: int = 2000) -> str:
        terms = [term for term in self.terms if _mentioned(term.original, text)]
        characters = [character for character in self.characters if _character_mentioned(character, text)]
        if not (terms or characters or self.style or self.dialogue):
            return ""

        header = "BOOK MEMORY (must be followed exactly):"
        lines = [header]
        budget = max_chars - len(header) - 1
        truncated = False

        def add_section(title: str, entries: list[str]) -> None:
            nonlocal budget, truncated
            if not entries:
                return
            kept = []
            for line in ([title, *entries] if title else entries):
                cost = len(line) + 1
                if cost > budget:
                    truncated = True
                    break
                kept.append(line)
                budget -= cost
            if len(kept) > (1 if title else 0):
                lines.extend(kept)

        # Стиль и диалог идут первыми: это короткие общие правила, которые
        # чаще всего терялись при обрезке длинных списков терминов.
        add_section("", [f"Style: {'; '.join(self.style)}"] if self.style else [])
        add_section("", [f"Dialogue: {'; '.join(self.dialogue)}"] if self.dialogue else [])
        add_section(
            "Terms:",
            [
                f"- {term.original} → {term.translation}" + (f" ({term.notes})" if term.notes else "")
                for term in terms
            ],
        )
        character_lines = []
        for character in characters:
            details = [part for part in (character.gender, character.speech) if part]
            line = f"- {character.name}"
            if character.aliases:
                line += f" [aliases: {', '.join(character.aliases)}]"
            if character.translation:
                line += f" → {character.translation}"
            if details:
                line += f" ({'; '.join(details)})"
            character_lines.append(line)
        add_section("Characters:", character_lines)

        if len(lines) == 1:
            return ""
        block = "\n".join(lines)
        if truncated:
            block += "\n…[truncated]"
        return block

    def to_dict(self) -> dict:
        return asdict(self)


def _as_int(value) -> int:
    try:
        return max(int(value), 0)
    except (TypeError, ValueError):
        return 0


def string_list(value: object) -> list[str]:
    """Строки из значения любого типа: строка — один элемент, в списке — только
    строки, остальное — мусор.

    aliases: 42 ронял загрузку памяти TypeError'ом, а строка "ABC"
    разворачивалась в буквы A/B/C — и то и то мусорная форма поля.
    """
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if not isinstance(value, list):
        return []
    return [item.strip() for item in value if isinstance(item, str) and item.strip()]


def _mentioned(term: str, text: str) -> bool:
    if not term:
        return False
    return re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text, re.IGNORECASE) is not None


def _character_mentioned(character: Character, text: str) -> bool:
    names = [character.name, *character.aliases]
    return any(_mentioned(name, text) for name in names if name)


def memory_from_dict(data: dict) -> BookMemory:
    characters = []
    for item in data.get("characters") or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        characters.append(
            Character(
                name=name,
                translation=str(item.get("translation") or "").strip(),
                gender=str(item.get("gender") or "").strip(),
                speech=str(item.get("speech_style") or item.get("speech") or "").strip(),
                aliases=string_list(item.get("aliases")),
                description=str(item.get("description") or "").strip(),
                count=_as_int(item.get("count")),
            )
        )

    terms = []
    for item in data.get("terms") or []:
        if not isinstance(item, dict):
            continue
        original = str(item.get("original") or "").strip()
        if not original:
            continue
        terms.append(
            Term(
                original=original,
                translation=str(item.get("translation") or "").strip(),
                notes=str(item.get("notes") or "").strip(),
                kind=str(item.get("kind") or "").strip(),
                count=_as_int(item.get("count")),
            )
        )

    def strings(key: str) -> list[str]:
        return string_list(data.get(key))

    return BookMemory(
        source=str(data.get("source") or ""),
        sha256=str(data.get("sha256") or ""),
        model=str(data.get("model") or ""),
        source_lang=str(data.get("source_lang") or ""),
        target_lang=str(data.get("target_lang") or ""),
        created_at=str(data.get("created_at") or ""),
        characters=characters,
        terms=terms,
        style=strings("style"),
        dialogue=strings("dialogue"),
        chapter_summaries=strings("chapter_summaries"),
    )


def _union_strings(primary: list[str], secondary: list[str]) -> list[str]:
    result: list[str] = []
    known: set[str] = set()
    for item in [*primary, *secondary]:
        key = item.casefold()
        if key not in known:
            result.append(item)
            known.add(key)
    return result


def merge_memory(existing: BookMemory, fresh: BookMemory) -> BookMemory:
    """Свежий анализ книги с сохранением ручных правок из прошлого файла."""
    merged = BookMemory(
        source=fresh.source or existing.source,
        sha256=fresh.sha256 or existing.sha256,
        model=fresh.model or existing.model,
        source_lang=fresh.source_lang or existing.source_lang,
        target_lang=fresh.target_lang or existing.target_lang,
        created_at=fresh.created_at or existing.created_at,
        style=_union_strings(existing.style, fresh.style),
        dialogue=_union_strings(existing.dialogue, fresh.dialogue),
        chapter_summaries=fresh.chapter_summaries or existing.chapter_summaries,
    )

    old_characters = {character.name.casefold(): character for character in existing.characters}
    seen: set[str] = set()
    for character in fresh.characters:
        key = character.name.casefold()
        seen.add(key)
        old = old_characters.get(key)
        if old is None:
            merged.characters.append(character)
            continue
        merged.characters.append(
            Character(
                name=old.name,
                translation=old.translation or character.translation,
                gender=old.gender or character.gender,
                speech=old.speech or character.speech,
                aliases=_union_strings(old.aliases, character.aliases),
                description=old.description or character.description,
                count=character.count or old.count,
            )
        )
    merged.characters.extend(
        character for character in existing.characters if character.name.casefold() not in seen
    )

    old_terms = {term.original.casefold(): term for term in existing.terms}
    seen = set()
    for term in fresh.terms:
        key = term.original.casefold()
        seen.add(key)
        old = old_terms.get(key)
        if old is None:
            merged.terms.append(term)
            continue
        merged.terms.append(
            Term(
                original=old.original,
                translation=old.translation or term.translation,
                notes=old.notes or term.notes,
                kind=old.kind or term.kind,
                count=term.count or old.count,
            )
        )
    merged.terms.extend(term for term in existing.terms if term.original.casefold() not in seen)
    return merged


def load_memory(path: str | Path) -> BookMemory | None:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: ожидался YAML-словарь")
    memory = memory_from_dict(data)
    return None if memory.is_empty() else memory


def save_memory(memory: BookMemory, path: str | Path) -> Path:
    """Память пишется целиком: оборванная запись не съедает ручные правки.

    Файл правят руками, поэтому `write_text` на месте опасен: кончилось место на
    диске или процесс убит посреди записи — и вместо собранной памяти лежит
    усечённый YAML, который `load_memory` уже не примет. Пишем временный файл
    рядом, перечитываем его и публикуем одним `os.replace`.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# Book Memory: имена, термины и стиль книги.\n"
        "# Файл читается при переводе; правьте translation и добавляйте записи руками.\n"
    )
    payload = memory.to_dict()
    body = yaml.safe_dump(payload, allow_unicode=True, sort_keys=False)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write(header + body)
            handle.flush()
            os.fsync(handle.fileno())
        written = yaml.safe_load(temporary.read_text(encoding="utf-8"))
        if written != payload:
            raise ValueError(f"{path}: записанная память не совпала с собранной")
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return path
