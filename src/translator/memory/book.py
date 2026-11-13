from __future__ import annotations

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
    created_at: str = ""
    characters: list[Character] = field(default_factory=list)
    terms: list[Term] = field(default_factory=list)
    style: list[str] = field(default_factory=list)
    dialogue: list[str] = field(default_factory=list)
    chapter_summaries: list[str] = field(default_factory=list)

    def is_empty(self) -> bool:
        return not (self.characters or self.terms or self.style or self.dialogue)

    def prompt_block(self, text: str, max_chars: int = 2000) -> str:
        lines = ["BOOK MEMORY (must be followed exactly):"]

        terms = [term for term in self.terms if _mentioned(term.original, text)]
        if terms:
            lines.append("Terms:")
            lines.extend(
                f"- {term.original} → {term.translation}" + (f" ({term.notes})" if term.notes else "")
                for term in terms
            )

        characters = [character for character in self.characters if _character_mentioned(character, text)]
        if characters:
            lines.append("Characters:")
            for character in characters:
                details = [part for part in (character.gender, character.speech) if part]
                line = f"- {character.name}"
                if character.aliases:
                    line += f" [aliases: {', '.join(character.aliases)}]"
                if character.translation:
                    line += f" → {character.translation}"
                if details:
                    line += f" ({'; '.join(details)})"
                lines.append(line)

        if self.style:
            lines.append("Style: " + "; ".join(self.style))
        if self.dialogue:
            lines.append("Dialogue: " + "; ".join(self.dialogue))

        block = "\n".join(lines)
        if len(lines) == 1:
            return ""
        if len(block) > max_chars:
            block = block[:max_chars] + "\n…[truncated]"
        return block

    def to_dict(self) -> dict:
        return asdict(self)


def _as_int(value) -> int:
    try:
        return max(int(value), 0)
    except (TypeError, ValueError):
        return 0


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
                aliases=[str(alias).strip() for alias in item.get("aliases") or [] if str(alias).strip()],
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
        return [str(value).strip() for value in data.get(key) or [] if str(value).strip()]

    return BookMemory(
        source=str(data.get("source") or ""),
        sha256=str(data.get("sha256") or ""),
        model=str(data.get("model") or ""),
        created_at=str(data.get("created_at") or ""),
        characters=characters,
        terms=terms,
        style=strings("style"),
        dialogue=strings("dialogue"),
        chapter_summaries=strings("chapter_summaries"),
    )


def load_memory(path: str | Path) -> BookMemory | None:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: ожидался YAML-словарь")
    memory = memory_from_dict(data)
    return None if memory.is_empty() else memory


def save_memory(memory: BookMemory, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# Book Memory: имена, термины и стиль книги.\n"
        "# Файл читается при переводе; правьте translation и добавляйте записи руками.\n"
    )
    body = yaml.safe_dump(memory.to_dict(), allow_unicode=True, sort_keys=False)
    path.write_text(header + body, encoding="utf-8")
    return path
