from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from ..llm.client import LlamaClient, LlamaError
from ..llm.prompts import lang_name
from .book import BookMemory, Character, Term, string_list
from .index import Candidate

GLOSSARY_NUM_CTX = 8192
BATCH_SIZE = 40
MAX_DEPTH = 5
CONTEXT_CHARS = 220

SYSTEM = (
    "You are a literary editor building a translation glossary for one book. "
    "You receive automatically mined candidates: names, places, organisations, "
    "acronyms and recurring lowercase terms. Decide which ones must be rendered "
    "consistently and give their fixed {target} rendering. "
    "Reply with STRICT JSON only: no markdown, no commentary, no code fences."
)

USER = """Classify every candidate below for the translation glossary.

Reply with STRICT JSON only, exactly this shape:
{{"entries": [
  {{"original": "", "kind": "", "translation": "", "gender": "", "aliases": [], "note": ""}}
]}}

Rules:
- "original" repeats the candidate exactly as given; never invent new candidates.
- "kind" is one of: "character", "place", "organization", "term", "skip".
- "character" — people, including nicknames and titles used as names.
- "place" — settlements, countries, regions, buildings, streets.
- "organization" — agencies, companies, institutes, units, parties.
- "term" — ranks, technologies, objects, scientific concepts, invented words.
- "skip" — ordinary vocabulary, part/chapter titles, the author's name,
  sentence fragments, incomplete phrases, and anything that does not need
  a fixed rendering.
- "translation" — the fixed {target} rendering used every time. Empty for "skip".
- "gender" — "m" or "f" for characters when the context makes it clear, else "".
- "aliases" — other spellings or short forms of the same entity found in the book.
- "note" — at most 12 words in {target}; optional.
- Return one entry per candidate, in the same order.

BOOK: {title} — {author}

CANDIDATES (original | kind | frequency | context):
{items}
"""

KINDS = {"character", "place", "organization", "term", "skip"}
KIND_MAP = {
    "person": "character",
    "people": "character",
    "name": "character",
    "human": "character",
    "location": "place",
    "city": "place",
    "country": "place",
    "organisation": "organization",
    "org": "organization",
    "agency": "organization",
    "group": "organization",
    "concept": "term",
    "object": "term",
    "technology": "term",
    "acronym": "term",
    "title": "term",
    "none": "skip",
    "ignore": "skip",
    "other": "skip",
}


@dataclass
class GlossaryResult:
    memory: BookMemory
    kept: int = 0
    skipped: int = 0
    failed: list[str] = field(default_factory=list)
    unanswered: list[str] = field(default_factory=list)
    batches: int = 0
    seconds: float = 0.0


def build_glossary(
    candidates: list[Candidate],
    client: LlamaClient,
    target_lang: str = "ru",
    source_lang: str = "en",
    title: str = "",
    author: str = "",
    source: str = "",
    sha256: str = "",
    model: str = "",
    batch_size: int = BATCH_SIZE,
    checkpoint: Path | None = None,
    resume: bool = True,
    limit: int | None = None,
    log=print,
) -> GlossaryResult:
    target = lang_name(target_lang)
    system = SYSTEM.format(target=target)
    selected = candidates[:limit] if limit else candidates

    done: dict[str, dict] = {}
    failed: list[str] = []
    if resume and checkpoint and checkpoint.exists():
        state = _read_checkpoint(checkpoint)
        if state and state.get("sha256") == sha256:
            effective_model = model or client.model
            same_run = (
                (state.get("model") or "") == effective_model
                and (state.get("source_lang") or "") == (source_lang or "")
                and (state.get("target_lang") or "") == (target_lang or "")
            )
            if same_run:
                done = dict(state.get("entries") or {})
                failed = list(state.get("failed") or [])
                log(f"Контрольная точка: уже обработано {len(done)}, ошибок {len(failed)}")
            else:
                # Записи прежнего прогона под новым именем модели врали бы
                # происхождение: классификация начинается заново. Ручные правки
                # это не задевает — они сливаются из файла памяти отдельно.
                log("Контрольная точка от другого прогона (модель или пара языков) — начинаю заново")

    pending = [candidate for candidate in selected if _key(candidate.text) not in done]
    batches = 0
    started = time.perf_counter()

    for start in range(0, len(pending), batch_size):
        batch = pending[start : start + batch_size]
        batches += 1
        batch_started = time.perf_counter()
        entries, batch_failed = _classify(batch, client, system, target, title, author)
        done.update(entries)
        failed.extend(batch_failed)
        kept = sum(1 for entry in entries.values() if entry.get("kind") != "skip")
        log(
            f"Батч {batches}/{(len(pending) + batch_size - 1) // batch_size}: "
            f"{len(batch)} кандидатов, в глоссарий {kept}, "
            f"пропущено {len(entries) - kept}, ошибок {len(batch_failed)}, "
            f"{time.perf_counter() - batch_started:.0f} c"
        )
        if checkpoint:
            _write_checkpoint(
                checkpoint,
                sha256,
                model or client.model,
                source_lang,
                target_lang,
                done,
                failed,
            )

    elapsed = time.perf_counter() - started
    memory = _to_memory(done, selected, target_lang, source_lang, source, sha256, model or client.model)
    kept = len(memory.characters) + len(memory.terms)
    unanswered = [candidate.text for candidate in selected if _key(candidate.text) not in done]
    return GlossaryResult(
        memory=memory,
        kept=kept,
        skipped=sum(1 for entry in done.values() if entry.get("kind") == "skip"),
        failed=failed,
        unanswered=unanswered,
        batches=batches,
        seconds=elapsed,
    )


def _classify(
    batch: list[Candidate],
    client: LlamaClient,
    system: str,
    target: str,
    title: str,
    author: str,
    depth: int = 0,
) -> tuple[dict[str, dict], list[str]]:
    try:
        user = _user_prompt(batch, target, title, author)
        raw = client.chat(system, user, json_format=True).text
        return _validate(_parse(raw), batch), []
    except (ValueError, LlamaError) as exc:
        # Обрыв ответа по лимиту генерации — тот же «батч не разобран»: дробим.
        # Ошибка сервера проходит тем же путём, потому умирает как список failed,
        # а не как весь прогон.
        if not batch:
            return {}, []
        if len(batch) == 1 or depth >= MAX_DEPTH:
            return {}, [f"{batch[0].text}: {exc}"]
        middle = len(batch) // 2
        left, left_failed = _classify(batch[:middle], client, system, target, title, author, depth + 1)
        right, right_failed = _classify(batch[middle:], client, system, target, title, author, depth + 1)
        return {**left, **right}, left_failed + right_failed


def _user_prompt(batch: list[Candidate], target: str, title: str, author: str) -> str:
    items = []
    for number, candidate in enumerate(batch, 1):
        context = candidate.contexts[0] if candidate.contexts else ""
        context = " ".join(context.split())[:CONTEXT_CHARS]
        items.append(
            f"{number}. {candidate.text} | {candidate.kind} | {candidate.count} | {context}"
        )
    return USER.format(
        target=target,
        title=title or "unknown",
        author=author or "unknown",
        items="\n".join(items),
    )


def _parse(raw: str) -> dict:
    text = (raw or "").strip()
    text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError(f"не JSON: {text[:120]!r}")
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"битый JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("JSON не объект")
    return data


def _validate(data: dict, batch: list[Candidate]) -> dict[str, dict]:
    entries = data.get("entries")
    if not isinstance(entries, list):
        raise ValueError("в JSON нет списка entries")

    allowed = {_key(candidate.text): candidate for candidate in batch}
    result: dict[str, dict] = {}
    for item in entries:
        if not isinstance(item, dict):
            continue
        original = str(item.get("original") or "").strip()
        candidate = allowed.get(_key(original))
        if candidate is None:
            continue

        kind = str(item.get("kind") or "").strip().casefold()
        kind = kind if kind in KINDS else KIND_MAP.get(kind, "")
        translation = str(item.get("translation") or "").strip()
        if kind not in KINDS:
            kind = "term" if translation else "skip"
        if kind != "skip" and not translation:
            kind = "skip"

        gender = str(item.get("gender") or "").strip().casefold()
        aliases = [
            alias for alias in string_list(item.get("aliases")) if _key(alias) != _key(candidate.text)
        ]
        result[_key(candidate.text)] = {
            "original": candidate.text,
            "kind": kind,
            "translation": translation,
            "gender": gender if gender in {"m", "f"} else "",
            "aliases": list(dict.fromkeys(aliases)),
            "note": str(item.get("note") or "").strip()[:160],
            "count": candidate.count,
        }

    if not result:
        raise ValueError("модель не вернула ни одной записи из списка")
    return result


def _to_memory(
    entries: dict[str, dict],
    selected: list[Candidate],
    target_lang: str,
    source_lang: str,
    source: str,
    sha256: str,
    model: str,
) -> BookMemory:
    characters: list[Character] = []
    terms: list[Term] = []
    order = {_key(candidate.text): index for index, candidate in enumerate(selected)}
    for key, entry in sorted(entries.items(), key=lambda item: order.get(item[0], 10**9)):
        kind = entry.get("kind") or "skip"
        if kind == "skip":
            continue
        if kind == "character":
            characters.append(
                Character(
                    name=entry["original"],
                    translation=entry["translation"],
                    gender=entry.get("gender") or "",
                    aliases=entry.get("aliases") or [],
                    description=entry.get("note") or "",
                    count=int(entry.get("count") or 0),
                )
            )
        else:
            terms.append(
                Term(
                    original=entry["original"],
                    translation=entry["translation"],
                    kind=kind,
                    notes=entry.get("note") or "",
                    count=int(entry.get("count") or 0),
                )
            )
    return BookMemory(
        source=source,
        sha256=sha256,
        model=model,
        source_lang=source_lang,
        target_lang=target_lang,
        created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        characters=characters,
        terms=terms,
        style=[],
        dialogue=[],
        chapter_summaries=[],
    )


def _key(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip()).casefold().rstrip("’'")


def _read_checkpoint(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _write_checkpoint(
    path: Path,
    sha256: str,
    model: str,
    source_lang: str,
    target_lang: str,
    entries: dict[str, dict],
    failed: list[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "sha256": sha256,
        "model": model,
        "source_lang": source_lang,
        "target_lang": target_lang,
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "entries": entries,
        "failed": failed,
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)
