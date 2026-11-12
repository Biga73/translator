from __future__ import annotations

import time
from dataclasses import dataclass, field

from ..config import Config
from ..documents.chunker import Segment, chunk_indices, format_chunk, parse_marked
from ..documents.epub import Chapter
from ..documents.inline import strip_tokens
from ..glossary.loader import Glossary
from ..llm import prompts
from ..llm.client import OllamaClient, OllamaError
from ..quality import qa
from ..quality.qa import Issue
from ..tm.store import TranslationMemory


@dataclass
class Stats:
    chapters: int = 0
    segments: int = 0
    cached: int = 0
    translated: int = 0
    pending: int = 0
    fallbacks: int = 0
    failed: int = 0
    seconds: float = 0.0
    prompt_tokens: int = 0
    eval_tokens: int = 0
    issues: list[Issue] = field(default_factory=list)

    @property
    def tokens_per_second(self) -> float:
        return self.eval_tokens / self.seconds if self.seconds > 0 else 0.0


def _split_targets(chapters: list[Chapter], targets: list[str]) -> list[list[str]]:
    result: list[list[str]] = []
    offset = 0
    for chapter in chapters:
        count = len(chapter.elements)
        result.append(list(targets[offset : offset + count]))
        offset += count
    if offset != len(targets):
        raise ValueError(f"Рассинхронизация сегментов: {offset} из {len(targets)}")
    return result


def translate_chapters(
    chapters: list[Chapter],
    cfg: Config,
    client: OllamaClient | None = None,
    tm: TranslationMemory | None = None,
    glossary: Glossary | None = None,
    limit_chapters: int | None = None,
    progress=print,
) -> tuple[Stats, list[list[str]]]:
    selected = chapters[:limit_chapters] if limit_chapters else chapters
    stats = Stats(chapters=len(selected))

    segments: list[Segment] = []
    for chapter_index, chapter in enumerate(selected):
        for block_index, text in enumerate(chapter.texts()):
            segments.append(
                Segment(chapter_index, block_index, text, template=chapter.templates[block_index])
            )
    stats.segments = len(segments)

    targets: list[str | None] = [None] * len(segments)
    pending: list[int] = []
    for index, segment in enumerate(segments):
        cached = tm.get(segment.text, cfg.source_lang, cfg.target_lang) if tm else None
        if cached:
            if segment.template is not None and not segment.template.is_valid(cached):
                cached = strip_tokens(cached)
            targets[index] = cached
            stats.cached += 1
        else:
            pending.append(index)

    stats.pending = len(pending)
    if client is None:
        return stats, _split_targets(selected, [t or "" for t in targets])

    system = prompts.system_prompt(cfg.source_lang, cfg.target_lang)
    chunks = chunk_indices(pending, segments, cfg.max_chars, cfg.max_blocks)

    for number, indices in enumerate(chunks, 1):
        marked = format_chunk(indices, segments)
        glossary_text = glossary.prompt_block(marked) if glossary else ""
        parsed: list[str] | None = None
        chunk_started = time.perf_counter()
        try:
            result = client.chat(system, prompts.chunk_user_prompt(marked, cfg.target_lang, glossary_text))
            stats.seconds += result.seconds
            stats.prompt_tokens += result.prompt_tokens
            stats.eval_tokens += result.eval_tokens
            parsed = parse_marked(result.text, len(indices))
        except OllamaError as exc:
            first = segments[indices[0]]
            stats.issues.append(Issue(first.chapter, first.block, f"ошибка модели: {exc}"))

        if parsed is None:
            stats.fallbacks += len(indices)
            parsed = []
            for index in indices:
                segment = segments[index]
                try:
                    single = client.chat(
                        system,
                        prompts.single_user_prompt(segment.text, cfg.target_lang, glossary_text),
                    )
                    stats.seconds += single.seconds
                    stats.prompt_tokens += single.prompt_tokens
                    stats.eval_tokens += single.eval_tokens
                    parsed.append(single.text.strip())
                except OllamaError as exc:
                    parsed.append(segment.text)
                    stats.failed += 1
                    stats.issues.append(Issue(segment.chapter, segment.block, f"нет перевода: {exc}"))

        for index, translation in zip(indices, parsed):
            segment = segments[index]
            if segment.template is not None and not segment.template.is_valid(translation):
                stats.issues.append(
                    Issue(segment.chapter, segment.block, "inline-разметка не сохранена")
                )
                translation = strip_tokens(translation)
            targets[index] = translation
            stats.translated += 1
            if tm:
                tm.put(segments[index].text, translation, cfg.source_lang, cfg.target_lang)

        if progress:
            elapsed = time.perf_counter() - chunk_started
            progress(
                f"  чанк {number}/{len(chunks)}: {len(indices)} блоков, {elapsed:.1f} c"
            )

    if tm:
        tm.commit()
    final_targets = [target if target is not None else "" for target in targets]
    stats.issues.extend(qa.check(segments, final_targets))
    return stats, _split_targets(selected, final_targets)
