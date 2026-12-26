from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field

from ..config import Config
from ..documents.chunker import Segment, chunk_indices, format_chunk, parse_marked
from ..documents.epub import Chapter
from ..documents.inline import MALFORMED_CLOSING, normalize_tokens, strip_tokens
from ..glossary.loader import Glossary
from ..llm import prompts
from ..llm.client import ChatResult, LlamaClient, LlamaError
from ..memory.book import BookMemory
from ..quality import qa
from ..quality.qa import Issue
from ..tm.store import TranslationMemory
from ..verbatim import same_translation
from .validate import translation_problem


@dataclass
class Stats:
    chapters: int = 0
    segments: int = 0
    cached: int = 0
    translated: int = 0
    verbatim: int = 0
    pending: int = 0
    fallbacks: int = 0
    failed: int = 0
    # Повтор из-за потерянных маркеров inline-разметки и сколько блоков после
    # повтора вернулись с маркерами.
    inline_retried: int = 0
    inline_kept: int = 0
    # `seconds` — реальные часы этапа чанков: по нему студия планируют ночной прогон.
    # `llm_seconds` — сумма длительностей запросов; при parallel > 1 они перекрываются,
    # поэтому llm_seconds больше, чем seconds, ровно во столько раз, сколько слотов.
    seconds: float = 0.0
    llm_seconds: float = 0.0
    prompt_tokens: int = 0
    eval_tokens: int = 0
    cancelled: bool = False
    issues: list[Issue] = field(default_factory=list)

    @property
    def tokens_per_second(self) -> float:
        return self.eval_tokens / self.seconds if self.seconds > 0 else 0.0

    def as_dict(self) -> dict:
        """Формат журнала прогона. Один на CLI и студию: две копии разъезжаются
        молча, и по журналу нельзя сказать, чем отличались прогоны."""
        return {
            "chapters": self.chapters,
            "segments": self.segments,
            "cached": self.cached,
            "translated": self.translated,
            "verbatim": self.verbatim,
            "pending": self.pending,
            "fallbacks": self.fallbacks,
            "inline_retried": self.inline_retried,
            "inline_kept": self.inline_kept,
            "failed": self.failed,
            "seconds": round(self.seconds, 1),
            # Wall time и сумма запросов расходятся ровно во число слотов; без
            # второго поля нельзя сказать, был ли упор в GPU или в нити.
            "llm_seconds": round(self.llm_seconds, 1),
            "tokens_per_second": round(self.tokens_per_second, 1),
            "prompt_tokens": self.prompt_tokens,
            "eval_tokens": self.eval_tokens,
            "issues": len(self.issues),
            "cancelled": self.cancelled,
        }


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


def _add_issue(
    stats: Stats,
    on_issue: Callable[[Issue], None] | None,
    issue: Issue,
) -> None:
    stats.issues.append(issue)
    if on_issue:
        on_issue(issue)


def translate_chapters(
    chapters: list[Chapter],
    cfg: Config,
    client: LlamaClient | None = None,
    tm: TranslationMemory | None = None,
    glossary: Glossary | None = None,
    memory: BookMemory | None = None,
    limit_chapters: int | None = None,
    progress=print,
    on_issue: Callable[[Issue], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
    on_progress: Callable[[int, int, int, int], None] | None = None,
) -> tuple[Stats, list[list[str]]]:
    selected = chapters[:limit_chapters] if limit_chapters else chapters
    stats = Stats(chapters=len(selected))
    keep = tuple(glossary.keep) if glossary else ()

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
            normalized = normalize_tokens(cached)
            if segment.template is not None and not segment.template.is_valid(normalized):
                # Битый маркер в TM — не «почти готовый» перевод: лучше
                # запросить блок заново, иначе огрызок `/1]]` останется в книге.
                if MALFORMED_CLOSING.search(cached):
                    pending.append(index)
                    continue
                cached = strip_tokens(normalized)
            else:
                cached = normalized
            targets[index] = cached
            stats.cached += 1
        else:
            pending.append(index)

    stats.pending = len(pending)
    if client is None:
        return stats, _split_targets(selected, [t or "" for t in targets])

    system = prompts.system_prompt(cfg.source_lang, cfg.target_lang)
    chunks = chunk_indices(pending, segments, cfg.max_chars, cfg.max_blocks)
    if on_progress:
        on_progress(stats.cached, stats.segments, 0, len(chunks))

    workers = max(1, cfg.parallel)

    def ask_chunk(indices: list[int]) -> tuple[str, str, ChatResult | LlamaError]:
        """Только запрос к модели: SQLite и статистика живут в главной нити."""
        marked = format_chunk(indices, segments)
        plain = strip_tokens(marked)
        context = "\n\n".join(
            block
            for block in (
                memory.prompt_block(plain) if memory else "",
                glossary.prompt_block(plain) if glossary else "",
            )
            if block
        )
        try:
            return marked, context, client.chat(
                system, prompts.chunk_user_prompt(marked, cfg.target_lang, context)
            )
        except LlamaError as exc:
            return marked, context, exc

    # Разбор ответа и запись в TM остаются в главной нити: sqlite3-соединение
    # создано без check_same_thread=False, а `targets[index]` позволяет принимать
    # ответы в любом порядке. Fallback по одному сегменту тоже отсюда — он редкий.
    def retry_inline(segment: Segment, context: str) -> str | None:
        """Один повтор блока, у которого модель выбросила маркеры ⟦n⟧.

        Просьба в отдельном запросе работает там, где чанк из двадцати блоков —
        нет: блок маленький, напоминание про маркеры в самом запросе, и шанс
        получить форматирование обратно выше, чем на правке после аудита.
        """
        if should_stop is not None and should_stop():
            return None
        try:
            again = client.chat(
                system, prompts.single_user_prompt(segment.text, cfg.target_lang, context)
            )
        except LlamaError:
            return None
        stats.llm_seconds += again.seconds
        stats.prompt_tokens += again.prompt_tokens
        stats.eval_tokens += again.eval_tokens
        stats.inline_retried += 1
        text = normalize_tokens(again.text.strip())
        if segment.template is not None and segment.template.is_valid(text):
            stats.inline_kept += 1
            return text
        return None

    def apply_chunk(
        indices: list[int], context: str, outcome: ChatResult | LlamaError, started: float
    ) -> None:
        parsed: list[str] | None = None
        if isinstance(outcome, LlamaError):
            first = segments[indices[0]]
            _add_issue(
                stats,
                on_issue,
                Issue(first.chapter, first.block, f"ошибка модели: {outcome}"),
            )
        else:
            stats.llm_seconds += outcome.seconds
            stats.prompt_tokens += outcome.prompt_tokens
            stats.eval_tokens += outcome.eval_tokens
            parsed = parse_marked(outcome.text, len(indices))

        fallback_failed: set[int] = set()
        if parsed is None:
            stats.fallbacks += len(indices)
            parsed = []
            for index in indices:
                segment = segments[index]
                try:
                    single = client.chat(
                        system,
                        prompts.single_user_prompt(segment.text, cfg.target_lang, context),
                    )
                    stats.llm_seconds += single.seconds
                    stats.prompt_tokens += single.prompt_tokens
                    stats.eval_tokens += single.eval_tokens
                    parsed.append(single.text.strip())
                except LlamaError as exc:
                    parsed.append(segment.text)
                    fallback_failed.add(index)
                    stats.failed += 1
                    _add_issue(
                        stats,
                        on_issue,
                        Issue(segment.chapter, segment.block, f"нет перевода: {exc}"),
                    )

        for index, translation in zip(indices, parsed):
            segment = segments[index]
            if index in fallback_failed:
                # Ответа нет: исходник остаётся в EPUB, чтобы не потерять абзац,
                # но в TM он не попадает — иначе повторный запуск навсегда
                # закэширует английский текст как готовый перевод.
                targets[index] = segment.text
                continue
            if segment.template is not None and not segment.template.is_valid(translation):
                retried = retry_inline(segment, context)
                if retried is None:
                    _add_issue(
                        stats,
                        on_issue,
                        Issue(segment.chapter, segment.block, "inline-разметка не сохранена"),
                    )
                    translation = strip_tokens(translation)
                else:
                    translation = retried
            else:
                translation = normalize_tokens(translation)
            problem = translation_problem(
                segment.text,
                translation,
                keep=keep,
                target_lang=cfg.target_lang,
            )
            if problem:
                targets[index] = segment.text
                stats.failed += 1
                _add_issue(stats, on_issue, Issue(segment.chapter, segment.block, problem))
                continue
            targets[index] = translation
            if same_translation(segment.text, translation):
                # Дословные блоки (числа, URL, копирайт) кэшируются как
                # проверенные: иначе каждый прогон снова спрашивал бы модель.
                stats.verbatim += 1
            else:
                stats.translated += 1
            if tm:
                tm.put(segments[index].text, translation, cfg.source_lang, cfg.target_lang)
        # Долгая книга может прерваться: сохраняем каждый чанк, чтобы повторный
        # запуск продолжил с места остановки, а не с нуля.
        if tm:
            tm.commit()

    # Чанки книги независимы: контекст для промпта собирается по самому чанку,
    # а перевод ложится по индексу сегмента. Поэтому порядок ответов не важен,
    # и несколько запросов можно держать в полёте — llama-server читает веса модели
    # один раз на шаг для всех слотов (-parallel), откуда и рост суммарной скорости.
    inflight: list[Future] = []
    origins: dict[Future, tuple[list[int], float]] = {}
    completed = 0
    stopping = False
    run_started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        cursor = 0
        while cursor < len(chunks) or inflight:
            while not stopping and len(inflight) < workers and cursor < len(chunks):
                # Остановка мягкая: новые чанки не начинаем, уже в полёте
                # дописываются, переведённое остаётся в TM.
                if should_stop and should_stop():
                    stopping = True
                    stats.cancelled = True
                    if progress:
                        progress(
                            f"  остановлено: дописываю {len(inflight)} чанков в полёте"
                        )
                    break
                indices = chunks[cursor]
                cursor += 1
                future = pool.submit(ask_chunk, indices)
                origins[future] = (indices, time.perf_counter())
                inflight.append(future)
            if not inflight:
                break
            done, _ = wait(inflight, return_when=FIRST_COMPLETED)
            future = next(iter(done))
            inflight.remove(future)
            indices, started = origins.pop(future)
            _, context, outcome = future.result()
            apply_chunk(indices, context, outcome, started)
            completed += 1
            if progress:
                elapsed = time.perf_counter() - started
                progress(
                    f"  чанк {completed}/{len(chunks)}: {len(indices)} блоков, {elapsed:.1f} c"
                )
            if on_progress:
                on_progress(stats.cached + stats.translated, stats.segments, completed, len(chunks))

    stats.seconds = time.perf_counter() - run_started
    if tm:
        tm.commit()
    final_targets = [target if target is not None else "" for target in targets]
    if on_progress:
        on_progress(stats.cached + stats.translated, stats.segments, len(chunks), len(chunks))
    # При остановке часть блоков намеренно пустая — QA по ним дал бы сотни
    # ложных замечаний, поэтому проверяем только законченный прогон.
    if not stats.cancelled:
        for issue in qa.check(segments, final_targets, keep=keep):
            _add_issue(stats, on_issue, issue)
    return stats, _split_targets(selected, final_targets)
