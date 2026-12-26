from __future__ import annotations

import re
import time
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field

from ..config import Config
from ..documents.chunker import Segment, chunk_indices, format_chunk, parse_marked
from ..documents.epub import Chapter
from ..documents.inline import normalize_tokens, reconcile, strip_tokens, visible
from ..glossary.loader import Glossary
from ..llm import prompts
from ..llm.client import ChatResult, LlamaClient, LlamaError, completion_budget, estimate_tokens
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
    # Маркеры, которые вернули по шаблону без запроса к модели: `br`, `img` и
    # пустые закладки модель не переводит и выбрасывает как шум.
    inline_restored: int = 0
    # Ответы из TM без разметки, принятые как есть: их не выдаём за полные и
    # не переспрашиваем каждый прогон — модель уже ответила так однажды.
    tm_degraded: int = 0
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
            "inline_restored": self.inline_restored,
            "tm_degraded": self.tm_degraded,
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


def _settle(text: str, template) -> tuple[str, bool, bool]:
    """Ответ модели против шаблона блока: (текст, годен ли, восстановлены ли маркеры)."""
    settled, valid = reconcile(text, template)
    # Сверяем с тем же ответом, но без вставки маркеров: `reconcile` нормализует
    # скобки сам, и предварительная нормализация съела бы литералы исходника.
    plain = template.canonical(text) if template is not None else normalize_tokens(text)
    return settled, valid, valid and settled != plain


def _literals(segment: Segment) -> tuple[str, ...]:
    """Маркероподобные куски исходника блока: они переводу не поддаются и не удаляются."""
    return segment.template.literals() if segment.template is not None else ()


_SENTENCE_BOUND = re.compile(r"(?<=[.!?…])\s+")


def split_into_pieces(text: str, limit: int) -> list[str] | None:
    """Куски по границам предложений, каждый не длиннее limit.

    Граница срезается вместе с промежутком после неё, поэтому склейка кусков
    восстанавливает исходные промежутки. None означает «не режется»: текст без
    внутренней границы предложения или с одной фразой длиннее лимита переводится
    целиком или не переводится вовсе — резать посреди фразы значит получить
    несобираемый огрызок.
    """
    cuts = [0]
    cuts.extend(match.end() for match in _SENTENCE_BOUND.finditer(text))
    if cuts[-1] != len(text):
        cuts.append(len(text))
    sentences = [text[a:b] for a, b in zip(cuts, cuts[1:]) if text[a:b]]
    if len(sentences) < 2:
        return None
    pieces: list[str] = []
    current = ""
    for sentence in sentences:
        if current and len(current) + len(sentence) > limit:
            pieces.append(current)
            current = sentence
        else:
            current += sentence
    if current:
        pieces.append(current)
    if len(pieces) < 2 or any(len(piece) > limit for piece in pieces):
        # Один кусок — это весь текст: добивка повторила бы самый запрос,
        # который только что упал. Тоже «не режется».
        return None
    return pieces


def translate_chapters(
    chapters: list[Chapter],
    cfg: Config,
    client: LlamaClient | None = None,
    client_factory: Callable[[], LlamaClient] | None = None,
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
    # Переспрос блока, у которого в TM лежит перевод без разметки. Если модель
    # снова не ответит, в книгу идёт этот перевод, а не английский исходник:
    # текст уже переведён, потеряна только разметка.
    stale: dict[int, str] = {}
    for index, segment in enumerate(segments):
        row = tm.get_row(segment.text, cfg.source_lang, cfg.target_lang) if tm else None
        if row is None:
            pending.append(index)
            continue
        cached, flagged = row
        settled, valid, restored = _settle(cached, segment.template)
        if restored:
            stats.inline_restored += 1
        if not visible(settled, _literals(segment)):
            # Одни маркеры вместо текста: валидатор считает видимый текст не
            # всегда (older TM), а в книге такой блок — пустой узел, и номер
            # следующего блока съезжает. Запись не перевод, спрашиваем заново.
            pending.append(index)
            continue
        if not valid and not flagged:
            # Разметку восстановить нечем и запись не помечена как неполная —
            # блок идёт на переспрос, а прежний перевод держится запасным
            # ответом. Битый маркер (`/1]]`) тем более: огрызок остался бы в книге.
            stale[index] = visible(cached, _literals(segment))
            pending.append(index)
            continue
        if flagged:
            if valid:
                # Метка снята: маркеры вернулись по шаблону или запись на самом
                # деле полная. Правим её, чтобы следующий прогон не спорил.
                tm.put(
                    segment.text,
                    settled,
                    cfg.source_lang,
                    cfg.target_lang,
                    degraded=False,
                )
            else:
                # Неполноту признали раньше: модель уже ответила так и ответит так
                # же. Берём как есть и не тратим запрос — иначе прогон всякий раз
                # переспрашивает одни и те же блоки и всё равно ничего не чинит.
                stats.tm_degraded += 1
        targets[index] = settled
        stats.cached += 1

    stats.pending = len(pending)
    if client is None and (not pending or client_factory is None):
        # Нечего спрашивать модель (весь текст в памяти переводов) или клиент
        # не передан вовсе (dry-run). Повторный запуск обязан обходиться без
        # llama-server — иначе «прогон без модели» требует и весов, и сервера.
        return stats, _split_targets(selected, [t or "" for t in targets])
    if client is None:
        client = client_factory()

    system = prompts.system_prompt(cfg.source_lang, cfg.target_lang)

    def chunk_context(indices: list[int]) -> str:
        plain = strip_tokens(format_chunk(indices, segments))
        return "\n\n".join(
            block
            for block in (
                memory.prompt_block(plain) if memory else "",
                glossary.prompt_block(plain) if glossary else "",
            )
            if block
        )

    # Лимит чанка ограничивает знаки и блоки, но полный запрос — это система,
    # чанк, память и глоссарий плюс ответ. Сервер знает окно слота (ctx), и по
    # нему чанк, не помещающийся целиком, режется надвое, пока не поместится.
    # Одиночный блок не режется никогда: элемент книги обязан остаться одним
    # (инвариант 1), слишком большой блок уйдёт в добивку и кусками.
    chunks: list[tuple[list[int], str]] = [
        (chunk, chunk_context(chunk))
        for chunk in chunk_indices(pending, segments, cfg.max_chars, cfg.max_blocks)
    ]
    limit = getattr(client, "context_limit", None)
    if limit:

        def fits_window(indices: list[int], context: str) -> bool:
            user = prompts.chunk_user_prompt(
                format_chunk(indices, segments), cfg.target_lang, context
            )
            tokens = estimate_tokens(system) + estimate_tokens(user)
            return tokens + completion_budget(tokens) <= limit

        def fit(indices: list[int], context: str) -> list[tuple[list[int], str]]:
            if len(indices) == 1 or fits_window(indices, context):
                return [(indices, context)]
            middle = len(indices) // 2
            return fit(indices[:middle], chunk_context(indices[:middle])) + fit(
                indices[middle:], chunk_context(indices[middle:])
            )

        fitted: list[tuple[list[int], str]] = []
        for indices, context in chunks:
            fitted.extend(fit(indices, context))
        if len(fitted) != len(chunks) and progress:
            progress(f"  бюджет контекста ({limit} токенов): чанков {len(chunks)} → {len(fitted)}")
        chunks = fitted

    def done_count() -> int:
        # Verbatim-блоки обработаны и лежат в TM: в «готово» они идут наравне
        # с переведёнными, иначе прогресс отстаёт от факта.
        return stats.cached + stats.translated + stats.verbatim

    if on_progress:
        on_progress(done_count(), stats.segments, 0, len(chunks))

    workers = max(1, cfg.parallel)

    def ask_chunk(indices: list[int], context: str) -> ChatResult | LlamaError:
        """Только запрос к модели: SQLite и статистика живут в главной нити."""
        marked = format_chunk(indices, segments)
        try:
            return client.chat(system, prompts.chunk_user_prompt(marked, cfg.target_lang, context))
        except LlamaError as exc:
            return exc

    def ask_single(segment: Segment, context: str) -> ChatResult | LlamaError:
        """Добивка одного блока — тоже только запрос: разбор и TM в главной нити."""
        try:
            return client.chat(
                system, prompts.single_user_prompt(segment.text, cfg.target_lang, context)
            )
        except LlamaError as exc:
            return exc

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
        text, valid, restored = _settle(again.text.strip(), segment.template)
        if restored:
            stats.inline_restored += 1
        if valid:
            stats.inline_kept += 1
            return text
        return None

    def stale_text(index: int) -> str:
        """Что оставить в блоке, когда перевода нет: прежний текст из TM или исходник."""
        return stale.get(index) or segments[index].text

    def translate_pieces(segment: Segment, context: str) -> str | None:
        """Длинный блок без разметки по кускам: несколько запросов, один элемент книги.

        Резать можно только текст без inline-разметки — маркеры ⟦n⟧ живут
        положением внутри целого блока, кусок с половиной пары не соберётся.
        Любая неудача (Стоп, ошибка модели, пустой ответ) возвращает None:
        тогда в блоке остаётся прежний текст, ничего промежуточного.
        """
        if segment.template.ids():
            return None
        pieces = split_into_pieces(segment.text, cfg.max_chars)
        if pieces is None:
            return None
        answers: list[str] = []
        for piece in pieces:
            if should_stop is not None and should_stop():
                return None
            try:
                answer = client.chat(
                    system, prompts.single_user_prompt(piece.strip(), cfg.target_lang, context)
                )
            except LlamaError:
                return None
            stats.llm_seconds += answer.seconds
            stats.prompt_tokens += answer.prompt_tokens
            stats.eval_tokens += answer.eval_tokens
            text = answer.text.strip()
            if not text:
                return None
            answers.append(text)
        return " ".join(answers)

    def accept_translation(index: int, translation: str, context: str) -> None:
        """Принять перевод блока: сверка разметки, QA и запись в TM (главная нить)."""
        segment = segments[index]
        settled, valid, restored = _settle(translation, segment.template)
        if restored:
            stats.inline_restored += 1
        degraded = False
        if not valid:
            retried = retry_inline(segment, context)
            if retried is None:
                _add_issue(
                    stats,
                    on_issue,
                    Issue(segment.chapter, segment.block, "inline-разметка не сохранена"),
                )
                settled = visible(settled, _literals(segment))
                degraded = True
            else:
                settled = retried
        translation = settled
        problem = translation_problem(
            segment.text,
            translation,
            keep=keep,
            target_lang=cfg.target_lang,
        )
        if problem:
            targets[index] = stale_text(index)
            stats.failed += 1
            _add_issue(stats, on_issue, Issue(segment.chapter, segment.block, problem))
            return
        targets[index] = translation
        if same_translation(segment.text, translation):
            # Дословные блоки (числа, URL, копирайт) кэшируются как
            # проверенные: иначе каждый прогон снова спрашивал бы модель.
            stats.verbatim += 1
        else:
            stats.translated += 1
        if tm:
            tm.put(
                segments[index].text,
                translation,
                cfg.source_lang,
                cfg.target_lang,
                degraded=degraded,
            )

    def accept_single(index: int, context: str, outcome: ChatResult | LlamaError) -> None:
        """Ответ добивки одного блока.

        Кусками (translate_pieces) добиваем синхронно: путь редкий — блок без
        inline-разметки, не влезший в окно целиком, — и конечный (несколько
        запросов на один блок).
        """
        segment = segments[index]
        if isinstance(outcome, LlamaError):
            # Целиком блок не переводится (не влез в окно слота или упёрся
            # в лимит генерации): пробуем кусками, иначе прежний текст.
            pieces = translate_pieces(segment, context)
            if pieces is None:
                targets[index] = stale_text(index)
                stats.failed += 1
                _add_issue(
                    stats,
                    on_issue,
                    Issue(segment.chapter, segment.block, f"нет перевода: {outcome}"),
                )
            else:
                accept_translation(index, pieces, context)
            return
        stats.llm_seconds += outcome.seconds
        stats.prompt_tokens += outcome.prompt_tokens
        stats.eval_tokens += outcome.eval_tokens
        accept_translation(index, outcome.text.strip(), context)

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

        if parsed is None:
            # Чанк не разобрать — добивка по одному блоку. И она в том же пуле:
            # пока добивка занимает слоты, остальные подхватывают следующие
            # чанки, а не ждут, пока главная нить погонит одиночные запросы.
            stats.fallbacks += len(indices)
            asked = 0
            for index in indices:
                if should_stop is not None and should_stop():
                    # Стоп: добивку по одному сегменту не начинаем — блок идёт
                    # по пути «ответа нет» (прежний текст, TM не пишется),
                    # а прогон помечается отменой проверками цикла ниже.
                    targets[index] = stale_text(index)
                    continue
                future = pool.submit(ask_single, segments[index], context)
                origins[future] = ("single", index, context)
                inflight.append(future)
                asked += 1
            if asked and progress:
                progress(f"  чанк не разобран: добивка {asked} блоков по одному")
            return

        for index, translation in zip(indices, parsed):
            accept_translation(index, translation, context)

    # Чанки книги независимы: контекст для промпта собирается по самому чанку,
    # а перевод ложится по индексу сегмента. Поэтому порядок ответов не важен,
    # и несколько запросов можно держать в полёте — llama-server читает веса модели
    # один раз на шаг для всех слотов (-parallel), откуда и рост суммарной скорости.
    # В том же пуле крутится и добивка: развалившийся чанк не уводит главную
    # нить в серию одиночных запросов, пока слоты простаивают.
    inflight: list[Future] = []
    origins: dict[Future, tuple] = {}
    completed = 0
    stopping = False
    run_started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        cursor = 0
        while cursor < len(chunks) or inflight:
            # Остановка мягкая: новые запросы (чанки и добивка) не начинаем,
            # уже в полёте дописываются, переведённое остаётся в TM. Проверка
            # стоит и здесь, и перед каждой подачей: последняя пачка уходит
            # целиком, и Стоп во время её ожидания иначе не замечает никто —
            # подавать уже нечего, ждать цикл не умеет.
            if not stopping and should_stop is not None and should_stop():
                stopping = True
                stats.cancelled = True
                if progress:
                    progress(
                        f"  остановлено: дописываю {len(inflight)} запросов в полёте"
                        if inflight
                        else "  остановлено: новые чанки не начинались"
                    )
            while not stopping and len(inflight) < workers and cursor < len(chunks):
                indices, context = chunks[cursor]
                cursor += 1
                future = pool.submit(ask_chunk, indices, context)
                origins[future] = ("chunk", indices, context, time.perf_counter())
                inflight.append(future)
                if should_stop and should_stop():
                    break
            if not inflight:
                break
            done, _ = wait(inflight, return_when=FIRST_COMPLETED)
            future = next(iter(done))
            inflight.remove(future)
            origin = origins.pop(future)
            outcome = future.result()
            if origin[0] == "chunk":
                _, indices, context, started = origin
                apply_chunk(indices, context, outcome, started)
                completed += 1
                if progress:
                    elapsed = time.perf_counter() - started
                    progress(
                        f"  чанк {completed}/{len(chunks)}: {len(indices)} блоков, {elapsed:.1f} c"
                    )
            else:
                _, index, context = origin
                accept_single(index, context, outcome)
            # Долгая книга может прерваться: сохраняем после каждого события,
            # чтобы повторный запуск продолжил с места остановки, а не с нуля.
            if tm:
                tm.commit()
            if on_progress:
                on_progress(done_count(), stats.segments, completed, len(chunks))

    stats.seconds = time.perf_counter() - run_started
    # Стоп, пришедший во время последней пачки, цикл уже не проверит: подавать
    # нечего и ждать не кого. Прогон обязан остаться «остановленным», иначе
    # студия опубликует книгу поверх нажатого Стопа.
    if not stats.cancelled and should_stop is not None and should_stop():
        stats.cancelled = True
    if tm:
        tm.commit()
    final_targets = [target if target is not None else "" for target in targets]
    if on_progress:
        # Финальный рапорт честный: при отмене дописаны только чанки в полёте,
        # и «чанк N/M» показывает фактически обработанные, а не весь план.
        on_progress(done_count(), stats.segments, completed, len(chunks))
    # При остановке часть блоков намеренно пустая — QA по ним дал бы сотни
    # ложных замечаний, поэтому проверяем только законченный прогон.
    if not stats.cancelled:
        for issue in qa.check(segments, final_targets, keep=keep):
            _add_issue(stats, on_issue, issue)
    return stats, _split_targets(selected, final_targets)
