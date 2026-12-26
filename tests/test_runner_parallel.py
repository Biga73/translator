from __future__ import annotations

import re
import threading
import time

import pytest

from translator.config import Config
from translator.documents.epub import EpubDocument
from translator.llm.client import ChatResult, LlamaError
from translator.pipeline.runner import translate_chapters
from translator.tm.store import TranslationMemory

from test_runner import write_book


BLOCKS = [f"Sentence number {index} says something distinct." for index in range(60)]


def make_config(tmp_path, parallel: int) -> Config:
    return Config(
        max_chars=10000,
        max_blocks=10,
        parallel=parallel,
        tm_path=str(tmp_path / "tm.sqlite3"),
    )


class ThreadSafeFake:
    """Экран-переводчик для нескольких нитей: вызовы считаются под локом."""

    def __init__(self, delay=0.0, fail_on=None, garbage=False, on_call=None):
        self.delay = delay
        self.fail_on = fail_on
        self.garbage = garbage
        self.on_call = on_call
        self._lock = threading.Lock()
        self.calls = 0
        self.threads: list[int] = []

    def chat(self, system: str, user: str) -> ChatResult:
        with self._lock:
            self.calls += 1
            self.threads.append(threading.get_ident())
            number = self.calls
        if self.on_call:
            # Хук срабатывает до задержки: сигнал остановки рождается, пока чанки ещё в полёте.
            self.on_call(number)
        if self.fail_on and self.fail_on in user and "[[" in user:
            raise LlamaError("нет ответа по чанку")
        markers = re.findall(r"^\[\[(\d+)\]\]\s*(.+)$", user, re.MULTILINE)
        if markers and not self.garbage:
            text = "\n".join(f"[[{number}]] РУ:{content}" for number, content in markers)
        elif markers:
            text = "Извините, не могу."
        else:
            text = "РУ:" + user.strip().splitlines()[-1]
        if self.delay:
            time.sleep(self.delay)
        return ChatResult(text=text, seconds=0.1, prompt_tokens=10, eval_tokens=10)


class RecordingTM(TranslationMemory):
    """Запоминает, из каких нитей писали в базу: SQLite-соединение однопоточное."""

    def __init__(self, path) -> None:
        super().__init__(path)
        self.write_threads: set[int] = set()

    def put(self, *args, **kwargs):
        self.write_threads.add(threading.get_ident())
        return super().put(*args, **kwargs)

    def commit(self) -> None:
        self.write_threads.add(threading.get_ident())
        super().commit()


def translate(tmp_path, client, cfg, tm=None, should_stop=None, on_progress=None):
    """Прогон по одному и тому же корпусу: 60 блоков, чанки по 10."""
    write_book(tmp_path / "book.epub", BLOCKS)
    document = EpubDocument(tmp_path / "book.epub")
    started = time.perf_counter()
    stats, targets = translate_chapters(
        document.chapters,
        cfg,
        client=client,
        tm=tm,
        should_stop=should_stop,
        on_progress=on_progress,
    )
    return stats, [text for chapter in targets for text in chapter], time.perf_counter() - started


def test_parallel_matches_serial(tmp_path):
    serial_stats, serial_targets, _ = translate(tmp_path, ThreadSafeFake(), make_config(tmp_path, 1))
    fake = ThreadSafeFake()
    parallel_stats, parallel_targets, _ = translate(tmp_path, fake, make_config(tmp_path, 3))

    assert parallel_targets == serial_targets
    assert parallel_stats.translated == serial_stats.translated == len(BLOCKS)
    assert parallel_stats.failed == serial_stats.failed == 0
    assert parallel_stats.fallbacks == serial_stats.fallbacks == 0
    # Параллельность меняет порядок ответов, а не состав работы: запросов ровно по чанку.
    assert fake.calls == serial_stats.pending // 10 == 6
    assert threading.get_ident() not in set(fake.threads), "запросы идут не в главной нити"


def test_parallel_overlaps_requests(tmp_path):
    fake = ThreadSafeFake(delay=0.25)
    _, targets, elapsed = translate(tmp_path, fake, make_config(tmp_path, parallel=5))
    assert all(text.startswith("РУ:") for text in targets)
    # Шесть чанков по 0.25 c сериально — это 1.5 c; параллельно они идут вперемешку.
    assert elapsed < 1.0, f"запросы не перекрывались: {elapsed:.2f} c"


def test_out_of_order_answers_map_by_index(tmp_path):
    # Ранние чанки отвечают дольше поздних: ответы приходят в обратном порядке.
    class ReversedFake(ThreadSafeFake):
        def chat(self, system: str, user: str) -> ChatResult:
            markers = re.findall(r"^\[\[(\d+)\]\]\s*(.+)$", user, re.MULTILINE)
            first = markers[0][1] if markers else ""
            self.delay = max(0.0, (len(BLOCKS) - BLOCKS.index(first)) * 0.02)
            return super().chat(system, user)

    stats, targets, _ = translate(tmp_path, ReversedFake(), make_config(tmp_path, parallel=3))
    assert stats.translated == len(BLOCKS)
    assert targets == [f"РУ:{text}" for text in BLOCKS]


def test_tm_writes_stay_on_main_thread(tmp_path):
    tm = RecordingTM(tmp_path / "tm.sqlite3")
    fake = ThreadSafeFake(delay=0.05)
    translate(tmp_path, fake, make_config(tmp_path, parallel=3), tm=tm)
    main = threading.get_ident()
    assert tm.write_threads == {main}
    assert main not in fake.threads, "запросы к модели должны идти не в главной нити"
    assert tm.count() == len(BLOCKS)
    tm.close()


def test_chunk_error_does_not_stop_other_chunks(tmp_path):
    fake = ThreadSafeFake(fail_on=BLOCKS[12])
    stats, targets, _ = translate(tmp_path, fake, make_config(tmp_path, parallel=3))
    assert stats.fallbacks == 10
    assert any("нет ответа по чанку" in issue.message for issue in stats.issues)
    # Упавший чанк добит по одному сегменту, остальные переведены одним запросом.
    assert targets == [f"РУ:{text}" for text in BLOCKS]


def test_parallel_fallback_after_garbage_answers(tmp_path):
    fake = ThreadSafeFake(garbage=True, delay=0.02)
    stats, targets, _ = translate(tmp_path, fake, make_config(tmp_path, parallel=3))
    assert stats.fallbacks == len(BLOCKS)
    assert targets == [f"РУ:{text}" for text in BLOCKS]
    assert fake.calls == len(BLOCKS) // 10 + len(BLOCKS)


def test_soft_stop_drains_inflight_chunks(tmp_path):
    stop = threading.Event()
    fake = ThreadSafeFake(delay=0.2, on_call=lambda n: stop.set() if n >= 3 else None)
    stats, targets, _ = translate(
        tmp_path, fake, make_config(tmp_path, parallel=3), should_stop=stop.is_set
    )
    assert stats.cancelled is True
    assert fake.calls == 3, "после остановки новые чанки начинаться не должны"
    done = [text for text in targets if text]
    assert len(done) == stats.translated == 30, "чанки в полёте дописываются"
    assert stats.issues == []


def test_progress_counts_verbatim_and_reports_the_truthful_chunk(tmp_path):
    """Отменённый на 3/6 прогон не рапортует «чанк 6/6», а verbatim-блоки
    считаются обработанными: они переведены и лежат в TM.
    """
    stop = threading.Event()
    calls: list[tuple[int, int, int, int]] = []

    # Книга с дословным блоком: модель возвращает URL как есть, и это норма.
    # Свой корпус: общий helper перезаписал бы книгу обычными предложениями.
    blocks = [f"Sentence number {index} says something distinct." for index in range(60)]
    blocks[5] = "https://example.com/series/book-one"
    write_book(tmp_path / "book.epub", blocks)
    document = EpubDocument(tmp_path / "book.epub")

    class EchoingFake(ThreadSafeFake):
        def chat(self, system: str, user: str) -> ChatResult:
            result = super().chat(system, user)
            result.text = result.text.replace(f"РУ:{blocks[5]}", blocks[5])
            return result

    fake = EchoingFake(delay=0.2, on_call=lambda n: stop.set() if n >= 3 else None)
    stats, targets = translate_chapters(
        document.chapters,
        make_config(tmp_path, parallel=3),
        client=fake,
        should_stop=stop.is_set,
        on_progress=lambda *args: calls.append(args),
    )

    assert stats.cancelled is True
    assert stats.verbatim == 1, "ответ, совпавший с исходником дословного блока, — verbatim"
    assert stats.translated == 29
    assert calls, "on_progress вызывался"
    done, total, chunk, chunks = calls[-1]
    assert chunks == 6
    assert chunk == 3, "финальный callback показывает обработанные чанки, а не весь план"
    assert (done, total) == (30, 60), "verbatim засчитан в обработанные наравне с переведёнными"


def test_stop_during_last_batch_is_not_missed(tmp_path):
    """Стоп во время ожидания последней пачки: подавать нечего, но прогон
    обязан остаться отменённым — иначе студия публикует книгу поверх Стопа."""
    stop = threading.Event()
    fake = ThreadSafeFake(delay=0.2, on_call=lambda n: stop.set() if n >= 6 else None)
    stats, targets, _ = translate(
        tmp_path, fake, make_config(tmp_path, parallel=3), should_stop=stop.is_set
    )
    assert stats.cancelled is True
    assert fake.calls == 6, "последняя пачка не рождает новых запросов"
    assert stats.translated == 60, "уже отправленные чанки дописываются"
    assert stats.issues == []


def test_stop_on_sole_chunk_marks_cancelled(tmp_path):
    """Один чанк и Стоп во время его запроса: цикл между подачами не ходит,
    но отмену видит проверка после цикла."""
    cfg = Config(
        max_chars=10000, max_blocks=60, parallel=1, tm_path=str(tmp_path / "tm.sqlite3")
    )
    stop = threading.Event()
    fake = ThreadSafeFake(delay=0.2, on_call=lambda n: stop.set() if n >= 1 else None)
    stats, targets, _ = translate(tmp_path, fake, cfg, should_stop=stop.is_set)
    assert stats.cancelled is True
    assert fake.calls == 1
    assert stats.translated == 60


def test_stop_before_fallback_does_not_ask_model(tmp_path):
    """Чанк распарсить не удалось, Стоп уже нажат: добивка по одному блоку
    не задаёт ни одного нового запроса вместо десяти."""
    stop = threading.Event()
    fake = ThreadSafeFake(garbage=True, delay=0.2, on_call=lambda n: stop.set() if n >= 1 else None)
    stats, targets, _ = translate(
        tmp_path, fake, make_config(tmp_path, parallel=1), should_stop=stop.is_set
    )
    assert stats.cancelled is True
    assert fake.calls == 1
    assert stats.translated == 0
    assert stats.fallbacks == 10
    assert stats.issues == []


def test_seconds_is_wall_time_llm_seconds_is_sum(tmp_path):
    # ChatResult.seconds у фейка фиксированный (0.1 c × 6 чанков = 0.6), задержка — своя.
    serial_stats = translate(tmp_path, ThreadSafeFake(delay=0.15), make_config(tmp_path, 1))[0]
    parallel_stats = translate(tmp_path, ThreadSafeFake(delay=0.15), make_config(tmp_path, 3))[0]
    assert serial_stats.llm_seconds == parallel_stats.llm_seconds == pytest.approx(0.6)
    assert serial_stats.seconds >= serial_stats.llm_seconds
    assert parallel_stats.seconds < parallel_stats.llm_seconds, "часы прогона меньше суммы запросов"
