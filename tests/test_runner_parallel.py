from __future__ import annotations

import re
import threading
import time

import pytest

from translator.config import Config
from translator.documents.epub import EpubDocument
from translator.llm.client import ChatResult, LlamaError
from translator.pipeline.runner import split_into_pieces, translate_chapters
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


class WindowFake(ThreadSafeFake):
    """Модель с окном слота: запрос длиннее предела — ошибка сервера про контекст.

    Реальный llama-server отвечает HTTP 400 «the request exceeds the available
    context size»; эффект тот же — чанк не переведён. Кусок отвечает кириллицей:
    эхо английского оригинала QA не примет, и правильно.
    """

    def __init__(self, *args, window_chars=3500, **kwargs):
        super().__init__(*args, **kwargs)
        self.window_chars = window_chars
        self.prompt_lens: list[int] = []
        self.singles = 0

    def chat(self, system: str, user: str) -> ChatResult:
        self.prompt_lens.append(len(user))
        if len(user) > self.window_chars:
            raise LlamaError("запрос не влез в окно слота")
        if "[[" in user:
            return super().chat(system, user)
        self.singles += 1
        piece = user.strip().splitlines()[-1]
        filler = "Кусок перевода. "
        if self.delay:
            time.sleep(self.delay)
        return ChatResult(
            text="РУ:" + filler * max(1, round(len(piece) / len(filler))),
            seconds=0.1,
            prompt_tokens=10,
            eval_tokens=10,
        )


def test_chunks_fit_the_slot_window(tmp_path):
    """Лимит чанка меряет знаки, а окно слота — токены полного запроса с ответом.
    Чанк, который по знакам проходил, режется надвое, пока не поместится."""
    fake = WindowFake()
    fake.context_limit = 2000
    cfg = Config(max_chars=10000, max_blocks=60, parallel=3, tm_path=str(tmp_path / "tm.sqlite3"))
    stats, targets, _ = translate(tmp_path, fake, cfg)

    assert stats.translated == len(BLOCKS)
    assert fake.calls == 4, "чанк из 60 блоков режется до размеров окна"
    assert max(fake.prompt_lens) < 2000 * 3, "каждый запрос меньше окна в оценке токенов"
    assert targets == [f"РУ:{text}" for text in BLOCKS]


def test_oversized_block_is_translated_in_pieces_and_stays_one_element(tmp_path):
    """Блок, не влезающий в окно слота целиком, раньше молча оставался английским:
    чанк падал, добивка падала, оригинал оставался. Текст без inline-разметки
    режется по предложениям и собирается обратно в тот же один элемент книги."""
    giant = "The officer explained the procedure to the group in careful detail. " * 90
    blocks = [f"Sentence number {index} says something distinct." for index in range(59)]
    blocks.insert(5, giant)
    write_book(tmp_path / "book.epub", blocks)
    document = EpubDocument(tmp_path / "book.epub")

    fake = WindowFake(window_chars=3500)
    fake.context_limit = 4000
    cfg = Config(max_chars=3000, max_blocks=24, parallel=3, tm_path=str(tmp_path / "tm.sqlite3"))
    stats, targets = translate_chapters(document.chapters, cfg, client=fake)

    assert stats.failed == 0
    assert stats.translated == 60, "гигантский блок переведён кусками, остальные — чанками"
    assert fake.singles == 3, "5940 знаков по лимиту 3000 — три куска"
    assert targets[0][5].startswith("РУ:"), "перевод собран в тот же единственный элемент"
    assert len(targets[0][5]) > 5000, "перевод сопоставим с исходником по длине, а не огрызок"


def test_split_into_pieces_reassembles_the_original_text():
    text = "One. Two. Three. Four. Five."
    pieces = split_into_pieces(text, 12)
    assert pieces == ["One. Two. ", "Three. ", "Four. Five."]
    assert "".join(pieces) == text, "граница срезается вместе с промежутком после неё"


def test_split_into_pieces_refuses_unsplittable_text():
    # Резать посреди фразы нельзя: модель такого куска не соберёт перевод.
    assert split_into_pieces("Одно предложение без границ внутри", 8) is None
    assert split_into_pieces("A" * 50 + ". Next sentence.", 10) is None, (
        "фраза длиннее лимита — текст не режется вовсе"
    )
    # Текст целиком помещается — куски не нужны, иначе добивка повторила бы
    # самый запрос, который только что упал.
    assert split_into_pieces("First sentence. Second one.", 100) is None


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


class MixedRecoveryFake(ThreadSafeFake):
    """Первый чанк разваливается: его добивка медленная, остальные чанки быстрые.

    Достаточно одного развалившегося чанка, чтобы серийная добивка съела время
    всех слотов: прежний код держал главную нить на десяти одиночных запросах,
    пока пул простаивал.
    """

    def __init__(self, *args, single_delay=0.15, chunk_delay=0.05, **kwargs):
        super().__init__(*args, **kwargs)
        self.single_delay = single_delay
        self.chunk_delay = chunk_delay
        self.singles = 0

    def chat(self, system: str, user: str) -> ChatResult:
        if "[[" in user and "Sentence number 0 " in user:
            with self._lock:
                self.calls += 1
                self.threads.append(threading.get_ident())
            time.sleep(self.chunk_delay)
            return ChatResult(
                text="Перевод готов, но маркеры я потерял.",
                seconds=0.1,
                prompt_tokens=10,
                eval_tokens=10,
            )
        if "[[" not in user:
            with self._lock:
                self.calls += 1
                self.threads.append(threading.get_ident())
                self.singles += 1
            time.sleep(self.single_delay)
            return ChatResult(
                text="РУ:" + user.strip().splitlines()[-1],
                seconds=0.15,
                prompt_tokens=10,
                eval_tokens=10,
            )
        return super().chat(system, user)


def test_recovery_of_a_broken_chunk_shares_the_pool(tmp_path):
    fake = MixedRecoveryFake()
    stats, targets, elapsed = translate(tmp_path, fake, make_config(tmp_path, 3))

    assert stats.translated == len(BLOCKS)
    assert stats.fallbacks == 10
    assert fake.singles == 10
    assert fake.calls == 16, "шесть чанков и десять одиночных запросов добивки"
    # Десять одиночных по 0.15 c сериально — это 1.5 c; добивка в общем пуле
    # делит слоты с оставшимися чанками, поэтому часы заметно меньше.
    assert elapsed < 1.2, f"добивка не делит пул с чанками: {elapsed:.2f} c"
    assert targets == [f"РУ:{text}" for text in BLOCKS]


def test_recovery_writes_stay_on_main_thread(tmp_path):
    tm = RecordingTM(tmp_path / "tm.sqlite3")
    fake = MixedRecoveryFake()
    translate(tmp_path, fake, make_config(tmp_path, 3), tm=tm)
    assert tm.write_threads == {threading.get_ident()}, "добивка пишет в TM из главной нити"
    assert tm.count() == len(BLOCKS)
    tm.close()


def test_fully_cached_run_never_touches_the_client(tmp_path):
    """Полный кэш — обещание «повторный запуск без модели»: ни одного запроса
    и ни одного поднятия сервера, даже если весов на диске нет."""
    write_book(tmp_path / "book.epub", BLOCKS)
    document = EpubDocument(tmp_path / "book.epub")
    tm = TranslationMemory(tmp_path / "tm.sqlite3")
    for text in BLOCKS:
        tm.put(text, f"РУ:{text}", "en", "ru")
    tm.commit()

    def no_factory():
        pytest.fail("фабрика клиента вызвана, хотя весь текст уже в памяти переводов")

    stats, targets = translate_chapters(
        document.chapters,
        make_config(tmp_path, 3),
        client=None,
        client_factory=no_factory,
        tm=tm,
    )

    assert stats.pending == 0
    assert stats.cached == len(BLOCKS)
    assert targets[0] == [f"РУ:{text}" for text in BLOCKS]
    tm.close()


def test_factory_is_used_only_when_there_is_work(tmp_path):
    write_book(tmp_path / "book.epub", BLOCKS[:10])
    document = EpubDocument(tmp_path / "book.epub")
    calls: list[int] = []
    fake = ThreadSafeFake()

    def factory():
        calls.append(1)
        return fake

    stats, targets = translate_chapters(
        document.chapters, make_config(tmp_path, 2), client=None, client_factory=factory
    )

    assert calls == [1], "клиент создаётся один раз, когда нашлась работа"
    assert stats.translated == 10
    assert targets[0] == [f"РУ:{text}" for text in BLOCKS[:10]]


def test_server_failure_from_the_factory_stays_a_clean_error(tmp_path):
    write_book(tmp_path / "book.epub", BLOCKS[:10])
    document = EpubDocument(tmp_path / "book.epub")

    def factory():
        raise LlamaError("веса модели не найдены")

    with pytest.raises(LlamaError):
        translate_chapters(
            document.chapters, make_config(tmp_path, 2), client=None, client_factory=factory
        )
