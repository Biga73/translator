from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from ..llm.client import LlamaClient, LlamaError

from .audit import Finding, block_pairs

KIND = "смысл"

_ELLIPSIS_SPACED = re.compile(r"\.\s*\.\s*\.")
_ELLIPSIS = re.compile(r"\.{3,}")
_TIME_DOT = re.compile(r"\b([apAP])\s*\.\s*[mM]\s*\.")
_INITIAL = re.compile(r"\b([A-Z])\.\s+")
_DECIMAL = re.compile(r"(\d)\.(\d)")
_ABBREVIATION = re.compile(
    r"\b(Mr|Mrs|Ms|Dr|Prof|St|vs|etc|e\.g|i\.e|pp|Inc|Ltd)\.\s+", re.IGNORECASE
)
_TERMINATORS = ".!?…"
# Точка после строчной буквы — пауза внутри фразы («the blending … it all»), а не конец
# предложения. Так многоточие не рвёт фразу, а конец реплики перед кавычкой остаётся виден.
_LOWERCASE_START = re.compile(r"^\s*[a-zа-яё]")


def count_sentences(text: str) -> int:
    """Число предложений в блоке.

    Судья сам считает плохо: без чисел в промпте он пропускал 17 пропусков из 25,
    со счётчиком — 2. Точки, которые не конец предложения, гасятся до подсчёта:
    многоточие с пробелами, «a.m.», инициалы, дроби и сокращения. Без этого счётчик
    завышал английский, и верный перевод получал замечание.
    """
    flat = " ".join(text.split())
    flat = _ELLIPSIS_SPACED.sub("…", flat)
    flat = _ELLIPSIS.sub("…", flat)
    flat = _TIME_DOT.sub(lambda match: match.group(0).replace(".", ""), flat)
    flat = _INITIAL.sub(lambda match: match.group(0).replace(".", ""), flat)
    flat = _DECIMAL.sub(r"\1\2", flat)
    flat = _ABBREVIATION.sub(lambda match: match.group(0).replace(".", ""), flat)
    count = 0
    for index, char in enumerate(flat):
        if char not in _TERMINATORS:
            continue
        rest = flat[index + 1 :]
        if not rest.strip() or not _LOWERCASE_START.match(rest):
            count += 1
    return count or (1 if flat.strip() else 0)


# Формулировка снята с контроля из 68 пар: 30 настоящих переводов и 38 испорченных
# копий тех же блоков (убранное предложение, обрывок, пересказ вместо перевода, ответ
# вместо перевода) плюс один подтверждённый дефект из книги. Судья поймал 36 из 38
# дефектов и ни одного ложного «нет» на контроле; на 300 случайных непотмеченных парах
# пометил 2, обе проверены руками и оказались верными переводами (0.7%).
#
# Ранняя версия запрещала «отвечает на текст вместо перевода» без исключения, и судья
# помечала обычную реплику персонажа — 941 помеченный блок, из разобранных десяти
# примеров девять оказались годным переводом. Оговорку про добавленный смысл убрали
# после живого прогона: она помечала верный перевод, где русский лишь дописал
# уточняющее слово, которое английский оставляет неявным.
#
# Оговорка про слияние предложений добавлена 2026-12-18 по живому прогону (50 глав,
# 2715 пар, 34 пометки). Тринадцать пометок приходились на блоки, где русский склеивает
# два английских предложения в одно: счётчик видит в этом потерю, перевод — нет.
# С оговоркой шесть из тринадцати стали «yes», семь остались — в трёх судья цепляется за
# реальные смысловые сдвиги рядом со склейкой, в остальных просто строга. Контроль на
# двенадцати блоках этой же книги с вырезанным предложением ловит 12 из 12 и с новой
# формулировкой, годные пары тоже остаются «yes»; одну верную пометку оговорка сняла —
# переспрос одним словом, переведённый не тем словом.
JUDGE_SYSTEM = (
    "You compare an English sentence with its Russian translation. "
    "Answer with exactly one word: yes or no.\n"
    "\n"
    "Count the sentences in the English and look for each of them in the Russian. A "
    "sentence or a clause of the English that has no counterpart in the Russian makes "
    "the translation incomplete. Two short English sentences answered by one Russian "
    "sentence is not a loss: judge the statements, not the numbering.\n"
    "\n"
    "Answer no when:\n"
    "- at least one sentence or clause of the English is missing in the Russian;\n"
    "- the Russian is not a translation: it answers the text, comments on it, greets or explains;\n"
    "- the Russian is a fragment or a stub: a leftover word, a truncated phrase;\n"
    "- the Russian is in English or in another language.\n"
    "\n"
    "Answer yes when the Russian carries the meaning of the English, even if it is "
    "shorter (Russian is more compact), uses different punctuation, is a short correct "
    "reply, keeps a name or a number in English, adds a clarifying word — a pronoun "
    "or a preposition — that the English leaves implicit, or joins two English "
    "sentences into one while keeping both statements."
)

JUDGE_USER = (
    "EN ({en_count} sentences): {source}\n"
    "RU ({ru_count} sentences): {target}\n"
    "Does the RU carry the meaning of the EN?"
)

PROGRESS_EVERY = 50


def verdict(text: str) -> str:
    """Первое слово ответа судьи: yes, no или unknown, если ответа нет."""
    answer = (text or "").strip().lower()
    if answer.startswith("y"):
        return "yes"
    if answer.startswith("n"):
        return "no"
    return "unknown"


def _snippet(text: str, limit: int = 160) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[:limit].rstrip() + "…"


@dataclass
class SemanticResult:
    findings: list[Finding] = field(default_factory=list)
    checked: int = 0
    errors: int = 0
    unknown: int = 0
    seconds: float = 0.0


def scan_semantic(
    source_path: str | Path,
    output_path: str | Path,
    client: LlamaClient,
    *,
    chapter_limit: int | None = None,
    workers: int = 3,
    progress: Callable[[int, int], None] | None = None,
) -> SemanticResult:
    """Найти блоки, где русский не передаёт смысл английского.

    Пустые блоки и блоки, совпадающие с исходником, судье не отправляются: их
    уже ловит формальный аудит («пустой перевод», «не переведено»), а повторный
    вопрос только потратил бы запрос.

    Замечания идут с severity «warning»: судья ошибается, а автоправка в
    пайплайне берёт только ошибки, поэтому спорный блок не должен переписываться
    сам. Чинить их можно явно — `fix --severity all --kinds смысл`.
    """
    pairs = [
        pair
        for pair in block_pairs(source_path, output_path, chapter_limit)
        if pair[3] and pair[2].casefold() != pair[3].casefold()
    ]
    result = SemanticResult()
    if not pairs:
        return result

    def ask(pair: tuple[int, int, str, str]) -> str | None:
        _, _, source, target = pair
        try:
            answer = client.chat(
                JUDGE_SYSTEM,
                JUDGE_USER.format(
                    source=source,
                    target=target,
                    en_count=count_sentences(source),
                    ru_count=count_sentences(target),
                ),
            )
        except LlamaError:
            return None
        return verdict(answer.text)

    started = time.perf_counter()
    total = len(pairs)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for index, (pair, answer) in enumerate(zip(pairs, pool.map(ask, pairs)), start=1):
            result.checked = index
            chapter, block, source, target = pair
            if answer is None:
                result.errors += 1
            elif answer == "no":
                result.findings.append(
                    Finding(
                        chapter=chapter,
                        block=block,
                        kind=KIND,
                        detail="судья: русский не передаёт смысл английского",
                        severity="warning",
                        source=_snippet(source),
                        target=_snippet(target),
                    )
                )
            elif answer == "unknown":
                result.unknown += 1
            if progress and (index % PROGRESS_EVERY == 0 or index == total):
                progress(index, total)
    result.seconds = time.perf_counter() - started
    return result