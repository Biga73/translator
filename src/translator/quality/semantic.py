from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from ..llm.client import LlamaClient, LlamaError
from ..llm.prompts import lang_name, normalize_lang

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
# `ієїґ` — строчные буквы вне `а-я`: без них украинское «…закончив. і вийшов.» считалось
# двумя предложениями, и судья видел пропуск там, где его нет.
_LOWERCASE_START = re.compile(r"^\s*[a-zа-яёіїєґ]")


def count_sentences(text: str) -> int:
    """Число предложений в блоке.

    Судья сам считает плохо: без чисел в промпте он пропускал 17 пропусков из 25,
    со счётчиком — 2. Точки, которые не конец предложения, гасятся до подсчёта:
    многоточие с пробелами, «a.m.», инициалы, дроби и сокращения. Без этого счётчик
    завышал английский, и верный перевод получал замечание.

    Знак в конце считается один раз на группу: «What?!» — это вопрос, а не два,
    и завышение на репликах с «?!» судья читал как пропущенное предложение.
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
        if index and flat[index - 1] in _TERMINATORS:
            continue  # «?!» и «…» — один конец, а не несколько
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
#
# Названия языков подставляются из пары. Прежний текст жёстко говорил «Russian», поэтому
# на украинском переводе судья получал неверную задачу: правильный uk-текст для него был
# «языком другим, чем русский» (правило «answer no when … is in another language»).
# Пара en→ru остаётся тем же самым промптом, что и мерился контроль.
JUDGE_SYSTEM = (
    "You compare {source_name} text with its {target_name} translation. "
    "Answer with exactly one word: yes or no.\n"
    "\n"
    "Count the sentences in the {source_name} and look for each of them in the "
    "{target_name}. A sentence or a clause of the {source_name} that has no counterpart "
    "in the {target_name} makes the translation incomplete. Two short {source_name} "
    "sentences answered by one {target_name} sentence is not a loss: judge the "
    "statements, not the numbering.\n"
    "\n"
    "Answer no when:\n"
    "- at least one sentence or clause of the {source_name} is missing in the "
    "{target_name};\n"
    "- the {target_name} is not a translation: it answers the text, comments on it, "
    "greets or explains;\n"
    "- the {target_name} is a fragment or a stub: a leftover word, a truncated phrase;\n"
    "- the {target_name} is in the {source_name} or in another language.\n"
    "\n"
    "Answer yes when the {target_name} carries the meaning of the {source_name}, even if "
    "it is shorter (some languages are more compact), uses different punctuation, is a "
    "short correct reply, keeps a name or a number in the original language, adds a "
    "clarifying word — a pronoun or a preposition — that the {source_name} leaves "
    "implicit, or joins two {source_name} sentences into one while keeping both "
    "statements."
)

# Метка пары — код языка: судья видит «UK», а не выдуманное «RU» там, где перевод
# украинский. Формат совпадает с прежним для en→ru, чтобы замер остался сопоставим.
JUDGE_USER = (
    "{source_label} ({source_count} sentences): {source}\n"
    "{target_label} ({target_count} sentences): {target}\n"
    "Does the {target_label} carry the meaning of the {source_label}?"
)


def judge_system(source_lang: str, target_lang: str) -> str:
    """Инструкция судьи для конкретной языковой пары."""
    return JUDGE_SYSTEM.format(
        source_name=lang_name(source_lang), target_name=lang_name(target_lang)
    )


def judge_user(
    source: str, target: str, source_lang: str = "en", target_lang: str = "ru"
) -> str:
    """Пара текстов с числом предложений в каждом — счётчик судья даёт свой."""
    return JUDGE_USER.format(
        source_label=normalize_lang(source_lang).upper(),
        target_label=normalize_lang(target_lang).upper(),
        source=source,
        target=target,
        source_count=count_sentences(source),
        target_count=count_sentences(target),
    )

PROGRESS_EVERY = 50


# Вердикт читается из первого слова, а не из первой буквы: `startswith("y")` делал
# «yesterday was fine» согласием, а «not sure» — отказом. Список закрытый и покрывает
# языки пайплайна; всё прочее — unknown, то есть «ответа нет», а не «ответ не тот».
_VERDICT_WORD = re.compile(r"^[^\w]*(\w+)", re.UNICODE)
YES_WORDS = {"yes", "y", "yeah", "yep", "да", "так"}
NO_WORDS = {"no", "n", "nope", "нет", "ні", "ни"}


def verdict(text: str) -> str:
    """Первое слово ответа судьи: yes, no или unknown, если вердикта нет."""
    match = _VERDICT_WORD.match((text or "").strip().lower())
    word = match.group(1) if match else ""
    if word in YES_WORDS:
        return "yes"
    if word in NO_WORDS:
        return "no"
    return "unknown"


def _snippet(text: str, limit: int = 160) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[:limit].rstrip() + "…"


@dataclass
class SemanticResult:
    """Что судья реально увидел. Покрытие — часть результата, а не деталь вывода.

    Прогон, где модель молчала на каждой паре, раньше выглядел как чистый: ноль
    замечаний и успешный код возврата. `answered`/`coverage`/`complete` делают
    непроверенную часть видимой в отчёте и в коде возврата.
    """

    findings: list[Finding] = field(default_factory=list)
    pairs: int = 0
    skipped: int = 0
    checked: int = 0
    answered: int = 0
    errors: int = 0
    unknown: int = 0
    seconds: float = 0.0
    source_lang: str = "en"
    target_lang: str = "ru"

    @property
    def coverage(self) -> float:
        """Доля пар, по которым вердикт прочитан."""
        return self.answered / self.checked if self.checked else 1.0

    @property
    def complete(self) -> bool:
        """Ни одной пары не осталось без ответа (ошибка запроса или нечитанный вердикт)."""
        return self.answered == self.checked

    def as_dict(self) -> dict:
        return {
            "pairs": self.pairs,
            "skipped": self.skipped,
            "checked": self.checked,
            "answered": self.answered,
            "errors": self.errors,
            "unknown": self.unknown,
            "coverage": round(self.coverage, 4),
            "complete": self.complete,
            "suspects": len(self.findings),
            "seconds": round(self.seconds, 2),
            "pair": f"{self.source_lang}-{self.target_lang}",
        }


def scan_semantic(
    source_path: str | Path,
    output_path: str | Path,
    client: LlamaClient,
    *,
    chapter_limit: int | None = None,
    workers: int = 3,
    source_lang: str = "en",
    target_lang: str = "ru",
    progress: Callable[[int, int], None] | None = None,
) -> SemanticResult:
    """Найти блоки, где перевод не передаёт смысл исходника.

    Пустые блоки и блоки, совпадающие с исходником, судье не отправляются: их
    уже ловит формальный аудит («пустой перевод», «не переведено»), а повторный
    вопрос только потратил бы запрос. Они считаются в `skipped`, чтобы покрытие
    не выглядело выше, чем было вопросов.

    Замечания идут с severity «warning»: судья ошибается, а автоправка в
    пайплайне берёт только ошибки, поэтому спорный блок не должен переписываться
    сам. Чинить их можно явно — `fix --severity all --kinds смысл`.

    Языки пары идут в промпт: судить украинский перевод как «не русский» — значит
    ловить отказ на каждом годном блоке.
    """
    all_pairs = list(block_pairs(source_path, output_path, chapter_limit))
    pairs = [
        pair
        for pair in all_pairs
        if pair[3] and pair[2].casefold() != pair[3].casefold()
    ]
    result = SemanticResult(
        pairs=len(all_pairs),
        skipped=len(all_pairs) - len(pairs),
        source_lang=normalize_lang(source_lang),
        target_lang=normalize_lang(target_lang),
    )
    if not pairs:
        return result
    system = judge_system(result.source_lang, result.target_lang)

    def ask(pair: tuple[int, int, str, str]) -> str | None:
        _, _, source, target = pair
        try:
            answer = client.chat(
                system, judge_user(source, target, result.source_lang, result.target_lang)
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
            elif answer == "unknown":
                # Нечитанный вердикт — это «ответа нет», а не «ответ не тот»: вердикта
                # не получил никто, и покрытие обязано показать эту пару непроверенной.
                result.unknown += 1
            else:
                result.answered += 1
            if answer == "no":
                result.findings.append(
                    Finding(
                        chapter=chapter,
                        block=block,
                        kind=KIND,
                        detail=(
                            "судья: перевод не передаёт смысл исходника "
                            f"({result.source_lang}→{result.target_lang})"
                        ),
                        severity="warning",
                        source=_snippet(source),
                        target=_snippet(target),
                    )
                )
            if progress and (index % PROGRESS_EVERY == 0 or index == total):
                progress(index, total)
    result.seconds = time.perf_counter() - started
    return result