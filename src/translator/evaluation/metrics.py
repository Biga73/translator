from __future__ import annotations

import math
import re
from collections import Counter

_WORD = re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*", re.UNICODE)
_DIGITS = re.compile(r"\d+")
_SOURCE_QUOTES = re.compile(r"[“\"]")


def normalize(text: str) -> str:
    return " ".join(text.split())


def words(text: str) -> list[str]:
    return _WORD.findall(text)


def latin_ratio(text: str) -> float:
    tokens = words(text)
    if not tokens:
        return 0.0
    latin = sum(1 for token in tokens if any("a" <= char.lower() <= "z" for char in token))
    return latin / len(tokens)


class Chrf:
    """chrF (Popović 2015): символьные n-граммы, порядок 1–6, beta=2, без пробелов.

    Основная метрика: литературный эталон перефразирует исходник, поэтому
    словесные совпадения (BLEU) занижены, а символьные устойчивее.
    """

    def __init__(self, order: int = 6, beta: float = 2.0) -> None:
        self.order = order
        self.beta = beta
        self.hyp_total = [0] * order
        self.ref_total = [0] * order
        self.matches = [0] * order

    def add(self, hypothesis: str, reference: str) -> None:
        for index in range(self.order):
            hyp = _char_counts(hypothesis, index + 1)
            ref = _char_counts(reference, index + 1)
            self.hyp_total[index] += sum(hyp.values())
            self.ref_total[index] += sum(ref.values())
            self.matches[index] += sum((hyp & ref).values())

    def score(self) -> float:
        beta2 = self.beta**2
        values: list[float] = []
        for index in range(self.order):
            if not self.hyp_total[index] or not self.ref_total[index]:
                continue
            precision = self.matches[index] / self.hyp_total[index]
            recall = self.matches[index] / self.ref_total[index]
            if precision + recall == 0:
                values.append(0.0)
                continue
            values.append((1 + beta2) * precision * recall / (beta2 * precision + recall))
        return 100.0 * sum(values) / len(values) if values else 0.0


class Bleu:
    """Corpus BLEU-4 без сглаживания. Для литературных эталонов — справочно."""

    def __init__(self, order: int = 4) -> None:
        self.order = order
        self.hyp_len = 0
        self.ref_len = 0
        self.hyp_total = [0] * order
        self.matches = [0] * order

    def add(self, hypothesis: str, reference: str) -> None:
        hyp_tokens = normalize(hypothesis).split()
        ref_tokens = normalize(reference).split()
        self.hyp_len += len(hyp_tokens)
        self.ref_len += len(ref_tokens)
        for index in range(self.order):
            n = index + 1
            hyp = Counter(tuple(hyp_tokens[i : i + n]) for i in range(len(hyp_tokens) - n + 1))
            ref = Counter(tuple(ref_tokens[i : i + n]) for i in range(len(ref_tokens) - n + 1))
            self.hyp_total[index] += sum(hyp.values())
            self.matches[index] += sum((hyp & ref).values())

    def score(self) -> float:
        if not self.hyp_len or not self.ref_len or 0 in self.matches:
            return 0.0
        precisions = [match / total for match, total in zip(self.matches, self.hyp_total)]
        brevity = (
            1.0 if self.hyp_len >= self.ref_len else math.exp(1 - self.ref_len / self.hyp_len)
        )
        return 100.0 * brevity * math.exp(sum(math.log(p) for p in precisions) / self.order)


def _char_counts(text: str, order: int) -> Counter:
    compact = "".join(normalize(text).split())
    return Counter(compact[i : i + order] for i in range(len(compact) - order + 1))


def numbers_recall(source: str, hypothesis: str) -> float | None:
    reference_numbers = Counter(_DIGITS.findall(source))
    if not reference_numbers:
        return None
    hypothesis_numbers = Counter(_DIGITS.findall(hypothesis))
    total = sum(reference_numbers.values())
    matched = sum(min(count, hypothesis_numbers[key]) for key, count in reference_numbers.items())
    return matched / total


def length_ratio(hypothesis: str, reference: str) -> float:
    ref_length = len(normalize(reference))
    return len(normalize(hypothesis)) / ref_length if ref_length else 0.0


def is_dialogue(source: str) -> bool:
    return bool(_SOURCE_QUOTES.search(source))


def dialogue_style_ok(reference: str, hypothesis: str) -> bool:
    """Реплика в эталоне оформлена по-русски (тире или ёлочки) — и в переводе тоже.

    Тире и «ёлочки» — равноправные русские конвенции, поэтому за смену одной
    на другую не штрафуем. Ловим случай, когда реплика осталась без разметки
    или в английских кавычках.
    """
    if (
        "«" in reference
        or "»" in reference
        or reference.lstrip().startswith(("—", "–"))
    ):
        return any(mark in hypothesis for mark in ("«", "»", "—", "–", '"'))
    return True


def memorization(hypothesis: str, reference: str, order: int = 8) -> tuple[float, int]:
    """Доля 8-словных n-грамм перевода, найденных в эталоне.

    Высокая доля означает воспроизведение опубликованного перевода по памяти,
    а не собственный перевод — тексты известные и могли попасть в предобучение.
    """
    hyp = [token.lower() for token in words(hypothesis)]
    ref = [token.lower() for token in words(reference)]
    longest = longest_common_run(hyp, ref)
    if len(hyp) < order or len(ref) < order:
        return 0.0, longest
    hyp_grams = {tuple(hyp[i : i + order]) for i in range(len(hyp) - order + 1)}
    ref_grams = {tuple(ref[i : i + order]) for i in range(len(ref) - order + 1)}
    return len(hyp_grams & ref_grams) / len(hyp_grams), longest


def longest_common_run(left: list[str], right: list[str]) -> int:
    if not left or not right:
        return 0
    best = 0
    previous = [0] * (len(right) + 1)
    for token in left:
        current = [0] * (len(right) + 1)
        for index, other in enumerate(right, 1):
            if token == other:
                current[index] = previous[index - 1] + 1
                if current[index] > best:
                    best = current[index]
        previous = current
    return best
