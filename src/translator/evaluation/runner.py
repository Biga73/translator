from __future__ import annotations

import statistics
from dataclasses import asdict, dataclass, field
from datetime import datetime

from ..config import Config, server_spec, serving_record
from ..documents.epub import EpubDocument
from ..documents.inline import strip_tokens
from ..llm.client import LlamaClient
from ..pipeline.runner import translate_chapters
from . import metrics
from .corpus import TestCase


@dataclass
class GroupResult:
    number: int
    source: str
    hypothesis: str
    reference: str
    chrf: float
    length_ratio: float
    latin_ratio: float
    numbers_recall: float | None
    dialogue_ok: bool | None
    memorized: float
    longest_run: int
    untranslated: bool


@dataclass
class TestResult:
    id: str
    work: str
    translator: str
    groups: list[GroupResult]
    chrf: float
    bleu: float
    latin_ratio: float
    numbers_recall: float | None
    dialogue_ok: int
    dialogue_total: int
    memorized_max: float
    longest_run: int
    length_ratio_median: float
    untranslated: int
    seconds: float
    tokens_per_second: float


@dataclass
class EvalReport:
    model: str
    created_at: str
    # Пара корпуса рядом с метрикой: chrF en→ru несопоставим с en→uk, а конфиг
    # переводит по своей паре из конфига.
    source_lang: str
    target_lang: str
    tests: list[TestResult]
    chrf: float
    bleu: float
    latin_ratio: float
    numbers_recall: float | None
    dialogue_ok: int
    dialogue_total: int
    memorized_max: float
    longest_run: int
    length_ratio_median: float
    untranslated: int
    seconds: float
    # Режим сервинга рядом с метрикой: chrF без слотов, ctx и глубины спекуляции —
    # цифра без условия замера, сравнить такие прогоны нельзя.
    serving: dict = field(default_factory=dict)


def _fingerprint(text: str) -> str:
    """Ключ сверки эталона с EPUB: маркеры inline сняты, пробелы схлопнуты."""
    return " ".join(strip_tokens(text).split())


def _require_same_blocks(case_id: str, epub_blocks: list[str], reference: list[str]) -> None:
    """Эталон сверяется с содержимым EPUB, а не только с числом блоков.

    Пачка того же размера в другом порядке или с заменённым абзацем прошла бы
    прежнюю проверку и сравнилась с прежними TXT: chrF стал бы числом, но
    бессмысленным. Отказ — до первого запроса к модели.
    """
    if epub_blocks == reference:
        return
    if len(epub_blocks) != len(reference):
        raise ValueError(f"{case_id}: EPUB дал {len(epub_blocks)} блоков, эталон {len(reference)}")
    index = next(i for i, (epub, txt) in enumerate(zip(epub_blocks, reference)) if epub != txt)
    raise ValueError(
        f"{case_id}: блок {index} EPUB не совпадает с эталоном EN.txt — "
        f"в EPUB «{epub_blocks[index][:80]}», в эталоне «{reference[index][:80]}»"
    )


def evaluate_case(case: TestCase, cfg: Config, client: LlamaClient, progress=print) -> TestResult:
    document = EpubDocument(case.en_epub)
    _require_same_blocks(
        case.id,
        [_fingerprint(text) for chapter in document.chapters for text in chapter.texts()],
        [_fingerprint(text) for text in case.en_blocks],
    )
    stats, chapter_targets = translate_chapters(
        document.chapters, cfg, client=client, tm=None, glossary=None, progress=progress
    )
    hypotheses = [strip_tokens(text) for chapter in chapter_targets for text in chapter]
    if len(hypotheses) != len(case.en_blocks):
        raise ValueError(
            f"{case.id}: EPUB дал {len(hypotheses)} блоков, эталон {len(case.en_blocks)}"
        )

    chrf = metrics.Chrf()
    bleu = metrics.Bleu()
    groups: list[GroupResult] = []
    sources: list[str] = []
    dialogue_ok = 0
    dialogue_total = 0

    for number, (en_indices, ru_indices) in enumerate(case.groups, 1):
        source = " ".join(case.en_blocks[index] for index in en_indices)
        hypothesis = " ".join(hypotheses[index] for index in en_indices)
        reference = " ".join(case.ru_blocks[index] for index in ru_indices)

        chrf.add(hypothesis, reference)
        bleu.add(hypothesis, reference)
        memorized, longest = metrics.memorization(hypothesis, reference)
        numbers = metrics.numbers_recall(source, hypothesis)
        dialogue: bool | None = None
        if metrics.is_dialogue(source):
            dialogue = metrics.dialogue_style_ok(reference, hypothesis)
            dialogue_total += 1
            dialogue_ok += int(dialogue)

        groups.append(
            GroupResult(
                number=number,
                source=source,
                hypothesis=hypothesis,
                reference=reference,
                chrf=_pair_chrf(hypothesis, reference),
                length_ratio=metrics.length_ratio(hypothesis, reference),
                latin_ratio=metrics.latin_ratio(hypothesis),
                numbers_recall=numbers,
                dialogue_ok=dialogue,
                memorized=memorized,
                longest_run=longest,
                untranslated=metrics.normalize(hypothesis) == metrics.normalize(source)
                or metrics.latin_ratio(hypothesis) > 0.5,
            )
        )
        sources.append(source)

    return TestResult(
        id=case.id,
        work=case.work,
        translator=case.translator,
        groups=groups,
        chrf=chrf.score(),
        bleu=bleu.score(),
        latin_ratio=metrics.latin_ratio(" ".join(hypotheses)),
        numbers_recall=metrics.numbers_recall(" ".join(sources), " ".join(hypotheses)),
        dialogue_ok=dialogue_ok,
        dialogue_total=dialogue_total,
        memorized_max=max(group.memorized for group in groups),
        longest_run=max(group.longest_run for group in groups),
        length_ratio_median=statistics.median(group.length_ratio for group in groups),
        untranslated=sum(group.untranslated for group in groups),
        seconds=stats.seconds,
        tokens_per_second=stats.tokens_per_second,
    )


def _pair_chrf(hypothesis: str, reference: str) -> float:
    chrf = metrics.Chrf()
    chrf.add(hypothesis, reference)
    return chrf.score()


def run_eval(cases: list[TestCase], cfg: Config, client: LlamaClient, progress=print) -> EvalReport:
    pairs = list(dict.fromkeys((case.source_lang, case.target_lang) for case in cases))
    if len(pairs) > 1:
        listed = ", ".join(f"{source}→{target}" for source, target in pairs)
        raise ValueError(f"В корпусе разные языковые пары ({listed}) — одной метрикой их не сравнить")
    source_lang, target_lang = pairs[0]
    if (cfg.source_lang, cfg.target_lang) != (source_lang, target_lang):
        raise ValueError(
            f"Эталон {source_lang}→{target_lang}, а конфиг переводит {cfg.source_lang}→{cfg.target_lang}: "
            f"chrF был бы числом, но несопоставимым с прежними отчётами — "
            f"поменяйте пару в конфиге или в манифесте"
        )
    tests: list[TestResult] = []
    for case in cases:
        progress(f"{case.id} {case.work}: {len(case.en_blocks)} блоков, {len(case.groups)} групп")
        tests.append(evaluate_case(case, cfg, client, progress=progress))

    chrf = metrics.Chrf()
    bleu = metrics.Bleu()
    sources: list[str] = []
    hypotheses: list[str] = []
    for test in tests:
        for group in test.groups:
            chrf.add(group.hypothesis, group.reference)
            bleu.add(group.hypothesis, group.reference)
            sources.append(group.source)
            hypotheses.append(group.hypothesis)

    ratios = [group.length_ratio for test in tests for group in test.groups]
    return EvalReport(
        model=cfg.model,
        created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        source_lang=source_lang,
        target_lang=target_lang,
        tests=tests,
        chrf=chrf.score(),
        bleu=bleu.score(),
        latin_ratio=metrics.latin_ratio(" ".join(hypotheses)),
        numbers_recall=metrics.numbers_recall(" ".join(sources), " ".join(hypotheses)),
        dialogue_ok=sum(test.dialogue_ok for test in tests),
        dialogue_total=sum(test.dialogue_total for test in tests),
        memorized_max=max(test.memorized_max for test in tests),
        longest_run=max(test.longest_run for test in tests),
        length_ratio_median=statistics.median(ratios) if ratios else 0.0,
        untranslated=sum(test.untranslated for test in tests),
        seconds=sum(test.seconds for test in tests),
        # Тот же резолвер и тот же оверрайд, что у клиента: eval принудительно
        # сериален (cfg.parallel = 1), и записывать ему слоты профиля — врать о замере.
        serving=serving_record(server_spec(cfg, cfg.model, parallel=cfg.parallel)),
    )


def _serving_line(serving: dict) -> str:
    """Режим сервинга одной строкой — та же, что у команды запуска llama-server."""
    if not serving:
        return ""
    bits = [
        f"ctx {serving.get('ctx')}×{serving.get('parallel')}",
        f"KV {serving.get('kv_type')}",
        f"FA {serving.get('flash_attn')}",
        f"слои {serving.get('gpu_layers')}",
    ]
    if serving.get("draft"):
        bits.append(f"черновик {serving['draft']} n={serving.get('draft_n_max')}")
    if serving.get("extra_args"):
        bits.append(" ".join(serving["extra_args"]))
    return "Сервер: " + ", ".join(bits)


def _percent(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.0f}%"


def _dialogue(ok: int, total: int) -> str:
    return "—" if not total else f"{ok}/{total}"


def format_report(report: EvalReport) -> str:
    lines = [f"Модель: {report.model}", f"Эталон: {report.source_lang}→{report.target_lang}"]
    serving = _serving_line(report.serving)
    if serving:
        lines.append(serving)
    lines += [
        "",
        f"{'Тест':<5}{'Произведение':<26}{'chrF':>6}{'BLEU':>7}{'длина':>7}"
        f"{'латиница':>10}{'числа':>7}{'реплики':>9}{'заимств.':>10}{'без пер.':>9}",
    ]
    for test in report.tests:
        lines.append(
            f"{test.id:<5}{test.work[:25]:<26}{test.chrf:>6.1f}{test.bleu:>7.1f}"
            f"{test.length_ratio_median:>7.2f}{test.latin_ratio * 100:>9.1f}%"
            f"{_percent(test.numbers_recall):>7}{_dialogue(test.dialogue_ok, test.dialogue_total):>9}"
            f"{test.memorized_max * 100:>9.1f}%{test.untranslated:>9}"
        )
    lines.append(
        f"{'Итого':<5}{'':<26}{report.chrf:>6.1f}{report.bleu:>7.1f}"
        f"{report.length_ratio_median:>7.2f}{report.latin_ratio * 100:>9.1f}%"
        f"{_percent(report.numbers_recall):>7}"
        f"{_dialogue(report.dialogue_ok, report.dialogue_total):>9}"
        f"{report.memorized_max * 100:>9.1f}%{report.untranslated:>9}"
    )
    lines.append(
        f"LLM: {report.seconds:.0f} c, групп: {sum(len(test.groups) for test in report.tests)}"
    )
    return "\n".join(lines)


def markdown_report(report: EvalReport) -> str:
    serving = _serving_line(report.serving)
    lines = [
        f"# Оценка перевода: {report.model}",
        "",
        f"Дата: {report.created_at}, эталон: {report.source_lang}→{report.target_lang}",
    ]
    if serving:
        lines += ["", serving]
    lines += [
        "",
        "Эталон — опубликованные переводы: литературный ориентир, а не буквальный. "
        "chrF — основная метрика, BLEU на перефразирующих переводах занижен. "
        "«заимств.» — доля 8-словных n-грамм, совпавших с эталоном (риск запоминания).",
        "",
        "| Тест | Произведение | Переводчик | chrF | BLEU | длина | латиница | числа "
        "| реплики | заимств. | без перевода |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for test in report.tests:
        lines.append(
            f"| {test.id} | {test.work} | {test.translator} | {test.chrf:.1f} | {test.bleu:.1f} "
            f"| {test.length_ratio_median:.2f} | {test.latin_ratio * 100:.1f}% "
            f"| {_percent(test.numbers_recall)} "
            f"| {_dialogue(test.dialogue_ok, test.dialogue_total)} "
            f"| {test.memorized_max * 100:.1f}% | {test.untranslated} |"
        )
    lines.append(
        f"| **Итого** | | | **{report.chrf:.1f}** | **{report.bleu:.1f}** "
        f"| {report.length_ratio_median:.2f} | {report.latin_ratio * 100:.1f}% "
        f"| {_percent(report.numbers_recall)} "
        f"| {_dialogue(report.dialogue_ok, report.dialogue_total)} "
        f"| {report.memorized_max * 100:.1f}% | {report.untranslated} |"
    )
    lines.append("")
    lines.append(f"Время генерации: {report.seconds:.0f} c.")
    return "\n".join(lines)


def report_dict(report: EvalReport) -> dict:
    return asdict(report)
