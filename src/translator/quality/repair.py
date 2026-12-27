from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from ..documents.epub import Chapter
from ..documents.loader import element_text
from .audit import VARIANT_KIND, normalized_text

STRUCTURE_KINDS = {"структура"}
SKIP_NO_SNIPPET = "в замечании нет фрагмента исходника"
SKIP_TEXT_MISMATCH = "текст блока не совпал с отчётом"
SKIP_BAD_ADDRESS = "главы или абзаца с таким номером нет"


@dataclass
class RepairTarget:
    chapter: int
    block: int
    text: str


@dataclass
class Report:
    """Отчёт аудита глазами правки: замечания и следы книг, по которым он снят.

    Полям `*_sha256` доверяем только когда они есть: отчёты прежних версий их не
    записывали, и такой JSON остаётся проверяемым по тексту блока.
    """

    findings: list[dict] = field(default_factory=list)
    source: str = ""
    output: str = ""
    source_sha256: str = ""
    output_sha256: str = ""


def load_report(path: str | Path) -> Report:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: ожидался отчёт audit с полем findings")
    findings = data.get("findings")
    if not isinstance(findings, list):
        raise ValueError(f"{path}: ожидался отчёт audit с полем findings")
    return Report(
        findings=[finding for finding in findings if isinstance(finding, dict)],
        source=str(data.get("source") or ""),
        output=str(data.get("output") or ""),
        source_sha256=str(data.get("source_sha256") or ""),
        output_sha256=str(data.get("output_sha256") or ""),
    )


def report_mismatch(report: Report, source_sha256: str, output_sha256: str) -> str:
    """Почему отчёт снят не с этих байтов книги; пустая строка — расхождений нет.

    Число глав и блоков совпадает у двух разных редакций, поэтому сверка суммой —
    единственное, что отличает устаревший отчёт от свежего.
    """
    if report.source_sha256 and source_sha256 and report.source_sha256 != source_sha256:
        return "исходник изменён после аудита"
    if report.output_sha256 and output_sha256 and report.output_sha256 != output_sha256:
        return "файл перевода изменён после аудита"
    return ""


def select_findings(
    findings: list[dict],
    severity: str = "error",
    kinds: str | None = None,
) -> list[dict]:
    allowed_severity = {"error"} if severity == "error" else {"error", "warning"}
    allowed_kinds = {item.strip() for item in kinds.split(",")} if kinds else None
    selected: list[dict] = []
    seen: set[tuple[int, int]] = set()
    for finding in findings:
        if finding.get("severity", "error") not in allowed_severity:
            continue
        kind = str(finding.get("kind") or "")
        if kind in STRUCTURE_KINDS:
            continue
        # «Названо иначе» — не дефект блока: память даёт личности два написания,
        # и повторный вопрос модели вернёт то же самое, добавив прогону времени.
        if kind == VARIANT_KIND:
            continue
        if allowed_kinds and kind not in allowed_kinds:
            continue
        chapter = int(finding.get("chapter", -1))
        block = int(finding.get("block", -1))
        if chapter < 0 or block < 0 or (chapter, block) in seen:
            continue
        seen.add((chapter, block))
        selected.append(finding)
    return selected


def collect_sources(
    chapters: list[Chapter],
    findings: list[dict],
    require_snippet: bool = True,
) -> tuple[list[RepairTarget], dict[str, int]]:
    """Исходники блоков для правки и причины, по которым остальные адреса отброшены.

    Отчёт указывает блок числами `(глава, абзац)`, и эти числа теряют смысл, как
    только книга пересобралась: правка по такому отчёту перезаписала бы чужой
    абзац. Поэтому адрес принимается вместе с текстом — фрагментом исходника из
    замечания, который обязан стоять в начале блока. `require_snippet=False`
    берёт блоки по одним числам: это сознательный выбор человека со своим JSON
    (флаг `--trust-addressing`).
    """
    targets: list[RepairTarget] = []
    seen: set[tuple[int, int]] = set()
    skipped: dict[str, int] = {}

    def drop(reason: str) -> None:
        skipped[reason] = skipped.get(reason, 0) + 1

    for finding in findings:
        chapter = int(finding.get("chapter", -1))
        block = int(finding.get("block", -1))
        if chapter < 0 or block < 0 or (chapter, block) in seen:
            continue
        if chapter >= len(chapters) or block >= len(chapters[chapter].elements):
            drop(SKIP_BAD_ADDRESS)
            continue
        snippet = str(finding.get("source") or "")
        wanted = normalized_text(snippet[:-1] if snippet.endswith("…") else snippet)
        if require_snippet:
            if not wanted:
                drop(SKIP_NO_SNIPPET)
                continue
            actual = normalized_text(element_text(chapters[chapter].elements[block]))
            if not actual.startswith(wanted):
                drop(SKIP_TEXT_MISMATCH)
                continue
        seen.add((chapter, block))
        targets.append(
            RepairTarget(
                chapter=chapter,
                block=block,
                text=chapters[chapter].texts()[block],
            )
        )
    return targets, skipped
