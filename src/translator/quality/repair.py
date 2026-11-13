from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ..documents.epub import Chapter

STRUCTURE_KINDS = {"структура"}


@dataclass
class RepairTarget:
    chapter: int
    block: int
    text: str


def load_findings(path: str | Path) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    findings = data.get("findings") if isinstance(data, dict) else None
    if not isinstance(findings, list):
        raise ValueError(f"{path}: ожидался отчёт audit с полем findings")
    return [finding for finding in findings if isinstance(finding, dict)]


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
        if allowed_kinds and kind not in allowed_kinds:
            continue
        chapter = int(finding.get("chapter", -1))
        block = int(finding.get("block", -1))
        if chapter < 0 or block < 0 or (chapter, block) in seen:
            continue
        seen.add((chapter, block))
        selected.append(finding)
    return selected


def collect_sources(chapters: list[Chapter], findings: list[dict]) -> list[RepairTarget]:
    targets: list[RepairTarget] = []
    seen: set[tuple[int, int]] = set()
    for finding in findings:
        chapter = int(finding.get("chapter", -1))
        block = int(finding.get("block", -1))
        if chapter < 0 or block < 0 or (chapter, block) in seen:
            continue
        if chapter >= len(chapters) or block >= len(chapters[chapter].elements):
            continue
        seen.add((chapter, block))
        targets.append(
            RepairTarget(
                chapter=chapter,
                block=block,
                text=chapters[chapter].texts()[block],
            )
        )
    return targets
