from __future__ import annotations

from dataclasses import dataclass

from ..documents.chunker import Segment
from ..verbatim import is_verbatim

MIN_RATIO = 0.4
MAX_RATIO = 3.0
MIN_LENGTH_FOR_RATIO = 40


@dataclass
class Issue:
    chapter: int
    block: int
    message: str

    def format(self) -> str:
        return f"гл. {self.chapter + 1}, абзац {self.block + 1}: {self.message}"


def _normalized(text: str) -> str:
    return " ".join(text.split())


def check(
    segments: list[Segment],
    targets: list[str | None],
    min_ratio: float = MIN_RATIO,
    max_ratio: float = MAX_RATIO,
    keep: tuple[str, ...] = (),
) -> list[Issue]:
    issues: list[Issue] = []
    for segment, target in zip(segments, targets):
        if target is None or not target.strip():
            issues.append(Issue(segment.chapter, segment.block, "пустой перевод"))
            continue
        source_text = _normalized(segment.text)
        target_text = _normalized(target)
        if source_text.lower() == target_text.lower():
            if is_verbatim(source_text, keep):
                continue
            issues.append(Issue(segment.chapter, segment.block, "не переведено (совпадает с исходником)"))
            continue
        ratio = len(target_text) / max(1, len(source_text))
        if len(source_text) < MIN_LENGTH_FOR_RATIO:
            continue
        if ratio < min_ratio:
            issues.append(Issue(segment.chapter, segment.block, f"слишком короткий перевод (x{ratio:.2f})"))
        elif ratio > max_ratio:
            issues.append(Issue(segment.chapter, segment.block, f"слишком длинный перевод (x{ratio:.2f})"))
    return issues
