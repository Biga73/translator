from __future__ import annotations

from dataclasses import dataclass

from ..documents.chunker import Segment
from ..documents.inline import visible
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
    """Замечания по переводу смотрят на видимый текст, а не на строку с маркерами.

    Ответ из одних маркеров (`⟦1⟧⟦/1⟧` вместо `<em>…</em>`) непустой, отличается от
    исходника и по длине меньше его ровно на длину маркеров: на коротком блоке
    отношение не проверяется, и блок проходил как перевод. После сборки из главы
    исчезает узел без текста — а вместе с ним и номер блока для аудита и правки.
    """
    issues: list[Issue] = []
    for segment, target in zip(segments, targets):
        protect = segment.template.literals() if segment.template is not None else ()
        source_text = _normalized(visible(segment.text, protect))
        target_text = _normalized(visible(target or "", protect))
        if not target_text:
            issues.append(Issue(segment.chapter, segment.block, "пустой перевод"))
            continue
        if source_text.casefold() == target_text.casefold():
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
