from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .inline import Template

_MARKER = re.compile(r"(?m)^[ \t]*\[\[(\d+)\]\][ \t]*")
# Транспортный маркер стоит в начале строки: так его печатает `format_chunk` и
# так же его просят сохранить в `chunk_user_prompt`. Литерал «[[1]]» серединой
# строки — номер сноски или индекс, а не протокол: без привязки к началу строки
# блок с такой ссылкой нельзя было перевести в принципе (ответ не разбирался,
# фолбэк переводил блок, а валидатор отвергал перевод за маркер внутри).
# Ответ одной строкой теперь тоже не разбирается и уходит на фолбэк по одному
# блоку: медленнее, но свободный поиск разложил бы переводы чужих блоков по
# нашим, если в тексте встретился бы такой же литерал.
MAX_LEAD_CHARS = 60
# Преамбула («Вот перевод:») короткая и кончается на маркере. Если до первого
# маркера целая фраза, модель сдвинула нумерацию: брать такой ответ значит
# развести переводы по чужим блокам, поэтому он уходит на фолбэк.


@dataclass(frozen=True)
class Segment:
    chapter: int
    block: int
    text: str
    template: "Template | None" = None


def chunk_indices(
    indices: list[int],
    segments: list[Segment],
    max_chars: int,
    max_blocks: int,
) -> list[list[int]]:
    if max_chars <= 0 or max_blocks <= 0:
        raise ValueError("max_chars и max_blocks должны быть положительными")
    chunks: list[list[int]] = []
    current: list[int] = []
    size = 0
    for index in indices:
        length = len(segments[index].text)
        if current and (size + length > max_chars or len(current) >= max_blocks):
            chunks.append(current)
            current = []
            size = 0
        current.append(index)
        size += length
    if current:
        chunks.append(current)
    return chunks


def format_chunk(indices: list[int], segments: list[Segment]) -> str:
    return "\n".join(f"[[{position}]] {segments[index].text}" for position, index in enumerate(indices, 1))


def parse_marked(text: str, expected: int) -> list[str] | None:
    """Разобрать ответ чанка по маркерам в начале строк.

    None означает «чанк не разобран» — тогда каждый блок спрашивают отдельно.
    """
    matches = list(_MARKER.finditer(text))
    if not matches:
        return None
    if len(text[: matches[0].start()].strip()) > MAX_LEAD_CHARS:
        return None
    result: dict[int, str] = {}
    for position, match in enumerate(matches):
        number = int(match.group(1))
        end = matches[position + 1].start() if position + 1 < len(matches) else len(text)
        if number in result:
            return None
        result[number] = text[match.end() : end].strip()
    if set(result) != set(range(1, expected + 1)):
        return None
    if any(not value for value in result.values()):
        return None
    return [result[number] for number in range(1, expected + 1)]
