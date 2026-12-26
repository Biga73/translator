from __future__ import annotations

import re
from dataclasses import dataclass

from bs4 import BeautifulSoup, NavigableString, Tag

TOKEN_RE = re.compile(r"⟦(/?)(\d+)⟧")
# Модели иногда отвечают «похожими» скобками: 〖1〗 или 【1】 вместо ⟦1⟧.
TOKEN_ALIASES = re.compile(r"[〖【](/?)(\d+)[〗】]")
# И ломают закрывающий маркер: ⟦/1⟧ → /1]] или [/1]. Цифра перед слэшем — это
# дробь в скобках ([2/3]), а не сломанный маркер: без этого условия паттерн
# съедал «/3]» и strip_tokens оставлял в книге обрубленный «[2».
MALFORMED_CLOSING = re.compile(r"(?<!\d)\[{0,2}/(\d+)\]{1,2}")
CHUNK_MARKER = re.compile(r"\[\[\d+\]\]")
TOKEN_BRACKETS = re.compile(r"[⟦⟧〖〗【】]")
# Закрывающий маркер сразу за открывающим: внутри ничего не переведается.
EMPTY_PAIR = re.compile(r"⟦(\d+)⟧⟦/\1⟧")
VOID_TAGS = {"br", "img", "hr", "wbr"}
SKIP_TAGS = {"script", "style"}


class InlineMismatch(ValueError):
    pass


def normalize_tokens(text: str) -> str:
    text = TOKEN_ALIASES.sub(
        lambda match: f"⟦{match.group(1)}{match.group(2)}⟧", text
    )
    return MALFORMED_CLOSING.sub(lambda match: f"⟦/{match.group(1)}⟧", text)


@dataclass
class Template:
    text: str
    nodes: dict[int, tuple[str, dict]]
    order: list[tuple[str, int]]

    def sequence(self, translated: str) -> list[tuple[str, int]]:
        normalized = normalize_tokens(translated)
        return [
            (match.group(1), int(match.group(2)))
            for match in TOKEN_RE.finditer(normalized)
        ]

    def is_valid(self, translated: str) -> bool:
        normalized = normalize_tokens(translated)
        if _has_stray_markers(normalized):
            return False
        return self.sequence(normalized) == self.order

    def structural(self) -> set[int]:
        """Маркеры, в которых нечего переводить: void-теги и пустые пары.

        `br`, `img`, закладка `<a id="x"/>` без текста — для модели это шум, и она
        их выбрасывает, не трогая смысл. Потерю такого маркера можно восстановить
        по шаблону; потерю переводимого тега — нет. Пустая пара видна только по
        соседним маркерам в тексте шаблона: в `order` текст между ними не участвует.
        """
        ids = {node_id for node_id, (tag, _) in self.nodes.items() if tag in VOID_TAGS}
        ids |= {int(match.group(1)) for match in EMPTY_PAIR.finditer(self.text)}
        return ids

    def restore_structure(self, translated: str) -> str | None:
        """Вернуть потерянные структурные маркеры на места из шаблона.

        Текст остаётся тем, что дала модель: вставляются только маркеры. Переводимые
        маркеры задают границы участков; внутри участка позиция структурного
        маркера берётся из шаблона пропорционально длине куска перевода — иначе
        `br` из стихов встали бы один за другим в начало блока. Если пропал,
        переставился или оказался лишним хоть один переводимый тег — None: такую
        разметку чинить нечем, блок идёт на повтор.
        """
        text = normalize_tokens(translated)
        if _has_stray_markers(text):
            return None
        structural = self.structural()
        groups: list[tuple[int, list[tuple[int, str]]]] = []
        expected: list[tuple[str, int]] = []
        marks: list[tuple[int, str]] = []
        literal = 0
        cursor = 0
        for match in TOKEN_RE.finditer(self.text):
            literal += match.start() - cursor
            cursor = match.end()
            closing, node_id = match.group(1), int(match.group(2))
            if node_id in structural:
                marks.append((literal, match.group(0)))
                continue
            groups.append((literal, marks))
            expected.append((closing, node_id))
            marks = []
        groups.append((literal + len(self.text) - cursor, marks))

        matches = list(TOKEN_RE.finditer(text))
        if [(match.group(1), int(match.group(2))) for match in matches] != expected:
            return None
        pieces: list[str] = []
        position = 0
        for match in matches:
            pieces.append(text[position : match.start()])
            position = match.end()
        pieces.append(text[position:])

        out: list[str] = []
        for index, piece in enumerate(pieces):
            out.append(_place_markers(piece, *groups[index]))
            if index < len(matches):
                out.append(matches[index].group(0))
        return "".join(out)


def _place_markers(piece: str, width: int, marks: list[tuple[int, str]]) -> str:
    """Вставить структурные маркеры в кусок перевода по месту из шаблона."""
    if not marks:
        return piece
    out: list[str] = []
    taken = 0
    for offset, marker in marks:
        where = round(offset * len(piece) / width) if width else 0
        where = min(len(piece), max(taken, _snap(piece, where)))
        out.append(piece[taken:where])
        out.append(marker)
        taken = where
    out.append(piece[taken:])
    return "".join(out)


def _snap(piece: str, where: int) -> int:
    """Подвинуть место вставки к границе слова.

    Пропорция из шаблона даёт примерно нужный знак; `br` или `img` внутри слова
    видны в книге. Среди пробелов ищется ближайший, при равенстве — ранний.
    """
    if where <= 0 or where >= len(piece):
        return where
    best = where
    gap = len(piece) + 1
    for index, char in enumerate(piece):
        if char != " ":
            continue
        candidate = index + 1
        distance = abs(candidate - where)
        if distance < gap:
            best, gap = candidate, distance
    return best


def reconcile(translated: str, template: Template | None) -> tuple[str, bool]:
    """Ответ модели против шаблона блока: (текст с маркерами, годен ли он).

    Годный ответ возвращается как есть; в ответе с потерянными структурными
    маркерами маркеры ставит эта функция, и блок перестаёт считаться битым.
    """
    text = normalize_tokens(translated)
    if template is None or template.is_valid(text):
        return text, True
    restored = template.restore_structure(text)
    if restored is None:
        return text, False
    return restored, True


def _has_stray_markers(text: str) -> bool:
    without_tokens = TOKEN_RE.sub("", text)
    if TOKEN_BRACKETS.search(without_tokens):
        return True
    if CHUNK_MARKER.search(without_tokens):
        return True
    return bool(MALFORMED_CLOSING.search(without_tokens))


def build_template(element: Tag) -> Template:
    nodes: dict[int, tuple[str, dict]] = {}
    order: list[tuple[str, int]] = []
    parts: list[str] = []
    counter = [0]

    def visit(node: object) -> None:
        if isinstance(node, NavigableString):
            parts.append(re.sub(r"\s+", " ", str(node)))
            return
        if not isinstance(node, Tag) or node.name in SKIP_TAGS:
            return
        counter[0] += 1
        node_id = counter[0]
        nodes[node_id] = (node.name, {key: value for key, value in node.attrs.items()})
        parts.append(f"⟦{node_id}⟧")
        order.append(("", node_id))
        if node.name in VOID_TAGS:
            return
        for child in node.children:
            visit(child)
        parts.append(f"⟦/{node_id}⟧")
        order.append(("/", node_id))

    for child in element.children:
        visit(child)
    return Template(text="".join(parts).strip(), nodes=nodes, order=order)


def strip_tokens(text: str) -> str:
    cleaned = normalize_tokens(text)
    cleaned = TOKEN_RE.sub("", cleaned)
    cleaned = CHUNK_MARKER.sub("", cleaned)
    cleaned = TOKEN_BRACKETS.sub("", cleaned)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def _append(target: Tag | None, nodes: list, item: object) -> None:
    if target is None:
        nodes.append(item)
    else:
        target.append(item)


def rebuild(translated: str, template: Template, soup: BeautifulSoup) -> list:
    translated = normalize_tokens(translated)
    if not template.is_valid(translated):
        raise InlineMismatch("маркеры inline-разметки потеряны или переставлены")

    nodes: list = []
    stack: list[Tag] = []
    position = 0
    for match in TOKEN_RE.finditer(translated):
        text = translated[position : match.start()]
        if text:
            _append(stack[-1] if stack else None, nodes, text)
        closing, node_id = match.group(1), int(match.group(2))
        if closing:
            if not stack:
                raise InlineMismatch("закрывающий маркер без открывающего")
            stack.pop()
        else:
            tag_name, attrs = template.nodes[node_id]
            new_tag = soup.new_tag(
                tag_name,
                attrs={key: list(value) if isinstance(value, list) else value for key, value in attrs.items()},
            )
            _append(stack[-1] if stack else None, nodes, new_tag)
            if tag_name not in VOID_TAGS:
                stack.append(new_tag)
        position = match.end()

    tail = translated[position:]
    if tail:
        _append(stack[-1] if stack else None, nodes, tail)
    if stack:
        raise InlineMismatch("незакрытые inline-теги")
    return nodes
