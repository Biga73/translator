from __future__ import annotations

import re
from collections.abc import Iterable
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
# Порядок важен: длинная форма прячется первой, иначе от «[[1]]» останется
# огрызок, который следующий паттерн примет за маркер.
MARKER_SHAPES = (TOKEN_RE, TOKEN_ALIASES, CHUNK_MARKER, MALFORMED_CLOSING, TOKEN_BRACKETS)
VOID_TAGS = {"br", "img", "hr", "wbr"}
SKIP_TAGS = {"script", "style"}


def _marker_shapes(text: str) -> list[str]:
    """Все куски текста, похожие на служебные маркеры, от длинных к коротким."""
    found: list[str] = []
    taken: list[tuple[int, int]] = []
    for pattern in MARKER_SHAPES:
        for match in pattern.finditer(text):
            span = match.span()
            if any(span[0] < end and span[1] > start for start, end in taken):
                continue
            taken.append(span)
            found.append(match.group(0))
    return sorted(found, key=len, reverse=True)


def leftover_markers(source: str, target: str) -> bool:
    """В переводе есть маркероподобный кусок, которого в исходнике блока не было.

    «[[1]]» в англоязычной статье — номер сноски: перевод обязан его сохранить, и
    считать это огрызком протокола нельзя. Тот же кусок в блоке, где исходник был
    без скобок, — след транспорта. Различает их только сравнение с исходником,
    поэтому проверка живёт рядом с протоколом, а не в каждом потребителе.
    """
    known: dict[str, int] = {}
    for shape in _marker_shapes(source):
        known[shape] = known.get(shape, 0) + 1
    seen: dict[str, int] = {}
    for shape in _marker_shapes(target):
        seen[shape] = seen.get(shape, 0) + 1
        if seen[shape] > known.get(shape, 0):
            return True
    return False



class InlineMismatch(ValueError):
    pass


def normalize_tokens(text: str) -> str:
    text = TOKEN_ALIASES.sub(
        lambda match: f"⟦{match.group(1)}{match.group(2)}⟧", text
    )
    return MALFORMED_CLOSING.sub(lambda match: f"⟦/{match.group(1)}⟧", text)


def literal_markers(text: str, ids: Iterable[int]) -> tuple[str, ...]:
    """Куски самого текста, похожие на служебные маркеры: [[1]], ⟦2⟧, 【1】.

    Транспортный протокол не различает наш маркер и такую же запись в прозе: для
    `is_valid` библиографическая ссылка «[[1]]» — лишний маркер, блок уходит на
    повтор, а после неудачи `strip_tokens` вычёркивает её из книги. Зная, что
    текст носит сам блок, её можно беречь: маркером остаётся только то, что
    объявлено шаблоном.
    """
    declared = set(ids)
    rest = TOKEN_RE.sub(
        lambda match: "" if int(match.group(2)) in declared else match.group(0), text
    )
    return tuple(_marker_shapes(rest))


def shield(text: str, items: Iterable[str]) -> tuple[str, dict[str, str]]:
    """Спрятать маркероподобные литералы за недостижимыми в тексте метками."""
    mapping: dict[str, str] = {}
    for item in items:
        if item not in text:
            continue
        key = f"\x00{len(mapping)}\x00"
        mapping[key] = item
        text = text.replace(item, key)
    return text, mapping


def unshield(text: str, mapping: dict[str, str]) -> str:
    for key, item in mapping.items():
        text = text.replace(key, item)
    return text


def visible(text: str, protect: Iterable[str] = ()) -> str:
    """Видимая часть блока: без служебных маркеров — то, что читатель увидит в книге."""
    return strip_tokens(text, protect)


@dataclass
class Template:
    text: str
    nodes: dict[int, tuple[str, dict]]
    order: list[tuple[str, int]]

    def ids(self) -> Iterable[int]:
        """Номера узлов, объявленные шаблоном: транспортом считаются только они."""
        return self.nodes

    def literals(self) -> tuple[str, ...]:
        """Маркероподобные куски самого блока: [[1]], ⟦2⟧, 【1】 — не наши маркеры."""
        return literal_markers(self.text, self.ids())

    def transport(self, translated: str) -> tuple[str, list[tuple[str, int]]]:
        """(ответ со спрятанными литералами и в канонических скобках, последовательность маркеров)."""
        clean, _ = shield(translated, self.literals())
        normalized = normalize_tokens(clean)
        sequence = [
            (match.group(1), int(match.group(2)))
            for match in TOKEN_RE.finditer(normalized)
        ]
        return normalized, sequence

    def canonical(self, translated: str) -> str:
        """Ответ целиком, но с починенными огрызками наших маркеров; чужие скобки целы."""
        items = self.literals()
        clean, mapping = shield(translated, items)
        return unshield(normalize_tokens(clean), mapping)

    def sequence(self, translated: str) -> list[tuple[str, int]]:
        return self.transport(translated)[1]

    def is_valid(self, translated: str) -> bool:
        normalized, sequence = self.transport(translated)
        if _has_stray_markers(normalized):
            return False
        return sequence == self.order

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
        items = self.literals()
        clean, mapping = shield(translated, items)
        text = normalize_tokens(clean)
        if _has_stray_markers(text):
            return None
        structural = self.structural()
        groups: list[tuple[int, list[tuple[int, str]]]] = []
        expected: list[tuple[str, int]] = []
        marks: list[tuple[int, str]] = []
        literal = 0
        cursor = 0
        template, _ = shield(self.text, items)
        for match in TOKEN_RE.finditer(template):
            literal += match.start() - cursor
            cursor = match.end()
            closing, node_id = match.group(1), int(match.group(2))
            if node_id in structural:
                marks.append((literal, match.group(0)))
                continue
            groups.append((literal, marks))
            expected.append((closing, node_id))
            marks = []
        groups.append((literal + len(template) - cursor, marks))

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
        return unshield("".join(out), mapping)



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
    text = template.canonical(translated) if template else normalize_tokens(translated)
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


def strip_tokens(text: str, protect: Iterable[str] = ()) -> str:
    """Убрать служебные маркеры.

    `protect` — маркероподобные куски самого блока (`[[1]]` в сноске, `【1】`):
    маркерами они не были, и вычёркивать их из книги нельзя.
    """
    text, mapping = shield(text, protect)
    cleaned = normalize_tokens(text)
    cleaned = TOKEN_RE.sub("", cleaned)
    cleaned = CHUNK_MARKER.sub("", cleaned)
    cleaned = TOKEN_BRACKETS.sub("", cleaned)
    return unshield(re.sub(r"\s{2,}", " ", cleaned).strip(), mapping)


def _append(target: Tag | None, nodes: list, item: object) -> None:
    if target is None:
        nodes.append(item)
    else:
        target.append(item)


def rebuild(translated: str, template: Template, soup: BeautifulSoup) -> list:
    translated = template.canonical(translated)
    if not template.is_valid(translated):
        raise InlineMismatch("маркеры inline-разметки потеряны или переставлены")

    nodes: list = []
    stack: list[Tag] = []
    position = 0
    for match in TOKEN_RE.finditer(translated):
        node_id = int(match.group(2))
        if node_id not in template.nodes:
            # Маркероподобный кусок исходника, а не узел шаблона: остаётся текстом.
            continue
        text = translated[position : match.start()]
        if text:
            _append(stack[-1] if stack else None, nodes, text)
        closing = match.group(1)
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
