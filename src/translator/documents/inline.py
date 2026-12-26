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
