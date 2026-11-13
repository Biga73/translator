from __future__ import annotations

import re
from dataclasses import dataclass

from bs4 import BeautifulSoup, NavigableString, Tag

TOKEN_RE = re.compile(r"⟦(/?)(\d+)⟧")
VOID_TAGS = {"br", "img", "hr", "wbr"}
SKIP_TAGS = {"script", "style"}


class InlineMismatch(ValueError):
    pass


@dataclass
class Template:
    text: str
    nodes: dict[int, tuple[str, dict]]
    order: list[tuple[str, int]]

    def sequence(self, translated: str) -> list[tuple[str, int]]:
        return [(match.group(1), int(match.group(2))) for match in TOKEN_RE.finditer(translated)]

    def is_valid(self, translated: str) -> bool:
        if _has_stray_markers(translated):
            return False
        return self.sequence(translated) == self.order


def _has_stray_markers(text: str) -> bool:
    without_tokens = TOKEN_RE.sub("", text)
    return "⟦" in without_tokens or "⟧" in without_tokens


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
    cleaned = TOKEN_RE.sub("", text).replace("⟦", "").replace("⟧", "")
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def _append(target: Tag | None, nodes: list, item: object) -> None:
    if target is None:
        nodes.append(item)
    else:
        target.append(item)


def rebuild(translated: str, template: Template, soup: BeautifulSoup) -> list:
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
