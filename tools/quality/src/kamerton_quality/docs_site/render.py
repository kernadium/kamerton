"""Accessible static HTML, stable headings and contained local links."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.parse import unquote, urlsplit

from markdown_it import MarkdownIt
from markdown_it.token import Token


@dataclass(frozen=True)
class Heading:
    level: int
    anchor: str
    title: str


_LEVEL_DIRECTIVES = {"guided": "simple", "expert": "expert"}
# A heading that ends with a decision id, such as "(`GRAPH-001`)", is linked by that id.
_DECISION_HEADING = re.compile(r"\(`([A-Z]+(?:-[A-Z]+)*-\d{3})`\)\s*$")
_FENCE_OPEN = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_DIRECTIVE_LINE = re.compile(r"^ {0,3}:::(.*)$")


def heading_slug(title: str) -> str:
    """Stable lowercase heading anchor slug shared by Markdown rendering and section links."""
    return re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-") or "section"


def heading_ids(tokens: list[Token], seen: dict[str, int] | None = None) -> tuple[Heading, ...]:
    counts = {} if seen is None else seen
    headings: list[Heading] = []
    for index, token in enumerate(tokens):
        if token.type != "heading_open":
            continue
        title = tokens[index + 1].content
        decision = _DECISION_HEADING.search(title)
        base = decision.group(1).lower() if decision is not None else heading_slug(title)
        ordinal = counts.get(base, 0)
        counts[base] = ordinal + 1
        anchor = base if not ordinal else f"{base}-{ordinal}"
        token.attrSet("id", anchor)
        headings.append(Heading(int(token.tag[1:]), anchor, title))
    return tuple(headings)


def _next_level(directive: str, active_level: str | None) -> str | None:
    if not directive:
        if active_level is None:
            raise ValueError("unexpected closing ::: block delimiter")
        return None
    if directive not in _LEVEL_DIRECTIVES:
        raise ValueError("unknown documentation block directive: " + directive)
    if active_level is not None:
        raise ValueError("nested explanation level block is forbidden")
    return _LEVEL_DIRECTIVES[directive]


def _update_fence(
    line: str, active_fence: tuple[str, int] | None
) -> tuple[tuple[str, int] | None, bool]:
    if active_fence is not None:
        fence_char, fence_len = active_fence
        closing = re.match(rf"^ {{0,3}}{re.escape(fence_char)}{{{fence_len},}}[ \t]*$", line)
        return (None, True) if closing is not None else (active_fence, True)
    opening = _FENCE_OPEN.match(line)
    if opening is None:
        return None, False
    marker, info = opening.groups()
    if marker[0] == "`" and "`" in info:
        return None, False
    return (marker[0], len(marker)), True


def _split_level_blocks(markdown: str) -> tuple[tuple[str | None, str], ...]:
    segments: list[tuple[str | None, str]] = []
    buffer: list[str] = []
    active_level: str | None = None
    active_fence: tuple[str, int] | None = None
    for line in markdown.splitlines():
        active_fence, in_fence = _update_fence(line, active_fence)
        if in_fence:
            buffer.append(line)
            continue
        directive = _DIRECTIVE_LINE.match(line)
        if directive is not None:
            next_level = _next_level(directive.group(1).strip(), active_level)
            if buffer or active_level is not None:
                segments.append((active_level, "\n".join(buffer)))
                buffer = []
            active_level = next_level
            continue
        buffer.append(line)
    if active_level is not None:
        raise ValueError("unclosed explanation level block: " + active_level)
    if buffer:
        segments.append((None, "\n".join(buffer)))
    return tuple(segments)


def level_segments(markdown: str) -> tuple[tuple[str | None, str], ...]:
    """The Markdown split into shared text (level None) and its guided and expert blocks."""
    return _split_level_blocks(markdown)


def strip_level_directives(markdown: str) -> str:
    """Return page Markdown with explanation-level directive delimiter lines removed."""
    return "\n\n".join(text for _, text in _split_level_blocks(markdown) if text.strip())


def render_markdown(markdown: str) -> tuple[str, tuple[Heading, ...]]:
    renderer = MarkdownIt("commonmark", {"html": False}).enable("table")
    seen: dict[str, int] = {}
    rendered_parts: list[str] = []
    all_headings: list[Heading] = []
    for level, text in _split_level_blocks(markdown):
        if not text.strip():
            continue
        tokens = renderer.parse(text)
        all_headings.extend(heading_ids(tokens, seen))
        fragment = renderer.renderer.render(tokens, renderer.options, {})
        if level is not None:
            fragment = f'<div class="level-block" data-level="{level}">{fragment}</div>\n'
        rendered_parts.append(fragment)
    return "".join(rendered_parts), tuple(all_headings)


class PageLinks(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.links: list[tuple[str, str, str]] = []
        self.ids: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        identity = attributes.get("id")
        if identity is not None:
            if identity in self.ids:
                raise ValueError("page repeats anchor " + identity)
            self.ids.add(identity)
        for name in ("href", "src"):
            value = attributes.get(name)
            if value is not None:
                self.links.append((tag, name, value))


def check_links(documents: dict[str, str], assets: Iterable[str]) -> None:
    parsed: dict[str, PageLinks] = {}
    for name, document in documents.items():
        parser = PageLinks()
        parser.feed(document)
        parsed[name] = parser
    allowed = set(documents) | set(assets)
    for name, parser in parsed.items():
        for tag, attribute, link in parser.links:
            target = urlsplit(link)
            if tag == "a" and attribute == "href" and target.scheme in {"https", "http", "mailto"}:
                continue
            path = unquote(target.path) or name
            if target.scheme or target.netloc or path not in allowed:
                raise ValueError(name + ": link escapes or is missing: " + link)
            if (
                target.fragment
                and path in parsed
                and unquote(target.fragment) not in parsed[path].ids
            ):
                raise ValueError(name + ": link anchor is missing: " + link)
