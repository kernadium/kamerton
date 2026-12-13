"""Reviewed HTML page fragments, held to a closed tag and attribute vocabulary.

A fragment starts with ``<!-- page: {...} -->`` (title, summary and optionally layout), followed
by the page body. Raw HTML is allowed because the fragments are reviewed sources, but only the
component vocabulary below: no scripts, no event handlers, no frames and no remote links.
"""

from __future__ import annotations

import json
import re
from html.parser import HTMLParser
from pathlib import Path

from .navigation import place_of_slug
from .pages import Page

_HEADER = re.compile(r"\A<!--\s*page:\s*(\{.*?\})\s*-->\n", re.DOTALL)
_HEADER_FIELDS = frozenset({"title", "summary", "layout"})
_PROSE_TAGS = frozenset(
    {
        "a", "abbr", "aside", "b", "blockquote", "br", "caption", "code", "data", "dd", "del",
        "details", "div", "dl", "dt", "em", "figcaption", "figure", "h2", "h3", "h4", "header",
        "h1", "hr", "i", "kbd", "li", "mark", "noscript", "ol", "p", "pre", "s", "section", "small",
        "span", "strong", "sub", "summary", "sup", "table", "tbody", "td", "tfoot", "th",
        "thead", "tr", "u", "ul", "var",
    }
)  # fmt: skip
_SVG_TAGS = frozenset(
    {"svg", "g", "path", "circle", "rect", "line", "polyline", "polygon", "text", "tspan",
     "defs", "lineargradient", "stop", "title", "ellipse", "marker", "use"}
)  # fmt: skip
_ATTRIBUTES = frozenset(
    {
        "class", "id", "href", "title", "role", "scope", "colspan", "rowspan", "value", "open",
        "style", "lang", "dir", "width", "height", "viewbox", "d", "x", "y", "x1", "x2", "y1",
        "y2", "cx", "cy", "r", "rx", "ry", "fill", "stroke", "stroke-width", "stroke-linecap",
        "stroke-linejoin", "stroke-dasharray", "opacity", "transform", "points", "offset",
        "stop-color", "text-anchor", "font-size", "font-weight", "xmlns", "pathlength",
        "focusable", "tabindex", "datetime", "start", "type", "markerwidth", "markerheight",
        "refx", "refy", "orient", "gradientunits",
    }
)  # fmt: skip
_ARIA_OR_DATA = re.compile(r"(?:aria|data)-[a-z0-9-]+")
_LINK_ATTRIBUTES = ("href",)


class _Vocabulary(HTMLParser):
    def __init__(self, name: str) -> None:
        super().__init__(convert_charrefs=True)
        self.name = name

    def _refuse(self, reason: str) -> None:
        line, column = self.getpos()
        raise ValueError(f"{self.name}:{line}:{column}: {reason}")

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag not in _PROSE_TAGS and tag not in _SVG_TAGS:
            self._refuse("element outside the page vocabulary: <" + tag + ">")
        for attribute, value in attrs:
            if attribute not in _ATTRIBUTES and _ARIA_OR_DATA.fullmatch(attribute) is None:
                self._refuse(f"attribute outside the page vocabulary: {tag} {attribute}")
            if attribute in _LINK_ATTRIBUTES and (value or "").strip().lower().startswith(
                ("javascript:", "data:", "//")
            ):
                self._refuse("link outside the site or to a script: " + (value or ""))

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)


def check_vocabulary(name: str, body: str) -> None:
    """Refuse any element or attribute outside the reviewed component vocabulary."""
    parser = _Vocabulary(name)
    parser.feed(body)
    parser.close()


def fragment_pages(source: Path) -> tuple[Page, ...]:
    """Every ``*.html`` fragment below ``source``, checked and placed by the table of contents."""
    pages: list[Page] = []
    for path in sorted(source.glob("*.html")):
        text = path.read_text(encoding="utf-8")
        header = _HEADER.match(text)
        if header is None:
            raise ValueError("page fragment lacks its <!-- page: {...} --> header: " + path.name)
        record = json.loads(header.group(1))
        if (
            not isinstance(record, dict)
            or not {"title", "summary"} <= set(record) <= _HEADER_FIELDS
            or any(not isinstance(value, str) or not value for value in record.values())
        ):
            raise ValueError("page fragment metadata is incomplete: " + path.name)
        body = text[header.end() :]
        check_vocabulary(path.name, body)
        pages.append(
            Page(
                path.stem,
                record["title"],
                place_of_slug(path.stem),
                record["summary"],
                "",
                fragment=body,
                layout=record.get("layout", "doc"),
            )
        )
    return tuple(pages)
