"""The page shell around every body: sidebar, breadcrumbs, contents, pager, anchors and hero."""

from __future__ import annotations

import html
import re
from collections.abc import Sequence

from .navigation import GROUPS, Place
from .pages import Page

ICONS = {  # 24 x 24 line icons, stroke currentColor
    "menu": '<path d="M4 6h16M4 12h16M4 18h16"/>',
    "search": '<circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/>',
    "sun": (
        '<circle cx="12" cy="12" r="4"/>'
        '<path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41'
        'M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/>'
    ),
    "moon": '<path d="M20.99 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.79 9.8z"/>',
    "compass": '<circle cx="12" cy="12" r="9"/><path d="m15.5 8.5-2 5-5 2 2-5z"/>',
    "network": (
        '<circle cx="5" cy="6" r="2"/><circle cx="5" cy="18" r="2"/>'
        '<circle cx="19" cy="12" r="2"/><circle cx="12" cy="12" r="2"/>'
        '<path d="M7 6.8 10.2 11M7 17.2l3.2-4.2M14 12h3"/>'
    ),
    "binary": (
        '<rect x="14" y="14" width="4" height="6" rx="2"/>'
        '<rect x="6" y="4" width="4" height="6" rx="2"/>'
        '<path d="M6 20h4M14 10h4M6 14h2v6M14 4h2v6"/>'
    ),
    "cpu": (
        '<rect x="5" y="5" width="14" height="14" rx="2"/>'
        '<rect x="9" y="9" width="6" height="6" rx="1"/>'
        '<path d="M9 2v3M15 2v3M9 19v3M15 19v3M2 9h3M2 15h3M19 9h3M19 15h3"/>'
    ),
    "boxes": (
        '<path d="M3 7.5 12 3l9 4.5-9 4.5z"/><path d="M3 7.5v9L12 21l9-4.5v-9"/>'
        '<path d="M12 12v9"/>'
    ),
    "gauge": '<path d="M12 14l4-4"/><path d="M3.34 19a10 10 0 1 1 17.32 0"/>',
    "book": (
        '<path d="M4 19.5V5a2 2 0 0 1 2-2h14v16H6.5A2.5 2.5 0 0 0 4 21.5v0A2.5 2.5 0 0 0 6.5 24"/>'
        '<path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/>'
    ),
    "chev-right": '<path d="m9 18 6-6-6-6"/>',
    "chev-left": '<path d="m15 18-6-6 6-6"/>',
    "copy": (
        '<rect x="9" y="9" width="12" height="12" rx="2"/>'
        '<path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>'
    ),
    "check": '<path d="M20 6 9 17l-5-5"/>',
    "file": (
        '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>'
        '<path d="M14 2v6h6"/>'
    ),
    "list": '<path d="M8 6h13M8 12h13M8 18h13M3 6h.01M3 12h.01M3 18h.01"/>',
    "link": (
        '<path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71"/>'
        '<path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71"/>'
    ),
}  # fmt: skip
_LOGO = (
    '<svg viewBox="0 0 32 32" width="26" height="26" aria-hidden="true"><defs>'
    '<linearGradient id="lg-{n}" x1="0" y1="0" x2="1" y2="1">'
    '<stop offset="0" stop-color="#8b5cf6"/><stop offset=".55" stop-color="#3b82f6"/>'
    '<stop offset="1" stop-color="#06b6d4"/></linearGradient></defs>'
    '<rect x="1" y="1" width="30" height="30" rx="9" fill="url(#lg-{n})"/>'
    '<g fill="none" stroke="#fff" stroke-width="1.6" stroke-linecap="round" opacity=".95">'
    '<path d="M9 10.5c4 0 5 5.5 7 5.5s3-5.5 7-5.5M9 21.5c4 0 5-5.5 7-5.5s3 5.5 7 5.5"/></g>'
    '<g fill="#fff"><circle cx="9" cy="10.5" r="2"/><circle cx="9" cy="21.5" r="2"/>'
    '<circle cx="16" cy="16" r="2.3"/><circle cx="23" cy="10.5" r="2"/>'
    '<circle cx="23" cy="21.5" r="2"/></g></svg>'
)
_HEADING = re.compile(r"<h([23])\b([^>]*)>(.*?)</h\1>", re.DOTALL)
_ID = re.compile(r'\bid="([^"]+)"')
_TOC_MINIMUM = 2


def icon(name: str, cls: str = "icon") -> str:
    return (
        f'<svg class="{cls} i-{name}" viewBox="0 0 24 24" width="18" height="18" fill="none" '
        'stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" '
        f'aria-hidden="true">{ICONS[name]}</svg>'
    )


def logo(suffix: str) -> str:
    return _LOGO.replace("{n}", suffix)


def logo_file() -> str:
    """The logo as a standalone SVG file for the browser tab."""
    return '<svg xmlns="http://www.w3.org/2000/svg"' + logo("f")[4:] + "\n"


def strip_tags(text: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", text)).strip()


def sidebar(table: Sequence[Place], titles: dict[str, str], current: str) -> str:
    groups: list[str] = []
    for group, group_icon in GROUPS:
        items: list[str] = []
        subgroup = ""
        for place in (entry for entry in table if entry.group == group):
            if place.subgroup and place.subgroup != subgroup:
                items.append(
                    f'<li class="nav-sub" aria-hidden="true">{html.escape(place.subgroup)}</li>'
                )
            subgroup = place.subgroup
            here = ' aria-current="page"' if place.slug == current else ""
            label = html.escape(place.nav_title or titles[place.slug])
            items.append(f'<li><a href="{place.slug}.html"{here}>{label}</a></li>')
        groups.append(
            f'<div class="nav-group"><p class="nav-title">{icon(group_icon, "icon nav-ico")}'
            f"{html.escape(group)}</p><ul>{''.join(items)}</ul></div>"
        )
    return "\n".join(groups)


def breadcrumbs(page: Page) -> str:
    separator = icon("chev-right", "icon crumb-sep")
    return (
        '<nav class="crumbs" aria-label="Breadcrumb"><ol><li><a href="index.html">Docs</a></li>'
        f"<li>{separator}<span>{html.escape(page.section)}</span></li>"
        f'<li>{separator}<span aria-current="page">{html.escape(page.title)}</span></li></ol></nav>'
    )


def _pager_card(page: Page, direction: str) -> str:
    label = "Previous" if direction == "prev" else "Next"
    arrow = icon("chev-left" if direction == "prev" else "chev-right", "icon pager-ico")
    text = f"{arrow}{label}" if direction == "prev" else f"{label}{arrow}"
    return (
        f'<a class="pager-card pager-{direction}" href="{page.slug}.html" rel="{direction}">'
        f'<span class="pager-label">{text}</span>'
        f'<span class="pager-title">{html.escape(page.title)}</span>'
        f'<span class="pager-section">{html.escape(page.section)}</span></a>'
    )


def pager(ordered_pages: Sequence[Page], index: int) -> str:
    previous = _pager_card(ordered_pages[index - 1], "prev") if index > 0 else "<span></span>"
    following = (
        _pager_card(ordered_pages[index + 1], "next")
        if index + 1 < len(ordered_pages)
        else "<span></span>"
    )
    return f'<nav class="pager" aria-label="Previous and next pages">{previous}{following}</nav>'


def anchor_headings(body: str) -> tuple[str, tuple[tuple[int, str, str], ...]]:
    """Give each h2/h3 with an id a link to itself; return the body and its contents entries."""
    entries: list[tuple[int, str, str]] = []

    def replace(match: re.Match[str]) -> str:
        level, attributes, inner = match.groups()
        identity = _ID.search(attributes)
        if identity is None:
            return match.group(0)
        text = strip_tags(inner)
        if 'data-toc="no"' not in attributes:
            entries.append((int(level), identity.group(1), text))
        label = html.escape(text, quote=True)
        return (
            f'<h{level}{attributes}>{inner}<a class="h-anchor" href="#{identity.group(1)}" '
            f'aria-label="Link to {label}">{icon("link")}</a></h{level}>'
        )

    return _HEADING.sub(replace, body), tuple(entries)


def contents(entries: Sequence[tuple[int, str, str]]) -> str:
    if len(entries) < _TOC_MINIMUM:
        return ""
    items = "\n".join(
        f'<li class="toc-l{level}"><a href="#{anchor}" data-toc-link>{html.escape(text)}</a></li>'
        for level, anchor, text in entries
    )
    return (
        '<aside class="toc" aria-label="On this page"><div class="toc-inner">'
        f'<p class="toc-title">{icon("list")}On this page</p><div class="toc-track">'
        f'<span class="toc-marker" aria-hidden="true"></span><ol>{items}</ol></div>'
        '<a class="toc-top" href="#main">Back to top</a></div></aside>'
    )


def level_note(body: str) -> str:
    if 'data-level="simple"' not in body and 'data-level="expert"' not in body:
        return ""
    return (
        '<p class="level-note"><span class="badge badge-level">Both levels</span><span>This page '
        "has a <strong>Guided</strong> and an <strong>Expert</strong> explanation. Switch in the "
        "header; your choice applies to the whole site.</span></p>"
    )


def article(page: Page, body: str, pager_html: str) -> str:
    if page.layout == "home":
        return f'<div class="home">{body}</div>'
    summary = f'<p class="doc-summary">{html.escape(page.summary)}</p>' if page.summary else ""
    return (
        f'<article class="doc">{breadcrumbs(page)}<header class="doc-head">'
        f'<p class="doc-eyebrow">{html.escape(page.section)}</p><h1>{html.escape(page.title)}</h1>'
        f'{summary}{level_note(body)}</header><div class="prose">{body}</div>{pager_html}</article>'
    )


def hero_network() -> str:
    """A deterministic layered network; its pulses are animated, except under reduced motion."""
    columns = (
        (70, 3, "Input"),
        (200, 5, "Block"),
        (330, 5, "Block"),
        (460, 5, "Block"),
        (570, 2, "Output"),
    )
    height = 440
    points = []
    for across, count, _ in columns:
        gap = 300 / max(count - 1, 1)
        top = (height - 40) / 2 - gap * (count - 1) / 2
        points.append([(across, round(top + index * gap, 1)) for index in range(count)])
    edges, flows, nodes = [], [], []
    pulse = 0
    for column in range(len(points) - 1):
        for start_index, (start_across, start_down) in enumerate(points[column]):
            for end_index, (end_across, end_down) in enumerate(points[column + 1]):
                middle = (start_across + end_across) / 2
                path = (
                    f"M{start_across} {start_down}C{middle} {start_down} {middle} {end_down} "
                    f"{end_across} {end_down}"
                )
                opacity = 0.35 if (start_index + end_index) % 2 else 0.6
                edges.append(f'<path class="hv-edge" d="{path}" opacity="{opacity}"/>')
                if (start_index * 3 + end_index * 5 + column) % 4 == 0:
                    delay = (column * 0.8 + pulse * 0.37) % 3.2
                    flows.append(
                        f'<path class="hv-flow" pathLength="1" d="{path}" '
                        f'style="--d:{delay:.2f}s"/>'
                    )
                    pulse += 1
    for column, column_points in enumerate(points):
        for index, (across, down) in enumerate(column_points):
            delay = column * 0.8 + index * 0.15
            nodes.append(
                f'<circle class="hv-node" cx="{across}" cy="{down}" r="11"/>'
                f'<circle class="hv-core" cx="{across}" cy="{down}" r="5" '
                f'style="--d:{delay:.2f}s"/>'
            )
    labels = "".join(
        f'<text class="hv-label" x="{across}" y="{height - 6}" text-anchor="middle">{label}</text>'
        for across, _, label in columns
    )
    return (
        f'<svg viewBox="0 0 640 {height}" role="presentation" aria-hidden="true"><defs>'
        '<linearGradient id="hv-grad" x1="0" y1="0" x2="1" y2="0">'
        '<stop offset="0" stop-color="oklch(72% 0.2 293)"/>'
        '<stop offset=".5" stop-color="oklch(70% 0.17 258)"/>'
        '<stop offset="1" stop-color="oklch(82% 0.13 205)"/></linearGradient></defs>'
        f'<g>{"".join(edges)}</g><g>{"".join(flows)}</g><g>{"".join(nodes)}</g>{labels}</svg>'
    )  # fmt: skip
