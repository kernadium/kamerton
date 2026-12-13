"""One complete HTML page: the shell template filled with a page's body and scripts."""

from __future__ import annotations

import html
from collections.abc import Sequence
from dataclasses import dataclass
from string import Template

from .navigation import Place
from .pages import Page
from .shell import article, contents, icon, logo, pager, sidebar


@dataclass(frozen=True)
class Shell:
    """What every page shares: the template, the table of contents and the common assets."""

    template: Template
    table: tuple[Place, ...]
    titles: dict[str, str]
    stylesheet: str
    init_script: str
    search_script: str
    code_switch: str


@dataclass(frozen=True)
class PageParts:
    """One page's own parts: its body, its contents entries and its scripts."""

    body: str
    entries: Sequence[tuple[int, str, str]]
    scripts: Sequence[str]


def page_document(shell: Shell, ordered_pages: Sequence[Page], index: int, parts: PageParts) -> str:
    page = ordered_pages[index]
    body, entries, scripts = parts.body, parts.entries, parts.scripts
    pager_html = "" if page.layout == "home" else pager(ordered_pages, index)
    return shell.template.substitute(
        layout=page.layout,
        title=html.escape(page.title),
        summary=html.escape(page.summary, quote=True),
        search_script=shell.search_script,
        init_script=shell.init_script,
        stylesheet=shell.stylesheet,
        code_switch=shell.code_switch,
        icon_menu=icon("menu"),
        icon_search=icon("search"),
        icon_sun=icon("sun", "icon i-sun"),
        icon_moon=icon("moon", "icon i-moon"),
        logo=logo("h"),
        logo_footer=logo("f"),
        sidebar=sidebar(shell.table, shell.titles, page.slug),
        main=article(page, body, pager_html),
        toc="" if page.layout == "home" else contents(entries),
        scripts="\n".join(f'<script src="{html.escape(script)}"></script>' for script in scripts),
    )
