"""Page bodies: Markdown and fragments with their facts filled in, before highlighting."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from html import escape as html_escape
from pathlib import Path
from typing import cast

from .facts.number_tables import number_table
from .facts.story_facts import parameter_table
from .facts.tokens import expand
from .glossary import Glossary, render_glossary_sections
from .labs import lab_markup
from .pages import Page
from .render import render_markdown
from .results.ceiling_formatting import MACHINE_REFERENCES_NOTE

_INCLUDE = re.compile(r"<!--\s*include:([a-z0-9-]+)\s*-->")
_FACTS_JSON = re.compile(r"<!--\s*facts-json:([a-z0-9-]+)\s*-->")
_FACTS_TABLE = re.compile(r"<!--\s*facts-table:([a-z0-9-]+)\s*-->")
_TABLE = re.compile(r"(<table\b.*?</table>)", re.DOTALL)
_HERO = "<!-- hero-network -->"
_MACHINE_REFERENCES_RULE = "<!-- machine-references-rule -->"
# facts-json blocks: the figures that read a page's facts, by the fact-table key they show.
_FACTS_BLOCKS = {"number-formats": "nf"}
INCLUDES = "content/include"


def _markdown(text: str, facts: Mapping[str, object], where: str) -> str:
    html, _ = render_markdown(expand(text, facts, escape=False, where=where))
    return html


def _includes(source: Path, body: str, facts: Mapping[str, object], slug: str) -> str:
    def include(match: re.Match[str]) -> str:
        path = source / INCLUDES / (match.group(1) + ".md")
        if not path.is_file():
            raise ValueError(f"{slug}: included Markdown is missing: {match.group(1)}")
        text = re.sub(r"\A# [^\n]*\n+", "", path.read_text(encoding="utf-8"))
        text = re.sub(
            r"^(#{2,5}) ", r"#\1 ", text, flags=re.MULTILINE
        )  # one level below the page's
        return _markdown(text, facts, f"{slug} include {match.group(1)}")

    return _INCLUDE.sub(include, body)


def _facts_blocks(body: str, facts: Mapping[str, object], slug: str) -> str:
    def block(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in _FACTS_BLOCKS:
            raise ValueError(f"{slug}: unknown facts-json block {name}")
        payload = json.dumps(facts[_FACTS_BLOCKS[name]], ensure_ascii=False, separators=(",", ":"))
        safe = payload.replace("</", "<\\/")
        return f'<script type="application/json" id="facts-{name}">{safe}</script>'

    def table(match: re.Match[str]) -> str:
        if match.group(1) == "engine-strip":
            return str(facts["engine_strip"])
        if match.group(1) == "story-parameters":
            return parameter_table(cast(dict[str, object], facts["story"]))
        formats = cast(dict[str, dict[str, dict[str, object]]], facts["nf"])["formats"]
        return number_table(match.group(1), formats)

    return _FACTS_TABLE.sub(table, _FACTS_JSON.sub(block, body))


def page_body(
    page: Page,
    source: Path,
    facts: Mapping[str, object],
    glossary: Glossary,
    hero: str,
) -> str:
    """The page's body HTML with facts and includes; highlighting and terms come after."""
    if page.slug == "glossary":
        body, _ = render_glossary_sections(glossary)
        return body + str(facts["vocab_symbol_table"])
    if page.fragment:
        body = _includes(source, page.fragment, facts, page.slug)
        body = _facts_blocks(body, facts, page.slug)
        body = (
            expand(body, facts, where=page.slug)
            .replace(_HERO, hero)
            .replace(_MACHINE_REFERENCES_RULE, html_escape(MACHINE_REFERENCES_NOTE))
        )
    else:
        markdown = re.sub(r"\A# [^\n]*\n", "", page.markdown.lstrip("\n"))
        body = _markdown(markdown, facts, page.slug) + lab_markup(page)
    return _TABLE.sub(r'<div class="table-wrap">\1</div>', body)
