"""Both reading levels carry the same content; only the wording and presentation differ.

On every page the guided and the expert blocks together must name the same fact tokens and hold
the same figures, labs, tables, disclosures and warnings. A page that does not is refused with
its name and the item. Pages written before this rule are listed, item by item, in a shrink-only
file: a listed page must differ exactly as listed, so a new difference fails and a fixed one
must leave the list.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from ..pages import Page
from ..render import level_segments

KNOWN = "data/level-parity-known.json"
SCHEMA = "kamerton.docs-level-parity-known/v1"
_LEVELS = ("simple", "expert")
_NAMES = {"simple": "guided", "expert": "expert"}
_OPENING = re.compile(r'<([a-z][a-z0-9]*)\b[^>]*\bdata-level="(simple|expert)"[^>]*>')
_ITEMS = (
    (re.compile(r"\{\{fact:([^|}\s]+)"), "fact {}"),
    (re.compile(r'data-figure="([a-z0-9-]+)"'), "figure {}"),
    (re.compile(r'data-lab="([a-z0-9-]+)"'), "lab {}"),
    (re.compile(r'<aside class="callout"[^>]*data-kind="([a-z-]+)"'), "warning {}"),
    (re.compile(r"<table\b()"), "table"),
    (re.compile(r'<details\b(?![^>]*\bclass="[^"]*\bmaths-disclosure\b)[^>]*>()'), "disclosure"),
    (re.compile(r"^\s*\|?\s*:?-{3,}:?\s*\|()", re.MULTILINE), "table"),
    (re.compile(r"^> \*\*()", re.MULTILINE), "warning"),
)
_TEX_DISPLAY = re.compile(r'class="[^"]*\btex-display\b[^"]*"')
_MATHS_DISCLOSURE = re.compile(r'<details\b[^>]*\bclass="[^"]*\bmaths-disclosure\b[^"]*"')


def level_items(text: str) -> Counter[str]:
    """The comparable items in one level's text: facts once each, the rest counted."""
    found: Counter[str] = Counter()
    for pattern, label in _ITEMS:
        for match in pattern.finditer(text):
            found[label.format(match.group(1))] += 1
    for item in [item for item in found if item.startswith("fact ")]:
        found[item] = 1
    return found


def _html_blocks(text: str) -> dict[str, list[str]]:
    blocks: dict[str, list[str]] = {level: [] for level in _LEVELS}
    position = 0
    while (opening := _OPENING.search(text, position)) is not None:
        tag, level = opening.groups()
        depth, end = 1, opening.end()
        pattern = re.compile(rf"<(/?){tag}\b[^>]*>")
        while depth and (match := pattern.search(text, end)) is not None:
            depth += -1 if match.group(1) else 1
            end = match.end()
        if depth:
            raise ValueError(f"unclosed <{tag} data-level> block")
        blocks[level].append(text[opening.end() : end])
        position = end
    return blocks


def page_levels(page: Page) -> dict[str, Counter[str]]:
    if page.fragment:
        blocks = _html_blocks(page.fragment)
    else:
        blocks = {level: [] for level in _LEVELS}
        for level, text in level_segments(page.markdown):
            if level is not None:
                blocks[level].append(text)
    return {level: level_items("\n".join(texts)) for level, texts in blocks.items()}


def page_differences(page: Page) -> dict[str, str]:
    """Each differing item of a page, with what each level holds."""
    levels = page_levels(page)
    guided, expert = levels["simple"], levels["expert"]
    diffs = {
        item: f"{guided[item]} in the guided version, {expert[item]} in the expert version"
        for item in sorted(set(guided) | set(expert))
        if guided[item] != expert[item]
    }
    if page.fragment:
        blocks = _html_blocks(page.fragment)
        expert_eqs = len(_TEX_DISPLAY.findall("\n".join(blocks["expert"])))
        guided_discs = len(_MATHS_DISCLOSURE.findall("\n".join(blocks["simple"])))
        if expert_eqs > 0 and guided_discs < expert_eqs:
            diffs["display equation"] = (
                f"{guided_discs} maths disclosures in the guided version, "
                f"{expert_eqs} display equations in the expert version"
            )
    return diffs


def known_differences(source: Path) -> dict[str, frozenset[str]]:
    document = json.loads((source / KNOWN).read_bytes())
    if not isinstance(document, dict) or document.get("schema") != SCHEMA:
        raise ValueError(f"{KNOWN}: schema must be {SCHEMA}")
    pages = document.get("pages")
    if not isinstance(pages, dict) or not all(
        isinstance(items, list) and items and all(isinstance(item, str) for item in items)
        for items in pages.values()
    ):
        raise ValueError(f"{KNOWN}: 'pages' must map each page to a non-empty list of items")
    return {slug: frozenset(items) for slug, items in pages.items()}


def check_level_parity(pages: Iterable[Page], source: Path) -> None:
    """Refuse any difference between the levels that the shrink-only list does not hold."""
    known = known_differences(source)
    problems: list[str] = []
    seen: set[str] = set()
    for page in pages:
        seen.add(page.slug)
        found = page_differences(page)
        listed = known.get(page.slug, frozenset())
        problems += [f"{page.slug}: {item}: {found[item]}" for item in sorted(set(found) - listed)]
        problems += [
            f"{page.slug}: {item} now matches; remove it from {KNOWN}"
            for item in sorted(listed - set(found))
        ]
    problems += [
        f"{slug}: no such page; remove it from {KNOWN}" for slug in sorted(set(known) - seen)
    ]
    if problems:
        raise ValueError("guided and expert versions differ:\n" + "\n".join(problems))
