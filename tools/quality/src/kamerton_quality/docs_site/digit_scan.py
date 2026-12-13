"""Find numbers typed by hand in page sources: every quantity must be a fact token.

The scan removes fact tokens, comments, code, formulas, figures' markup and tags from a page's
source, then reports every digit left over that is not on the short allow-list. Each allow-list
entry is a name, never a quantity: data-type names, decision ids, chip and product names, and
the names of the tiny network's parts.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

ALLOWED: tuple[tuple[str, str], ...] = (
    (r"\b(?:BF|FP|TF|INT|UINT)\d+\b", "data-type names: BF16, FP32, INT8"),
    (r"\bFP8 E[45]M[23](?:FNUZ|FN)?\b|\bE[45]M[23](?:FNUZ|FN)?\b", "FP8 variant names"),
    (r"\b(?:binary|float|int|uint)(?:16|32|64|128)\b", "IEEE and language type names"),
    (r"\b(?:8|16|32|64)-bit\b", "format and optimizer-variant names: 8-bit AdamW"),
    (
        r"\b(?:AdamW|adamw)(?:8bit|32)\b|\bmuon_hybrid(?:32|_blockwise8bit)\b|\bhybrid_blockwise_adamw8bit\b",
        "optimizer variant names",
    ),
    (r"\b[A-Z]+-\d{3}\b", "decision ids: GRAPH-001"),
    (
        r"\bgfx\d+\b|\bwave(?:32|64)\b|\bRDNA ?\d(?:\.\d)?\b|\bMI\d+X?\b|\bR9700\b",
        "chip and instruction-set names",
    ),
    (
        r"\bPhilox4x32-10\b|\bfull24\b|\bSHA-256\b|\bUTF-8\b|\bx86-64\b|\bL[12]\b",
        "algorithm and standard names",
    ),
    (r"\b[Nn]etwork \d\b", "the benchmark networks' names"),
    (r"\b[Cc]onformance case \d[a-z]?\b|\b(?:scenario|case) \d[a-z]?\b", "conformance case names"),
    (r"\bstep-\d+\b", "film step anchors"),
    (r"\b[Ee]vening \d\b|\bbatch row \d\b", "the story's evening and row names"),
    (r"\b1/√", "a reciprocal square root written as a formula"),
    (r"\bq8\b", "the 8-bit optimizer-state code name"),
    (r"\bv_[a-z0-9_]+\b", "instruction mnemonics"),
    (r"\bv\d+\b|\btop-\d\b", "contract versions and metric names: v1, top-1"),
)
_NUMBER = re.compile(r"\d")
_REMOVED = (
    re.compile(r"<!--.*?-->", re.DOTALL),
    re.compile(r"\{\{fact:[^}]+\}\}"),
    re.compile(r"<code\b[^>]*>.*?</code>", re.DOTALL),
    re.compile(r"<pre\b.*?</pre>", re.DOTALL),
    re.compile(r'<(span|div) class="tex(?:-display)?">.*?</\1>', re.DOTALL),
    re.compile(r"<svg\b.*?</svg>", re.DOTALL),
    re.compile(r"<[^>]+>"),
    re.compile(r"&#?\w+;"),
)
_MARKDOWN_CODE = (re.compile(r"```.*?```", re.DOTALL), re.compile(r"`[^`\n]+`"))
_LINK_TARGET = re.compile(r"\]\([^)]*\)")


def visible_text(source: str, *, markdown: bool = False) -> str:
    """The prose a reader sees, with tokens, code, formulas and markup removed."""
    text = source
    if markdown:
        text = text.partition("\n---\n")[2] or text
        for pattern in _MARKDOWN_CODE:
            text = pattern.sub(" ", text)
        text = re.sub(r"^\s*\d+\.\s", " ", text, flags=re.MULTILINE)  # ordered-list markers
        text = _LINK_TARGET.sub("]", text)
    else:
        text = re.sub(r"\A<!--\s*page:.*?-->", " ", text, flags=re.DOTALL)
    for pattern in _REMOVED:
        text = pattern.sub(" ", text)
    for allowed, _ in ALLOWED:
        text = re.sub(allowed, " ", text)
    return re.sub(r"\s+", " ", text)


_TEX = re.compile(r'<(span|div) class="tex(?:-display)?">(.*?)</\1>', re.DOTALL)
# A formula may hold its own small constants and indices, never a computed value.
_TEX_QUANTITY = re.compile(r"\d+\.\d|\d{2,}")
_TEX_NAMES = re.compile(r"\\mathrm\{fl\}_\{\d+\}")  # a rounding to a named format, fl_32


def hand_typed(source: str, *, markdown: bool = False) -> list[str]:
    """Every digit left in the prose, and every quantity in a formula, with a little context."""
    text = visible_text(source, markdown=markdown)
    found = [
        text[max(0, match.start() - 30) : match.end() + 20] for match in _NUMBER.finditer(text)
    ]
    for match in _TEX.finditer(re.sub(r"\{\{fact:[^}]+\}\}", " ", source)):
        formula = _TEX_NAMES.sub(" ", match.group(2))
        found.extend("formula: " + hit.group(0) for hit in _TEX_QUANTITY.finditer(formula))
    return found


def scan_pages(paths: Iterable[Path]) -> dict[str, list[str]]:
    """Hand-typed digits per page file; a clean page is absent from the result."""
    found: dict[str, list[str]] = {}
    for path in paths:
        hits = hand_typed(path.read_text(encoding="utf-8"), markdown=path.suffix == ".md")
        if hits:
            found[path.name] = hits
    return found
