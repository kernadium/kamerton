"""Per-section number parity check between Expert and Guided rendered prose.

Every numeric quantity stated in an Expert section must also appear in the matching Guided
section (including unit-equivalent forms, rounded display precision, and Guided maths
disclosures), unless explicitly recorded with a reviewed reason in the shrink-only exception
file. Facts written only as words are not checked automatically and must be verified during review.
"""

from __future__ import annotations

import html
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

EXCEPTIONS_FILE = "data/level-number-exceptions.json"
EXCEPTIONS_SCHEMA = "kamerton.docs-level-number-exceptions/v1"

_OPEN_LEVEL = re.compile(r'<([a-z][a-z0-9]*)\b[^>]*\bdata-level="(simple|expert)"[^>]*>')
_HEADING = re.compile(r"<h[23]\b[^>]*>(.*?)</h[23]>", re.DOTALL)
_SECTION_SPLIT = re.compile(r"(<h[23]\b[^>]*>.*?</h[23]>)", re.DOTALL)
_TAG = re.compile(r"<[^>]+>")
_MATH_BLOCK = re.compile(r"<math\b.*?</math>", re.DOTALL)
_NON_QUANTITY_IDS = re.compile(
    r"\b(?:0x[0-9a-fA-F]+|[01]{4}\s+[01]{4}|[A-Z]+(?:-[A-Z]+)*-\d{3}"
    r"|FP\d+|BF\d+|INT\d+|TF\d+|E\dM\d(?:FN(?:UZ)?)?"
    r"|binary(?:32|64|16)|float(?:16|32|64)|Float(?:16|32|64)|uint\d+|UInt\d+|int\d+|Int\d+"
    r"|Philox4x32-10|Random123|gfx\d+|RDNA\d+|CDNA\d+|AVX-?\d+|L[123]|[123]D|q8|AdamW(?:32|8bit)"
    r"|muon_hybrid(?:32|_blockwise8bit)|full24|high23|v1|v2|SHA-256|IEEE-?754|D1|D2)\b",
    re.IGNORECASE,
)
_DOTTED_VERSION = re.compile(r"\b\d+\.\d+\.\d+\b")
_LANG_VERSION = re.compile(r"(?:C\+\+(?P<cpp>\d{2})|\.NET\s+(?P<net>\d+))")
_PLAIN_NUMBER = re.compile(
    r"(?<![A-Za-z0-9_.])(?P<num>\d[\d,]*(?:\.\d+)?(?:[eE][+-]?\d+)?)(?P<pct>%?)(?![A-Za-z0-9_])"
)
_POW_SUPER = re.compile(
    r"\b(?P<base>2|10)(?P<sign>[\u207b\u2212-])?(?P<exp>[\u00b2\u00b3\u00b9\u2070\u2074-\u2079]+)"
)
_SUPER_MAP = str.maketrans(
    "\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079\u207b\u2212", "0123456789--"
)
_INT_LABEL_MAX = 1e15
_EXACT_REL_TOL = 1e-6
_APPROX_REL_TOL = 0.05
_HALF_STEP_FACTOR = 0.55
_WORD_NUMBERS: dict[str, float] = {
    "zero": 0.0,
    "one": 1.0,
    "two": 2.0,
    "both": 2.0,
    "three": 3.0,
    "four": 4.0,
    "five": 5.0,
    "six": 6.0,
    "seven": 7.0,
    "eight": 8.0,
    "nine": 9.0,
    "ten": 10.0,
    "eleven": 11.0,
    "twelve": 12.0,
    "thirteen": 13.0,
    "fourteen": 14.0,
    "fifteen": 15.0,
    "sixteen": 16.0,
    "twenty": 20.0,
    "thirty": 30.0,
    "forty": 40.0,
    "fifty": 50.0,
    "sixty": 60.0,
    "hundred": 100.0,
    "thousand": 1000.0,
    "million": 1_000_000.0,
    "billion": 1_000_000_000.0,
    "half": 0.5,
    "quarter": 0.25,
    "twice": 2.0,
    "double": 2.0,
}
_DISCOURSE_WORDS = frozenset({"zero", "one", "both"})
_WORD_PATTERN = re.compile(r"\b(" + "|".join(_WORD_NUMBERS) + r")\b", re.IGNORECASE)
_SCALE_WORD = re.compile(
    r"\b(?P<num>\d+(?:\.\d+)?)\s+(?P<scale>hundred|thousand|million|billion)\b", re.IGNORECASE
)
_SCALE_MULT = {"hundred": 1e2, "thousand": 1e3, "million": 1e6, "billion": 1e9}


@dataclass(frozen=True)
class NumberToken:
    """One extracted numeric value or dotted version string."""

    label: str
    value: float | None
    decimals: int | None
    is_version: bool = False


def _clean_heading(raw: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(_TAG.sub("", raw))).strip()


def _strip_markup(fragment: str) -> str:
    text = _MATH_BLOCK.sub(" ", fragment)
    text = _TAG.sub(" ", text)
    return html.unescape(text)


def _extract_version_and_power_tokens(text: str) -> tuple[list[NumberToken], str]:
    tokens: list[NumberToken] = [
        NumberToken(label=ver, value=None, decimals=None, is_version=True)
        for ver in _DOTTED_VERSION.findall(text)
    ]
    cleaned = _DOTTED_VERSION.sub(" ", text)
    for match in _LANG_VERSION.finditer(cleaned):
        raw = match.group("cpp") or match.group("net")
        if raw is not None:
            tokens.append(NumberToken(label=raw, value=float(raw), decimals=0))
    cleaned = _NON_QUANTITY_IDS.sub(" ", _LANG_VERSION.sub(" ", cleaned))
    for match in _POW_SUPER.finditer(cleaned):
        base = int(match.group("base"))
        exp_str = ((match.group("sign") or "") + match.group("exp")).translate(_SUPER_MAP)
        try:
            exp_val = int(exp_str)
            tokens.append(
                NumberToken(label=f"{base}^{exp_val}", value=float(base**exp_val), decimals=None)
            )
        except ValueError, OverflowError:
            pass
    return tokens, _POW_SUPER.sub(" ", cleaned)


def _extract_plain_tokens(cleaned: str) -> list[NumberToken]:
    tokens: list[NumberToken] = [
        NumberToken(
            label=scale_match.group(0),
            value=float(scale_match.group("num")) * _SCALE_MULT[scale_match.group("scale").lower()],
            decimals=None,
        )
        for scale_match in _SCALE_WORD.finditer(cleaned)
    ]
    for match in _PLAIN_NUMBER.finditer(cleaned):
        raw = match.group("num").replace(",", "")
        val = float(raw)
        if match.group("pct"):
            val /= 100.0
        decimals: int | None = (
            len(raw.split(".")[1]) if "." in raw and "e" not in raw.lower() else 0
        )
        if "e" in raw.lower():
            decimals = None
        label = str(int(val)) if val.is_integer() and abs(val) < _INT_LABEL_MAX else f"{val:g}"
        tokens.append(NumberToken(label=label, value=val, decimals=decimals))
    return tokens


def _extract_tokens(fragment: str, *, include_discourse_words: bool) -> list[NumberToken]:
    tokens, cleaned = _extract_version_and_power_tokens(_strip_markup(fragment))
    tokens.extend(_extract_plain_tokens(cleaned))
    for match in _WORD_PATTERN.finditer(cleaned):
        word = match.group(1).lower()
        if not include_discourse_words and word in _DISCOURSE_WORDS:
            continue
        val = _WORD_NUMBERS[word]
        label = str(int(val)) if val.is_integer() else f"{val:g}"
        tokens.append(NumberToken(label=label, value=val, decimals=0 if val.is_integer() else 2))
    return tokens


def _value_matches(ev: float, gt: NumberToken) -> bool:
    gv = gt.value
    if gv is None:
        return False
    if ev == gv:
        return True
    scale = max(abs(ev), abs(gv))
    if ev != 0 and abs(ev - gv) / scale <= _EXACT_REL_TOL:
        return True
    if gt.decimals is not None and gt.decimals > 0:
        return abs(ev - gv) <= _HALF_STEP_FACTOR * (10.0 ** (-gt.decimals))
    return gt.decimals is None and ev != 0 and abs(ev - gv) / scale <= _APPROX_REL_TOL


def _matches_guided(expert_tok: NumberToken, guided_tokens: list[NumberToken]) -> bool:
    if expert_tok.is_version:
        return any(gt.is_version and gt.label == expert_tok.label for gt in guided_tokens)
    if expert_tok.value is None:
        return True
    return any(_value_matches(expert_tok.value, gt) for gt in guided_tokens)


def _record_block_by_headings(
    sections: dict[str, dict[str, list[str]]],
    initial_heading: str,
    level: str,
    inner_html: str,
) -> None:
    heading = initial_heading
    for part in _SECTION_SPLIT.split(inner_html):
        heading_match = _HEADING.fullmatch(part)
        if heading_match:
            heading = _clean_heading(heading_match.group(1))
            continue
        if part.strip():
            sections.setdefault(heading, {"simple": [], "expert": []})[level].append(part)


def _collect_sections(body_html: str) -> dict[str, dict[str, list[str]]]:
    sections: dict[str, dict[str, list[str]]] = {}
    heading = "(intro)"
    position = 0
    while (opening := _OPEN_LEVEL.search(body_html, position)) is not None:
        between = body_html[position : opening.start()]
        for h_match in _HEADING.finditer(between):
            heading = _clean_heading(h_match.group(1))
        tag, level = opening.groups()
        depth, end = 1, opening.end()
        pattern = re.compile(rf"<(/?){tag}\b[^>]*>")
        while depth and (match := pattern.search(body_html, end)) is not None:
            depth += -1 if match.group(1) else 1
            end = match.end()
        if depth:
            raise ValueError(f"unclosed <{tag} data-level> block")
        inner_end = end - len(f"</{tag}>")
        _record_block_by_headings(sections, heading, level, body_html[opening.end() : inner_end])
        position = end
    return sections


def _section_number_gaps(slug: str, body_html: str) -> dict[str, set[str]]:
    gaps: dict[str, set[str]] = {}
    for heading, buckets in _collect_sections(body_html).items():
        if not buckets["simple"] or not buckets["expert"]:
            continue
        guided_tokens = _extract_tokens("\n".join(buckets["simple"]), include_discourse_words=True)
        expert_tokens = _extract_tokens("\n".join(buckets["expert"]), include_discourse_words=False)
        missing = {tok.label for tok in expert_tokens if not _matches_guided(tok, guided_tokens)}
        if missing:
            gaps[f"{slug} :: {heading}"] = missing
    return gaps


def load_number_exceptions(source: Path) -> dict[str, dict[str, str]]:
    """Load shrink-only reviewed per-section number exceptions."""
    document = json.loads((source / EXCEPTIONS_FILE).read_bytes())
    if not isinstance(document, dict) or document.get("schema") != EXCEPTIONS_SCHEMA:
        raise ValueError(f"{EXCEPTIONS_FILE}: schema must be {EXCEPTIONS_SCHEMA}")
    raw = document.get("exceptions")
    if not isinstance(raw, dict):
        raise ValueError(f"{EXCEPTIONS_FILE}: 'exceptions' must be an object")
    parsed: dict[str, dict[str, str]] = {}
    for section_key, entries in raw.items():
        if not isinstance(section_key, str) or not isinstance(entries, dict) or not entries:
            raise ValueError(f"{EXCEPTIONS_FILE}: invalid exception entry for {section_key!r}")
        for num_key, reason in entries.items():
            if not isinstance(num_key, str) or not isinstance(reason, str) or not reason.strip():
                raise ValueError(
                    f"{EXCEPTIONS_FILE}: {section_key} exception {num_key!r} needs a reason"
                )
        parsed[section_key] = dict(entries)
    return parsed


def check_rendered_number_parity(
    rendered_pages: Mapping[str, str], source: Path | None = None
) -> None:
    """Fail closed when any Expert section states a number missing from Guided prose."""
    exceptions = load_number_exceptions(source) if source is not None else {}
    observed: dict[str, set[str]] = {}
    for slug, body_html in sorted(rendered_pages.items()):
        if slug == "glossary":
            continue
        observed.update(_section_number_gaps(slug, body_html))
    problems: list[str] = []
    for section_key in sorted(set(observed) | set(exceptions)):
        found = observed.get(section_key, set())
        allowed = set(exceptions.get(section_key, {}))
        problems.extend(
            f"{section_key}: expert number {item!r} missing from guided"
            for item in sorted(found - allowed)
        )
        problems.extend(
            f"{section_key}: exception {stale!r} now matches; remove from {EXCEPTIONS_FILE}"
            for stale in sorted(allowed - found)
        )
    if problems:
        details = "\n".join(f"- {line}" for line in problems)
        raise ValueError(f"per-section number parity check failed:\n{details}")
