"""Deterministic build-time reading-ease and no-inline-formula gate for Guided prose.

Thresholds and exclusions load solely from ``tools/docs-site/data/readability-policy.json``.
Syllable counting and the standard Flesch-Kincaid grade formula are implemented directly here so
the offline documentation build stays deterministic without adding an external package such as
``textstat`` to the hash-locked quality environment.
"""

from __future__ import annotations

import html
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from ..glossary import Glossary
from .readability_extract import (
    POLICY_FILE,
    ReadabilityPolicy,
    extract_visible_blocks,
    load_readability_policy,
)

_MIN_SHORT_WORD = 3
_MATH_DISCLOSURE = re.compile(
    r'<details\b[^>]*class="[^"]*\bmaths-disclosure\b[^"]*"[^>]*>(.*?)</details>',
    re.DOTALL,
)
_DISCLOSURE_PARAGRAPH = re.compile(r"<p\b[^>]*>(.*?)</p>", re.DOTALL)
_INLINE_FORMULA_HTML = re.compile(
    r'<(?:span|div)\b[^>]*class="[^"]*\btex(?:-display)?\b[^"]*"|<math\b',
    re.DOTALL,
)
_MD_MATH = re.compile(r"\$\$[^$]+\$\$|(?<!\\)\$[^$\n]{2,}\$")
_INLINE_EQUATION = re.compile(
    r"(?:[\u00d7\u00f7\u221a^]|(?<=\s)[+*/\u2212-](?=\s))[^.!?]{0,40}="
    r"|=\s*[^.!?]{0,40}(?:[\u00d7\u00f7\u221a^]|(?<=\s)[+*/\u2212-](?=\s))"
)
_BARE_MATH = re.compile(
    r"\b[A-Za-z0-9]+\^[0-9A-Za-z({]"
    r"|[\u221a\u2202\u2211\u220f\u222b\u2264\u2265\u2248\u2260\u00b1]"
    r"|\d\s*\u00d7\s*[\dA-Za-z]"
    r"|\b10[\u207b\u2212-]?[\u00b2\u00b3\u00b9\u2070\u2074-\u2079]+"
    r"|\b\d+(?:\.\d+)?[eE][+-]\d+\b"
    r"|[\u03b1-\u03c9\u0393\u0394\u03a3\u03a9]"
)
_RAW_HEX = re.compile(r"\b0x[0-9a-fA-F]{2,}\b")
_FACT_TOKEN = re.compile(r"\{\{fact:[^}]+\}\}")
_CODE_SPAN = re.compile(r"<code\b[^>]*>(.*?)</code>", re.DOTALL)
_MD_CODE_SPAN = re.compile(r"`([^`\n]+)`")
_MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_TAG = re.compile(r"<[^>]+>")
_ABBREV = re.compile(r"\b(?:e\.g|i\.e|vs|etc|dr|fig)\.", re.IGNORECASE)
_TOKEN = re.compile(r"\d+(?:[.,]\d+)*|[A-Za-z0-9]+(?:['\u2019-][A-Za-z0-9]+)*")
_SENTENCE_SPLIT = re.compile(r"[.!?]+(?:\s+|$)")
_VOWEL_GROUP = re.compile(r"[aeiouy]+")


@dataclass(frozen=True)
class ReadabilityFinding:
    """One failing Guided paragraph, sentence, or formula check."""

    slug: str
    reason: str
    excerpt: str


@dataclass(frozen=True)
class PageReadability:
    """Summary readability statistics for one page's Guided-visible text."""

    slug: str
    paragraph_count: int
    page_fk_grade: float
    max_paragraph_fk_grade: float
    page_avg_sentence_words: float
    max_paragraph_avg_sentence_words: float
    max_sentence_words: int


def _syllables(token: str) -> int:
    if any(ch.isdigit() for ch in token):
        letters = re.sub(r"[^a-z]", "", token.lower())
        return 2 if letters else 1
    cleaned = re.sub(r"[^a-z]", "", token.lower())
    if not cleaned:
        return 0
    if len(cleaned) <= _MIN_SHORT_WORD:
        return 1
    if cleaned.endswith("le") and len(cleaned) > _MIN_SHORT_WORD and cleaned[-3] not in "aeiouy":
        return max(1, len(_VOWEL_GROUP.findall(cleaned[:-2])) + 1)
    trimmed = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", cleaned)
    trimmed = re.sub(r"^y", "", trimmed)
    return max(1, len(_VOWEL_GROUP.findall(trimmed)))


def _plain_text(fragment: str, *, markdown: bool = False) -> str:
    text = _FACT_TOKEN.sub(" ten ", fragment)
    if markdown:
        text = _MD_CODE_SPAN.sub(" name ", text)
        text = _MD_LINK.sub(r"\1", text)
        text = text.replace("**", "").replace("*", "")
    else:
        text = _CODE_SPAN.sub(" name ", text)
        text = _TAG.sub(" ", text)
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def _unmasked_text(fragment: str, *, markdown: bool = False) -> str:
    """Strip markup while preserving ``<code>`` / backtick contents for formula inspection."""
    text = _FACT_TOKEN.sub(" ten ", fragment)
    if markdown:
        text = _MD_LINK.sub(r"\1", text)
        text = text.replace("**", "").replace("*", "")
    text = _TAG.sub(" ", text)
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def measure_guided_text(text: str) -> tuple[float, float, int, int]:
    """Return ``(fk_grade, avg_sentence_words, max_sentence_words, word_count)``."""
    safe = _ABBREV.sub(lambda match: match.group(0).replace(".", ""), text)
    sentences = [
        segment.strip() for segment in _SENTENCE_SPLIT.split(safe) if _TOKEN.search(segment)
    ]
    if not sentences:
        return 0.0, 0.0, 0, 0
    sentence_lengths = [len(_TOKEN.findall(sentence)) for sentence in sentences]
    tokens = _TOKEN.findall(safe)
    total_words = len(tokens)
    if total_words == 0:
        return 0.0, 0.0, 0, 0
    total_syllables = sum(_syllables(token) for token in tokens)
    avg_words = total_words / len(sentences)
    grade = 0.39 * avg_words + 11.8 * (total_syllables / total_words) - 15.59
    return round(grade, 2), round(avg_words, 2), max(sentence_lengths), total_words


def _check_disclosures(
    slug: str, source: str, policy: ReadabilityPolicy
) -> list[ReadabilityFinding]:
    findings: list[ReadabilityFinding] = []
    for match in _MATH_DISCLOSURE.finditer(source):
        inner = match.group(1)
        paragraphs = [
            _plain_text(p_html) for p_html in _DISCLOSURE_PARAGRAPH.findall(inner) if p_html.strip()
        ]
        reading_text = " ".join(para for para in paragraphs if para)
        _, _, _, word_count = measure_guided_text(reading_text)
        if "<summary>" not in inner or word_count < policy.min_disclosure_reading_words:
            findings.append(
                ReadabilityFinding(
                    slug,
                    "maths-disclosure needs a <summary> and a non-empty plain-English <p> reading",
                    inner[:80].strip(),
                )
            )
            continue
        for para in paragraphs:
            if para:
                _score_prose_metrics(slug, para, findings, policy, label="maths-disclosure reading")
    return findings


def _add_finding(findings: list[ReadabilityFinding], slug: str, reason: str, excerpt: str) -> None:
    findings.append(ReadabilityFinding(slug, reason, excerpt[:90]))


def _check_formula_leaks(
    slug: str,
    raw_block: str,
    *,
    markdown: bool,
    findings: list[ReadabilityFinding],
) -> None:
    if _INLINE_FORMULA_HTML.search(raw_block):
        _add_finding(
            findings,
            slug,
            "visible Guided prose contains a formula outside maths-disclosure",
            _plain_text(raw_block, markdown=markdown),
        )
    unmasked = _unmasked_text(raw_block, markdown=markdown)
    if _MD_MATH.search(unmasked):
        _add_finding(
            findings,
            slug,
            "visible Guided prose contains Markdown math outside maths-disclosure",
            unmasked,
        )
    if _INLINE_EQUATION.search(unmasked):
        _add_finding(
            findings,
            slug,
            "visible Guided prose contains an inline arithmetic equation",
            unmasked,
        )
    hex_target = _plain_text(raw_block, markdown=markdown)
    if _BARE_MATH.search(unmasked) or _RAW_HEX.search(hex_target):
        _add_finding(
            findings,
            slug,
            "visible Guided prose contains bare math, scientific, hex or Greek notation",
            unmasked,
        )


def _score_prose_metrics(
    slug: str,
    plain: str,
    findings: list[ReadabilityFinding],
    policy: ReadabilityPolicy,
    *,
    label: str = "Guided paragraph",
) -> tuple[float, float, int]:
    grade, avg_len, longest_sent, word_count = measure_guided_text(plain)
    if longest_sent > policy.max_sentence_words:
        _add_finding(
            findings,
            slug,
            f"{label} sentence has {longest_sent} words (limit {policy.max_sentence_words})",
            plain,
        )
    if word_count < policy.min_words_for_fk:
        return 0.0, 0.0, longest_sent
    if grade > policy.max_paragraph_fk_grade:
        _add_finding(
            findings,
            slug,
            f"{label} FK grade {grade:.2f} exceeds {policy.max_paragraph_fk_grade}",
            plain,
        )
    if avg_len > policy.max_paragraph_avg_sentence_words:
        _add_finding(
            findings,
            slug,
            f"{label} avg sentence length {avg_len:.1f} exceeds "
            f"{policy.max_paragraph_avg_sentence_words}",
            plain,
        )
    return grade, avg_len, longest_sent


def score_guided_page(
    slug: str,
    source: str,
    *,
    policy: ReadabilityPolicy,
    markdown: bool = False,
    include_shared: bool = True,
) -> tuple[PageReadability | None, list[ReadabilityFinding]]:
    """Measure one page's Guided track and shared Guided-visible prose."""
    active_policy = policy
    guided_blocks, shared_blocks, visible_raw = extract_visible_blocks(
        source, markdown=markdown, include_shared=include_shared
    )
    if not guided_blocks:
        return None, []
    all_blocks = [
        *((block, "Guided paragraph") for block in guided_blocks),
        *((block, "Shared Guided-visible paragraph") for block in shared_blocks),
    ]
    findings: list[ReadabilityFinding] = _check_disclosures(slug, source, active_policy)
    plain_blocks: list[str] = []
    max_para_fk = 0.0
    max_para_avg = 0.0
    max_sent = 0
    saw_inline_formula = False
    for block, label in all_blocks:
        before = len(findings)
        _check_formula_leaks(slug, block, markdown=markdown, findings=findings)
        saw_inline_formula |= any(
            "formula outside maths-disclosure" in item.reason for item in findings[before:]
        )
        plain = _plain_text(block, markdown=markdown)
        if not plain:
            continue
        plain_blocks.append(plain)
        grade, avg_len, longest_sent = _score_prose_metrics(
            slug, plain, findings, active_policy, label=label
        )
        max_para_fk = max(max_para_fk, grade)
        max_para_avg = max(max_para_avg, avg_len)
        max_sent = max(max_sent, longest_sent)
    if not saw_inline_formula and (hit := _INLINE_FORMULA_HTML.search(visible_raw)) is not None:
        snippet = visible_raw[max(0, hit.start() - 40) : hit.end() + 40]
        findings.append(
            ReadabilityFinding(
                slug,
                "visible Guided prose contains a formula outside maths-disclosure",
                _plain_text(snippet, markdown=markdown)[:90],
            )
        )
    if not plain_blocks:
        return None, findings
    page_fk, page_avg, page_max_sent, _ = measure_guided_text(" ".join(plain_blocks))
    if page_fk > active_policy.max_page_fk_grade:
        findings.append(
            ReadabilityFinding(
                slug,
                f"Guided page FK grade {page_fk:.2f} exceeds {active_policy.max_page_fk_grade}",
                plain_blocks[0][:90],
            )
        )
    summary = PageReadability(
        slug=slug,
        paragraph_count=len(plain_blocks),
        page_fk_grade=page_fk,
        max_paragraph_fk_grade=max_para_fk,
        page_avg_sentence_words=page_avg,
        max_paragraph_avg_sentence_words=max_para_avg,
        max_sentence_words=max(max_sent, page_max_sent),
    )
    return summary, findings


def _raise_if_findings(findings: list[ReadabilityFinding], label: str) -> None:
    if not findings:
        return
    details = "\n".join(
        f"- {item.slug}: {item.reason} ({item.excerpt!r})" for item in findings[:24]
    )
    raise ValueError(f"{label} failed with {len(findings)} finding(s):\n{details}")


def check_glossary_readability(glossary: Glossary, source: Path) -> PageReadability:
    """Score every glossary Guided definition (also shown in hover tooltips site-wide)."""
    policy = load_readability_policy(source)
    findings: list[ReadabilityFinding] = []
    plain_defs: list[str] = []
    max_fk = 0.0
    max_avg = 0.0
    max_sent = 0
    for term in glossary.terms:
        slug = f"glossary:{term.identity}"
        _check_formula_leaks(slug, term.guided, markdown=False, findings=findings)
        plain = _plain_text(term.guided)
        plain_defs.append(plain)
        grade, avg_len, longest_sent = _score_prose_metrics(
            slug, plain, findings, policy, label="Glossary guided definition"
        )
        max_fk = max(max_fk, grade)
        max_avg = max(max_avg, avg_len)
        max_sent = max(max_sent, longest_sent)
    page_fk, page_avg, page_max_sent, _ = measure_guided_text(" ".join(plain_defs))
    if page_fk > policy.max_page_fk_grade:
        findings.append(
            ReadabilityFinding(
                "glossary",
                f"Glossary guided FK grade {page_fk:.2f} exceeds {policy.max_page_fk_grade}",
                plain_defs[0][:90],
            )
        )
    _raise_if_findings(findings, "glossary guided reading-ease gate")
    return PageReadability(
        slug="glossary",
        paragraph_count=len(plain_defs),
        page_fk_grade=page_fk,
        max_paragraph_fk_grade=max_fk,
        page_avg_sentence_words=page_avg,
        max_paragraph_avg_sentence_words=max_avg,
        max_sentence_words=max(max_sent, page_max_sent),
    )


def check_guided_readability(
    html_pages: Mapping[str, str],
    markdown_pages: Mapping[str, str],
    source: Path,
) -> dict[str, PageReadability]:
    """Check every authored Guided page and its shared prose; fail closed on any finding."""
    policy = load_readability_policy(source)
    summaries: dict[str, PageReadability] = {}
    all_findings: list[ReadabilityFinding] = []
    for slug, text in sorted(html_pages.items()):
        summary, findings = score_guided_page(slug, text, markdown=False, policy=policy)
        if summary is not None:
            summaries[slug] = summary
        all_findings.extend(findings)
    for slug, text in sorted(markdown_pages.items()):
        summary, findings = score_guided_page(slug, text, markdown=True, policy=policy)
        if summary is not None:
            summaries[slug] = summary
        all_findings.extend(findings)
    _raise_if_findings(all_findings, "guided reading-ease gate")
    return summaries


def check_rendered_guided_readability(
    rendered_pages: Mapping[str, str],
    source: Path,
) -> dict[str, PageReadability]:
    """Check every rendered page with Guided text (glossary, engines, and shared prose)."""
    policy = load_readability_policy(source)
    exclusions = policy.single_track_page_exclusions
    summaries: dict[str, PageReadability] = {}
    all_findings: list[ReadabilityFinding] = []
    for slug, body_html in sorted(rendered_pages.items()):
        summary, findings = score_guided_page(
            slug, body_html, markdown=False, include_shared=True, policy=policy
        )
        if summary is not None:
            if slug in exclusions:
                _add_finding(
                    all_findings,
                    slug,
                    f"listed in {POLICY_FILE} single_track_page_exclusions but has Guided text",
                    exclusions[slug],
                )
            summaries[slug] = summary
        elif slug not in exclusions:
            _add_finding(
                all_findings,
                slug,
                f"single-track page is neither scored nor listed in {POLICY_FILE}",
                slug,
            )
        all_findings.extend(findings)
    for stale in sorted(set(exclusions) - set(rendered_pages)):
        _add_finding(
            all_findings,
            stale,
            f"stale page listed in {POLICY_FILE} single_track_page_exclusions",
            exclusions[stale],
        )
    _raise_if_findings(all_findings, "rendered guided reading-ease gate")
    return summaries
