"""Single-source synonym-aware glossary validation, page rendering and safe inline annotation."""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

from .facts.spec_views import load_json_object, require_string
from .pages import Page

_SCHEMA = "kamerton.docs-glossary/v1"
_GLOSSARY_RELATIVE = Path("tools/docs-site/data/glossary.json")
_ID_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_SAFE_HREF_PATTERN = re.compile(r"^[a-z0-9-]+\.html(?:#[a-z0-9-]+)?$")
_SKIP_INLINE_TAGS = frozenset(
    {"a", "button", "code", "dt", "figcaption", "h1", "h2", "h3", "h4", "h5", "h6"}
) | frozenset({"kbd", "math", "pre", "samp", "script", "style", "svg", "td", "th"})
_VOID_TAGS = frozenset(
    {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "wbr"}
)
_MIN_LOWERCASE_INLINE_LEN = 8
_MAX_SHORT_ACRONYM_LEN = 5


@dataclass(frozen=True)
class GlossaryCategory:
    identity: str
    title: str
    description: str


@dataclass(frozen=True)
class GlossaryLink:
    label: str
    href: str


@dataclass(frozen=True)
class GlossaryTerm:
    identity: str
    term: str
    category: str
    synonyms: tuple[str, ...]
    abbreviations: tuple[str, ...]
    guided: str
    expert: str
    related: tuple[str, ...]
    links: tuple[GlossaryLink, ...]
    # Phrases of this term that are never, always, or guided-only marked inline in page prose.
    inline_never: tuple[str, ...] = ()
    inline_always: tuple[str, ...] = ()
    inline_guided: tuple[str, ...] = ()

    @property
    def all_aliases(self) -> tuple[str, ...]:
        return (*self.synonyms, *self.abbreviations)


@dataclass(frozen=True)
class Glossary:
    categories: tuple[GlossaryCategory, ...]
    terms: tuple[GlossaryTerm, ...]


def normalize_term_key(text: str) -> str:
    """Normalize punctuation, hyphens and case for synonym and collision lookup."""
    return re.sub(r"[^a-z0-9+]+", " ", text.lower()).strip()


def _require_string_list(mapping: dict[str, object], field: str, context: str) -> tuple[str, ...]:
    raw_items = mapping.get(field)
    if not isinstance(raw_items, list):
        raise ValueError(f"{context} is missing list field {field}")
    values: list[str] = []
    for raw_item in raw_items:
        if not isinstance(raw_item, str) or not raw_item.strip():
            raise ValueError(f"{context} contains a non-string or blank value in {field}")
        values.append(raw_item.strip())
    return tuple(values)


def _parse_categories(document: dict[str, object]) -> tuple[GlossaryCategory, ...]:
    raw_categories = document.get("categories")
    if not isinstance(raw_categories, list) or not raw_categories:
        raise ValueError("glossary.json lacks a non-empty categories list")
    categories: list[GlossaryCategory] = []
    seen_ids: set[str] = set()
    for raw_category in raw_categories:
        if not isinstance(raw_category, dict):
            raise ValueError("glossary.json category entry is not an object")
        identity = require_string(raw_category, "id", "glossary category")
        if _ID_PATTERN.fullmatch(identity) is None:
            raise ValueError("glossary category has invalid id: " + identity)
        if identity in seen_ids:
            raise ValueError("glossary.json repeats category id: " + identity)
        seen_ids.add(identity)
        categories.append(
            GlossaryCategory(
                identity=identity,
                title=require_string(raw_category, "title", "glossary category " + identity),
                description=require_string(
                    raw_category, "description", "glossary category " + identity
                ),
            )
        )
    return tuple(categories)


def _parse_links(raw_term: dict[str, object], term_id: str) -> tuple[GlossaryLink, ...]:
    raw_links = raw_term.get("links")
    if not isinstance(raw_links, list) or not raw_links:
        raise ValueError(f"glossary term {term_id} lacks a non-empty links list")
    links: list[GlossaryLink] = []
    for raw_link in raw_links:
        if not isinstance(raw_link, dict):
            raise ValueError(f"glossary term {term_id} link entry is not an object")
        label = require_string(raw_link, "label", f"glossary term {term_id} link")
        href = require_string(raw_link, "href", f"glossary term {term_id} link")
        if _SAFE_HREF_PATTERN.fullmatch(href) is None:
            raise ValueError(f"glossary term {term_id} has unsafe link href: {href}")
        links.append(GlossaryLink(label=label, href=href))
    return tuple(links)


def _parse_term(raw_term: object, category_ids: set[str]) -> GlossaryTerm:
    if not isinstance(raw_term, dict):
        raise ValueError("glossary.json term entry is not an object")
    identity = require_string(raw_term, "id", "glossary term")
    if _ID_PATTERN.fullmatch(identity) is None:
        raise ValueError("glossary term has invalid id: " + identity)
    category = require_string(raw_term, "category", "glossary term " + identity)
    if category not in category_ids:
        raise ValueError(f"glossary term {identity} references unknown category: {category}")
    context = "glossary term " + identity
    return GlossaryTerm(
        identity=identity,
        term=require_string(raw_term, "term", context),
        category=category,
        synonyms=_require_string_list(raw_term, "synonyms", context),
        abbreviations=_require_string_list(raw_term, "abbreviations", context),
        guided=require_string(raw_term, "guided", context),
        expert=require_string(raw_term, "expert", context),
        related=_require_string_list(raw_term, "related", context),
        links=_parse_links(raw_term, identity),
        inline_never=_require_string_list(
            {"inline_never": [], **raw_term}, "inline_never", context
        ),
        inline_always=_require_string_list(
            {"inline_always": [], **raw_term}, "inline_always", context
        ),
        inline_guided=_require_string_list(
            {"inline_guided": [], **raw_term}, "inline_guided", context
        ),
    )


def _validate_related_ids(term: GlossaryTerm, term_ids: set[str]) -> None:
    seen_related: set[str] = set()
    for related_id in term.related:
        if related_id == term.identity or related_id not in term_ids:
            raise ValueError(f"glossary term {term.identity} has invalid related id: {related_id}")
        if related_id in seen_related:
            raise ValueError(f"glossary term {term.identity} repeats related id: {related_id}")
        seen_related.add(related_id)


def _validate_term_graph(
    categories: tuple[GlossaryCategory, ...],
    terms: tuple[GlossaryTerm, ...],
) -> None:
    term_ids = {term.identity for term in terms}
    if len(term_ids) != len(terms):
        raise ValueError("glossary.json repeats a term id")
    used_categories = {term.category for term in terms}
    for category in categories:
        if category.identity not in used_categories:
            raise ValueError("glossary.json declares unused category: " + category.identity)
    global_keys: dict[str, str] = {}
    for term in terms:
        _validate_related_ids(term, term_ids)
        if {*term.inline_never, *term.inline_always, *term.inline_guided} - {
            term.term,
            *term.all_aliases,
        }:
            raise ValueError(f"glossary term {term.identity} flags a phrase it does not own")
        local_keys: set[str] = set()
        for phrase in (term.term, *term.all_aliases):
            normalized = normalize_term_key(phrase)
            if not normalized:
                raise ValueError(f"glossary term {term.identity} has empty normalized phrase")
            if normalized in local_keys:
                raise ValueError(
                    f"glossary term {term.identity} repeats normalized phrase: {phrase}"
                )
            if normalized in global_keys:
                owner = global_keys[normalized]
                raise ValueError(
                    f"glossary synonym collision between {owner} and {term.identity}: {phrase}"
                )
            local_keys.add(normalized)
            global_keys[normalized] = term.identity


def load_glossary(root: Path) -> Glossary:
    """Load and validate tools/docs-site/data/glossary.json, failing closed on collisions."""
    document = load_json_object(root / _GLOSSARY_RELATIVE)
    if document.get("schema") != _SCHEMA:
        raise ValueError("glossary.json has an unknown schema")
    categories = _parse_categories(document)
    category_ids = {category.identity for category in categories}
    raw_terms = document.get("terms")
    if not isinstance(raw_terms, list) or not raw_terms:
        raise ValueError("glossary.json lacks a non-empty terms list")
    terms = tuple(_parse_term(raw_term, category_ids) for raw_term in raw_terms)
    _validate_term_graph(categories, terms)
    return Glossary(categories=categories, terms=terms)


def glossary_page(glossary: Glossary) -> Page:
    """Return the generated Reference page metadata for the single-source glossary."""
    count = len(glossary.terms)
    return Page(
        slug="glossary",
        title="Glossary",
        section="Reference",
        summary=(
            f"Plain-language and technical definitions of {count} Kamerton terms, "
            "with synonym-aware filtering and links to specs and interactive labs."
        ),
        markdown="",
    )


def _render_term_card(term: GlossaryTerm, by_id: dict[str, GlossaryTerm]) -> str:
    aliases_html = ""
    lower_aliases = {alias.casefold() for alias in term.all_aliases}
    visible_aliases = [
        alias
        for alias in term.all_aliases
        if not (
            "quantised" in alias.casefold()
            and alias.casefold().replace("quantised", "quantized") in lower_aliases
        )
    ]
    if visible_aliases:
        pills = "".join(
            f'<span class="glossary-alias-pill">{html.escape(alias)}</span>'
            for alias in visible_aliases
        )
        aliases_html = (
            '<p class="glossary-aliases">'
            '<span class="glossary-aliases-label">Also known as:</span> '
            f"{pills}</p>"
        )
    related_html = ""
    if term.related:
        related_links = " · ".join(
            f'<a href="#{html.escape(rel_id, quote=True)}">{html.escape(by_id[rel_id].term)}</a>'
            for rel_id in term.related
        )
        related_html = f'<p class="glossary-meta"><strong>Related:</strong> {related_links}</p>'
    doc_links = " · ".join(
        f'<a href="{html.escape(link.href, quote=True)}">{html.escape(link.label)}</a>'
        for link in term.links
    )
    docs_html = f'<p class="glossary-meta"><strong>Read more:</strong> {doc_links}</p>'
    term_id = html.escape(term.identity, quote=True)
    return (
        f'<article class="glossary-card" id="{term_id}" data-glossary-card '
        f'data-term-id="{term_id}" data-category="{html.escape(term.category, quote=True)}">'
        '<header class="glossary-card-head">'
        f"<h3>{html.escape(term.term)}</h3>"
        '<span class="glossary-match-badge" data-glossary-match hidden></span>'
        "</header>"
        f"{aliases_html}"
        f'<div class="level-block glossary-def" data-level="simple">'
        f"<p>{html.escape(term.guided)}</p></div>"
        f'<div class="level-block glossary-def" data-level="expert">'
        f"<p>{html.escape(term.expert)}</p></div>"
        f'<footer class="glossary-card-foot">{related_html}{docs_html}</footer>'
        "</article>"
    )


def render_glossary_sections(
    glossary: Glossary,
) -> tuple[str, tuple[tuple[int, str, str], ...]]:
    """Render glossary.html body HTML and TOC heading tuples from the validated glossary."""
    by_id = {term.identity: term for term in glossary.terms}
    total = len(glossary.terms)
    category_buttons = "".join(
        f'<button type="button" class="glossary-cat-btn" data-glossary-category='
        f'"{html.escape(category.identity, quote=True)}" aria-pressed="false">'
        f"{html.escape(category.title)}</button>"
        for category in glossary.categories
    )
    parts: list[str] = [
        '<h1 id="glossary">Glossary</h1>',
        '<div class="level-block" data-level="simple"><p>'
        "Every Kamerton word explained in plain language first. "
        "Search by official name or everyday nickname, such as "
        "<code>q8 state</code>, <code>quantized moments</code>, or <code>banker's rounding</code>. "
        "Switch to <strong>Expert</strong> in the header any time you want bit layouts and "
        "rule IDs."
        "</p></div>",
        '<div class="level-block" data-level="expert"><p>'
        "Single-source terminology index generated from "
        "<code>tools/docs-site/data/glossary.json</code>, backing site-wide synonym-aware search "
        "and inline prose tooltips. Every cross-reference and specification anchor is checked "
        "at build time."
        "</p></div>",
        '<section class="glossary-controls" data-glossary-controls aria-label="Filter glossary">'
        '<label class="glossary-search-label">'
        "<span>Filter terms, synonyms or abbreviations</span>"
        '<input type="search" data-glossary-search autocomplete="off" '
        'placeholder="Try q8 state, quantized moments, BF16, SIMD, TF32, roofline…">'
        "</label>"
        '<div class="glossary-cat-bar" role="group" aria-label="Filter by category">'
        '<button type="button" class="glossary-cat-btn is-active" '
        'data-glossary-category="all" aria-pressed="true">All</button>'
        f"{category_buttons}</div>"
        f'<p class="glossary-status" data-glossary-count aria-live="polite">'
        f"Showing {total} of {total} terms</p>"
        "</section>",
        '<p class="glossary-empty" data-glossary-empty hidden>'
        "No matching words found. Try another spelling or click All."
        "</p>",
    ]
    headings: list[tuple[int, str, str]] = [(1, "glossary", "Glossary")]
    for category in glossary.categories:
        cat_terms = [term for term in glossary.terms if term.category == category.identity]
        if not cat_terms:
            continue
        anchor = "category-" + category.identity
        headings.append((2, anchor, category.title))
        cards = "".join(_render_term_card(term, by_id) for term in cat_terms)
        parts.append(
            f'<section class="glossary-group" data-glossary-group="{category.identity}">'
            f'<h2 id="{anchor}">{html.escape(category.title)}</h2>'
            f'<p class="glossary-group-desc">{html.escape(category.description)}</p>'
            f'<div class="glossary-cards">{cards}</div>'
            "</section>"
        )
    return "\n".join(parts) + "\n", tuple(headings)


def glossary_search_records(glossary: Glossary) -> list[dict[str, object]]:
    """Build synonym-indexed search.json entries for every glossary term."""
    records: list[dict[str, object]] = []
    for term in glossary.terms:
        aliases = list(term.all_aliases)
        alias_text = " ".join(aliases)
        records.append(
            {
                "title": term.term,
                "url": f"glossary.html#{term.identity}",
                "section": "Glossary",
                "kind": "glossary",
                "termId": term.identity,
                "canonicalTerm": term.term,
                "aliases": aliases,
                "summary": term.guided,
                "text": f"{term.term} {alias_text} {term.guided} {term.expert}".strip(),
            }
        )
    return records


def _inline_phrase_mode(term: GlossaryTerm, phrase: str, *, is_canonical: bool) -> str | None:
    if phrase in term.inline_never:
        return "guided" if phrase in term.inline_guided else None
    if is_canonical or phrase in term.inline_always:
        return "all"
    if phrase in term.inline_guided:
        return "guided"
    if any(ch.isupper() or ch.isdigit() or ch in "-_" for ch in phrase):
        return "all"
    return "all" if " " not in phrase and len(phrase) >= _MIN_LOWERCASE_INLINE_LEN else None


def _inline_phrase_table(
    glossary: Glossary,
) -> tuple[re.Pattern[str] | None, dict[str, tuple[GlossaryTerm, bool, str, bool]]]:
    table: dict[str, tuple[GlossaryTerm, bool, str, bool]] = {}
    for term in glossary.terms:
        candidates = [(term.term, True), *((alias, False) for alias in term.all_aliases)]
        for phrase, is_canonical in candidates:
            mode = _inline_phrase_mode(term, phrase, is_canonical=is_canonical)
            if mode is None:
                continue
            key = phrase.lower()
            if key in table:
                continue
            require_exact_case = phrase.isupper() and len(phrase) <= _MAX_SHORT_ACRONYM_LEN
            table[key] = (term, require_exact_case, phrase, mode == "guided")
    if not table:
        return None, {}
    ordered = sorted(table.values(), key=lambda entry: (-len(entry[2]), entry[2].lower()))
    alternation = "|".join(re.escape(entry[2]) for entry in ordered)
    pattern = re.compile(
        rf"(?<![A-Za-z0-9_/-])(?:{alternation})(?![A-Za-z0-9_/-])",
        re.IGNORECASE,
    )
    return pattern, table


class _InlineTermAnnotator(HTMLParser):
    def __init__(
        self,
        pattern: re.Pattern[str],
        table: dict[str, tuple[GlossaryTerm, bool, str, bool]],
    ) -> None:
        super().__init__(convert_charrefs=False)
        self._pattern = pattern
        self._table = table
        self._chunks: list[str] = []
        self._skip_depth = 0
        self._level_stack: list[tuple[str, str | None]] = []
        self._seen: dict[str, set[str]] = {"common": set(), "simple": set(), "expert": set()}

    def _active_scope(self) -> str:
        for _, level in reversed(self._level_stack):
            if level is not None:
                return level
        return "common"

    def _replace_match(self, match: re.Match[str]) -> str:
        matched_text = match.group(0)
        entry = self._table.get(matched_text.lower())
        if entry is None:
            return matched_text
        term, require_exact_case, exact_phrase, guided_only = entry
        if require_exact_case and matched_text != exact_phrase:
            return matched_text
        scope = self._active_scope()
        if guided_only and scope != "simple":
            return matched_text
        if scope == "common":
            if (
                term.identity in self._seen["common"]
                or term.identity in self._seen["simple"]
                or term.identity in self._seen["expert"]
            ):
                return matched_text
        elif term.identity in self._seen["common"] or term.identity in self._seen[scope]:
            return matched_text
        self._seen[scope].add(term.identity)
        tooltip = html.escape(term.guided, quote=True)
        term_id = html.escape(term.identity, quote=True)
        return (
            f'<span class="term" tabindex="0" data-term-id="{term_id}" '
            f'title="{tooltip}">{matched_text}</span>'
        )

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        raw_tag = self.get_starttag_text()
        self._chunks.append(raw_tag if raw_tag is not None else f"<{tag}>")
        if tag in _VOID_TAGS:
            return
        if tag in _SKIP_INLINE_TAGS:
            self._skip_depth += 1
        attr_map = dict(attrs)
        level = attr_map.get("data-level")
        self._level_stack.append((tag, level if level in {"simple", "expert"} else None))

    def handle_startendtag(self, tag: str, _attrs: list[tuple[str, str | None]]) -> None:
        raw_tag = self.get_starttag_text()
        self._chunks.append(raw_tag if raw_tag is not None else f"<{tag}/>")

    def handle_endtag(self, tag: str) -> None:
        self._chunks.append(f"</{tag}>")
        if tag in _SKIP_INLINE_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        for index in range(len(self._level_stack) - 1, -1, -1):
            if self._level_stack[index][0] == tag:
                self._level_stack.pop(index)
                break

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0 or not data.strip():
            self._chunks.append(data)
            return
        self._chunks.append(self._pattern.sub(self._replace_match, data))

    def handle_entityref(self, name: str) -> None:
        self._chunks.append(f"&{name};")

    def handle_charref(self, name: str) -> None:
        self._chunks.append(f"&#{name};")

    def handle_comment(self, data: str) -> None:
        self._chunks.append(f"<!--{data}-->")

    def handle_decl(self, decl: str) -> None:
        self._chunks.append(f"<!{decl}>")

    def handle_pi(self, data: str) -> None:
        self._chunks.append(f"<?{data}>")

    def output(self) -> str:
        return "".join(self._chunks)


def annotate_glossary_terms(body_html: str, glossary: Glossary, *, skip: bool = False) -> str:
    """Wrap first per-track prose mentions of glossary terms without altering code/links/escapes."""
    if skip:
        return body_html
    pattern, table = _inline_phrase_table(glossary)
    if pattern is None:
        return body_html
    annotator = _InlineTermAnnotator(pattern, table)
    annotator.feed(body_html)
    annotator.close()
    return annotator.output()
