"""Policy loading and HTML/Markdown extraction of text visible to Guided readers."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

POLICY_FILE = "data/readability-policy.json"
POLICY_SCHEMA = "kamerton.docs-readability-policy/v1"

_MATH_DISCLOSURE = re.compile(
    r'<details\b[^>]*class="[^"]*\bmaths-disclosure\b[^"]*"[^>]*>(.*?)</details>',
    re.DOTALL,
)
_GUIDED_MD = re.compile(r"^:::guided\s*\n(.*?)^:::\s*$", re.MULTILINE | re.DOTALL)
_EXPERT_MD = re.compile(r"^:::expert\s*\n(.*?)^:::\s*$", re.MULTILINE | re.DOTALL)
_MD_HEADING_OR_TABLE = re.compile(r"^(?:#{1,6}\s|\||```|---+\s*$)")
_BLOCK_TAGS = frozenset({"p", "li", "dd", "blockquote", "figcaption"})
_VOID_TAGS = frozenset(
    {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "wbr"}
)
_SKIP_TAGS = frozenset({"pre", "script", "style", "svg", "table", "noscript"})
_SKIP_CLASSES = frozenset(
    {
        "citations",
        "glossary-aliases",
        "glossary-meta",
        "glossary-controls",
        "glossary-status",
        "cs-panel-badge",
        "cs-engine-link",
        "card-kicker",
        "card-meta",
        "hero-eyebrow",
        "hero-ctas",
        "strip-note",
        "engine-strip",
    }
)


@dataclass(frozen=True)
class ReadabilityPolicy:
    """Agreed reading-ease thresholds and explicit, reasoned exclusions."""

    max_paragraph_fk_grade: float
    max_page_fk_grade: float
    max_paragraph_avg_sentence_words: float
    max_sentence_words: int
    min_words_for_fk: int
    min_disclosure_reading_words: int
    single_track_page_exclusions: dict[str, str]


def _require_number(table: dict[str, object], key: str) -> float:
    value = table.get(key)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{POLICY_FILE}: agreed_level.{key} must be a number")
    return float(value)


def load_readability_policy(source: Path) -> ReadabilityPolicy:
    """Load and validate ``readability-policy.json`` fail-closed."""
    document = json.loads((source / POLICY_FILE).read_bytes())
    if not isinstance(document, dict) or document.get("schema") != POLICY_SCHEMA:
        raise ValueError(f"{POLICY_FILE}: schema must be {POLICY_SCHEMA}")
    level = document.get("agreed_level")
    if not isinstance(level, dict):
        raise ValueError(f"{POLICY_FILE}: missing agreed_level object")
    exclusions = document.get("single_track_page_exclusions")
    if not isinstance(exclusions, dict) or not all(
        isinstance(slug, str) and isinstance(reason, str) and reason.strip()
        for slug, reason in exclusions.items()
    ):
        raise ValueError(
            f"{POLICY_FILE}: single_track_page_exclusions must map page slugs to non-empty reasons"
        )
    elem_exclusions = document.get("element_exclusions")
    if not isinstance(elem_exclusions, list) or not elem_exclusions:
        raise ValueError(f"{POLICY_FILE}: element_exclusions must be a non-empty list")
    return ReadabilityPolicy(
        max_paragraph_fk_grade=_require_number(level, "max_paragraph_fk_grade"),
        max_page_fk_grade=_require_number(level, "max_page_fk_grade"),
        max_paragraph_avg_sentence_words=_require_number(level, "max_paragraph_avg_sentence_words"),
        max_sentence_words=int(_require_number(level, "max_sentence_words")),
        min_words_for_fk=int(_require_number(level, "min_words_for_fk")),
        min_disclosure_reading_words=int(_require_number(level, "min_disclosure_reading_words")),
        single_track_page_exclusions=dict(exclusions),
    )


class _GuidedVisibleExtractor(HTMLParser):
    """Extract text visible to Guided readers: Guided blocks and optionally shared prose."""

    def __init__(self, *, include_shared: bool) -> None:
        super().__init__(convert_charrefs=False)
        self._include_shared = include_shared
        self._stack: list[tuple[str, str | None]] = []
        self._simple_depth = 0
        self._expert_depth = 0
        self._skip_depth = 0
        self._block_depth = 0
        self._current_block: list[str] = []
        self._current_is_simple = False
        self._inline_chunks: list[str] = []
        self.guided_blocks: list[str] = []
        self.shared_blocks: list[str] = []
        self.raw_visible: list[str] = []

    def _is_visible(self) -> bool:
        if self._expert_depth > 0 or self._skip_depth > 0:
            return False
        return self._simple_depth > 0 or self._include_shared

    def _classify_tag(self, tag: str, attr_map: dict[str, str | None]) -> str | None:
        level = attr_map.get("data-level")
        demo = attr_map.get("data-level-demo")
        classes = set((attr_map.get("class") or "").split())
        if level == "expert" or demo == "expert":
            return "expert"
        if level == "simple":
            return "simple"
        if tag == "details" and "maths-disclosure" in classes:
            return "skip"
        if tag in _SKIP_TAGS or bool(classes & _SKIP_CLASSES):
            return "skip"
        return None

    def _is_prose_container(self, tag: str, attr_map: dict[str, str | None]) -> bool:
        if tag in _BLOCK_TAGS:
            return True
        classes = set((attr_map.get("class") or "").split())
        return tag == "span" and "cs-panel-note" in classes

    def _append_token(self, token: str) -> None:
        if not self._is_visible():
            return
        self.raw_visible.append(token)
        if self._block_depth > 0:
            self._current_block.append(token)
        elif self._simple_depth > 0:
            self._inline_chunks.append(token)

    def _flush_inline(self) -> None:
        joined = "".join(self._inline_chunks).strip()
        self._inline_chunks.clear()
        if joined:
            self.guided_blocks.append(joined)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        raw_tag = self.get_starttag_text() or f"<{tag}>"
        if tag in _VOID_TAGS:
            self._append_token(raw_tag)
            return
        role = self._classify_tag(tag, attr_map)
        if role == "expert":
            self._expert_depth += 1
            self._stack.append((tag, "expert"))
            return
        if role == "simple":
            self._simple_depth += 1
            self._stack.append((tag, "simple"))
            return
        if role == "skip":
            self._flush_inline()
            self._skip_depth += 1
            self._stack.append((tag, "skip"))
            return
        is_container = self._is_visible() and self._is_prose_container(tag, attr_map)
        self._stack.append((tag, "block" if is_container else None))
        if is_container:
            if self._block_depth == 0:
                self._flush_inline()
                self._current_is_simple = self._simple_depth > 0
            self._block_depth += 1
        self._append_token(raw_tag)

    def handle_endtag(self, tag: str) -> None:
        role: str | None = None
        for index in range(len(self._stack) - 1, -1, -1):
            if self._stack[index][0] == tag:
                _, role = self._stack.pop(index)
                break
        if role == "expert":
            self._expert_depth = max(0, self._expert_depth - 1)
            return
        if role == "simple":
            self._flush_inline()
            self._simple_depth = max(0, self._simple_depth - 1)
            return
        if role == "skip":
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        self._append_token(f"</{tag}>")
        if role == "block" and self._block_depth > 0:
            self._block_depth -= 1
            if self._block_depth == 0:
                joined = "".join(self._current_block).strip()
                self._current_block.clear()
                if joined:
                    target = self.guided_blocks if self._current_is_simple else self.shared_blocks
                    target.append(joined)

    def handle_data(self, data: str) -> None:
        self._append_token(data)

    def handle_entityref(self, name: str) -> None:
        self._append_token(f"&{name};")

    def handle_charref(self, name: str) -> None:
        self._append_token(f"&#{name};")


def _extract_markdown_blocks(
    source: str, *, include_shared: bool
) -> tuple[list[str], list[str], str]:
    guided_segments = _GUIDED_MD.findall(source)
    guided_blocks: list[str] = []
    for segment in guided_segments:
        cleaned = _MATH_DISCLOSURE.sub("", segment)
        cleaned = re.sub(r"```.*?```", "", cleaned, flags=re.DOTALL)
        for para in re.split(r"\n\s*\n", cleaned):
            text = para.strip()
            if text and not _MD_HEADING_OR_TABLE.match(text):
                guided_blocks.append(text)
    shared_blocks: list[str] = []
    if include_shared and guided_segments:
        stripped = _EXPERT_MD.sub("", _GUIDED_MD.sub("", source))
        stripped = re.sub(r"```.*?```", "", stripped, flags=re.DOTALL)
        stripped = re.sub(r"\A\{[^\n]+\}\n---\n", "", stripped)
        for paragraph in re.split(r"\n\s*\n", stripped):
            text = paragraph.strip()
            if not text or _MD_HEADING_OR_TABLE.match(text) or text.startswith("{{fact:"):
                continue
            shared_blocks.append(text)
    raw = "\n".join([*guided_blocks, *shared_blocks])
    return guided_blocks, shared_blocks, raw


def extract_visible_blocks(
    source: str, *, markdown: bool, include_shared: bool
) -> tuple[list[str], list[str], str]:
    """Return ``(guided_blocks, shared_blocks, visible_raw)`` for one page."""
    if markdown:
        return _extract_markdown_blocks(source, include_shared=include_shared)
    extractor = _GuidedVisibleExtractor(include_shared=include_shared)
    extractor.feed(source)
    extractor.close()
    return extractor.guided_blocks, extractor.shared_blocks, "".join(extractor.raw_visible)
