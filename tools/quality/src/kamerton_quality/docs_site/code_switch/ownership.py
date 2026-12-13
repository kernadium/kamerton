"""Fail-closed symbol, ownership, and comment checks for quoted code-switch excerpts."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

_PROHIBITED_EXCERPT_PHRASES: tuple[str, ...] = ("The exact optimizer bytes",)
_RUST_ITEM_PREFIX = r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:const\s+)?(?:unsafe\s+)?"
_CSHARP_MODIFIERS = (
    r"(?:(?:public|private|internal|protected|static|readonly|virtual|override|"
    r"sealed|async|unsafe|extern|new|partial)\s+)+"
)
_CSHARP_RETURN_TYPE = r"[A-Za-z_][A-Za-z0-9_.]*(?:<[^<>]+>)?(?:\[\])?\??"
_SYMBOL_PREFIX_PATTERNS: dict[str, str] = {
    "python": r"^\s*(?:async\s+)?(?:def|class)\s+{name}\b",
    "mojo": r"^\s*(?:def|fn|struct)\s+{name}\b",
    "rust": _RUST_ITEM_PREFIX + r"(?:fn|struct|enum|impl)\s+{name}\b",
    "julia": r"^\s*(?:function\s+(?:[A-Za-z0-9_]+\.)?{name}\b|{name}\s*\()",
    "csharp": r"^\s*" + _CSHARP_MODIFIERS + _CSHARP_RETURN_TYPE + r"\s+{name}\s*(?:<[^>]+>)?\s*\(",
}
_CPP_LINE_COMMENT = re.compile(r"//[^\n]*")
_CPP_BLOCK_COMMENT = re.compile(r"/\*[\s\S]*?\*/")
_CPP_CALL_KEYWORDS = frozenset(
    {
        "alignof",
        "case",
        "catch",
        "co_await",
        "co_return",
        "co_yield",
        "decltype",
        "delete",
        "do",
        "else",
        "for",
        "if",
        "new",
        "return",
        "sizeof",
        "switch",
        "throw",
        "while",
    }
)
_CPP_PRECEDING_TYPE = re.compile(r"(?:[A-Za-z_][A-Za-z0-9_]*|>|\*|&)\s*$")
_CPP_PRECEDING_WORD = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*$")
_CPP_DEF_TAIL = re.compile(
    r"^(?:\s*(?:const|volatile|override|final|mutable|noexcept(?:\([^)]*\))?|"
    r"->\s*[^;{]+))*\s*\{"
)


@dataclass(frozen=True)
class UsageProof:
    """One repository file + required substring proving a shared file is used by an engine."""

    file: str
    contains: str


@dataclass(frozen=True)
class OwnershipSubject:
    """Variant metadata checked against engine code roots and shared usage proofs."""

    file: str
    reference: bool
    engine: str | None
    engines: tuple[str, ...]
    verified_by: Mapping[str, tuple[UsageProof, ...]]
    where: str


def check_excerpt_prohibited_text(excerpt: list[str], where: str) -> None:
    """Refuse excerpts that publish stale or contract-contradicting source comments."""
    joined = "\n".join(excerpt)
    for phrase in _PROHIBITED_EXCERPT_PHRASES:
        if phrase in joined:
            raise ValueError(f"{where}: excerpt publishes prohibited comment text {phrase!r}")


def _matching_paren_end(text: str, open_index: int) -> int | None:
    depth = 0
    for idx in range(open_index, len(text)):
        char = text[idx]
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return idx + 1
    return None


def _cpp_symbol_defined(window: list[str], leaf: str) -> bool:
    cleaned = _CPP_LINE_COMMENT.sub("", _CPP_BLOCK_COMMENT.sub(" ", "\n".join(window)))
    header = re.compile(rf"(?<![A-Za-z0-9_.>])\b{re.escape(leaf)}\s*(?:<[^>]+>)?\s*\(")
    for match in header.finditer(cleaned):
        prefix = cleaned[: match.start()].rstrip()
        if not _CPP_PRECEDING_TYPE.search(prefix):
            continue
        word_hit = _CPP_PRECEDING_WORD.search(prefix)
        if word_hit is not None and word_hit.group(1) in _CPP_CALL_KEYWORDS:
            continue
        close_pos = _matching_paren_end(cleaned, match.end() - 1)
        if close_pos is not None and _CPP_DEF_TAIL.match(cleaned[close_pos:]):
            return True
    return False


def _symbol_defined_at_or_before(lines: list[str], end: int, lang: str, symbol: str) -> bool:
    leaf = symbol.rsplit(".", maxsplit=1)[-1]
    window = lines[:end]
    if lang == "cpp":
        found = _cpp_symbol_defined(window, leaf)
    else:
        pattern = re.compile(_SYMBOL_PREFIX_PATTERNS[lang].format(name=re.escape(leaf)))
        found = any(pattern.search(line) for line in window)
    if not found:
        return False
    if "." not in symbol:
        return True
    owner = re.escape(symbol.split(".", maxsplit=1)[0])
    owner_re = rf"\b(?:class|struct|record|interface)\s+{owner}\b"
    return any(re.search(owner_re, line) for line in window)


def check_symbol_exists(lines: list[str], end: int, lang: str, symbol: str, where: str) -> None:
    """Refuse fabricated or mistyped function labels on quoted code excerpts."""
    if not _symbol_defined_at_or_before(lines, end, lang, symbol):
        raise ValueError(f"{where}: symbol {symbol!r} is not defined at or before the excerpt")


def _file_under_root(relative_file: str, code_root: str) -> bool:
    prefix = code_root.rstrip("/") + "/"
    return relative_file.startswith(prefix)


def _check_engine_usage_proofs(
    root: Path,
    subject: OwnershipSubject,
    engine_id: str,
    code_root: str,
) -> None:
    proofs = subject.verified_by.get(engine_id, ())
    if not proofs:
        relation = (
            f"is shared across multiple engines including {engine_id}"
            if _file_under_root(subject.file, code_root)
            else f"is outside {engine_id}'s code root {code_root!r}"
        )
        raise ValueError(
            f"{subject.where}: {subject.file!r} {relation} and has no verified_by usage proof"
        )
    if not _file_under_root(proofs[0].file, code_root):
        raise ValueError(
            f"{subject.where}: first verified_by proof for {engine_id} must live under "
            f"{code_root!r}"
        )
    for proof in proofs:
        proof_path = root / proof.file
        if not proof_path.is_file():
            raise ValueError(f"{subject.where}: verified_by proof file missing: {proof.file!r}")
        if proof.contains not in proof_path.read_text(encoding="utf-8"):
            raise ValueError(
                f"{subject.where}: verified_by proof {proof.file!r} lacks {proof.contains!r}"
            )


def _check_reference_variant(subject: OwnershipSubject) -> None:
    if subject.engine is not None or subject.engines:
        raise ValueError(f"{subject.where}: reference variant must not map to engines")
    if not subject.file.startswith("canonical-reference/"):
        raise ValueError(f"{subject.where}: reference variant must quote canonical-reference/")


def check_variant_ownership(
    root: Path,
    subject: OwnershipSubject,
    engine_roots: Mapping[str, str],
) -> None:
    """Verify every mapped source file belongs to (or has checked usage proof for) every engine."""
    if subject.reference:
        _check_reference_variant(subject)
        return
    targets = tuple(dict.fromkeys(eid for eid in (subject.engine, *subject.engines) if eid))
    if not targets:
        raise ValueError(f"{subject.where}: non-reference variant must map to at least one engine")
    extra_proofs = sorted(set(subject.verified_by) - set(targets))
    if extra_proofs:
        raise ValueError(
            f"{subject.where}: verified_by names unmapped engine(s): {', '.join(extra_proofs)}"
        )
    if not engine_roots:
        raise ValueError(f"{subject.where}: engine_roots must be non-empty for ownership checks")
    shared_variant = len(targets) > 1
    for engine_id in targets:
        code_root = engine_roots.get(engine_id)
        if code_root is None:
            raise ValueError(
                f"{subject.where}: engine {engine_id!r} has no declared code root in engine_roots"
            )
        needs_proof = shared_variant or not _file_under_root(subject.file, code_root)
        if needs_proof or engine_id in subject.verified_by:
            _check_engine_usage_proofs(root, subject, engine_id, code_root)
