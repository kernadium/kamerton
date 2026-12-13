"""One local rule/reason/owner reader; review, not a clock, retires exceptions."""

from __future__ import annotations

import io
import re
import tokenize
from collections.abc import Iterable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from ..registry_values import RegistryError, SourceFinding
from ..source_ownership.source_ownership_roots import CPP_SOURCE_SUFFIXES

RULES = frozenset(
    {
        "SOURCE_MODULE_SIZE",
        "SOURCE_FUNCTION_SIZE",
        "SOURCE_CLASS_SIZE",
        "SOURCE_COMPLEXITY",
        "SOURCE_FOLDER_SIZE",
    }
)
_MARKER = "source-exception:"
_FIELDS = re.compile(
    r"rules=(?P<rules>[A-Z_,]+); reason=(?P<reason>[^;]+); owner=(?P<owner>[^;]+)\Z"
)
_NATIVE = re.compile(
    r"(?:#\s*noqa:\s*C901\s*(?:#\s*)?|//\s*NOLINTNEXTLINE\(readability-function-size\))\s*$"
)


@dataclass(frozen=True, slots=True)
class SourceException:
    line_number: int
    target_line: int
    rules: frozenset[str]
    native: bool


def masked_comments(code: str, visible_comments: str) -> tuple[tuple[int, str], ...]:
    """Both supplied masks retain offsets; only actual comments survive their difference."""

    comments = "".join(
        visible if visible != masked else ("\n" if visible == "\n" else " ")
        for masked, visible in zip(code, visible_comments, strict=True)
    )
    return tuple(
        (number, text.strip())
        for number, text in enumerate(comments.splitlines(), 1)
        if text.strip()
    )


def hash_comments(source: str) -> tuple[tuple[int, str], ...]:
    """Python/Mojo hash comments, excluding strings; malformed syntax is the audit's job."""

    comments: list[tuple[int, str]] = []
    with suppress(IndentationError, tokenize.TokenError):
        comments.extend(
            (token.start[0], token.string)
            for token in tokenize.generate_tokens(io.StringIO(source).readline)
            if token.type == tokenize.COMMENT
        )
    return tuple(comments)


def read_source_exceptions(
    comments: Sequence[tuple[int, str]],
    declarations: Iterable[tuple[str, int]],
    *,
    native_language: str | None = None,
) -> tuple[tuple[SourceException, ...], tuple[int, ...]]:
    """Adjacent declaration or first-line file scope only; incomplete/ambiguous sites refuse."""

    spans = tuple(declarations)
    records: list[SourceException] = []
    invalid: list[int] = []
    for line, comment in comments:
        if _MARKER not in comment:
            continue
        prefix, _, metadata = comment.partition(_MARKER)
        match = _FIELDS.fullmatch(metadata.strip().removesuffix("*/").strip())
        if match is None:
            invalid.append(line)
            continue
        rules = frozenset(match["rules"].split(","))
        native = _NATIVE.fullmatch(prefix.strip()) is not None
        target = _exception_target(line, rules, spans, native_language if native else None)
        duplicate = any(record.target_line == target and record.rules & rules for record in records)
        # A native suppression disables a complexity measurement, so it must name that rule; the
        # C++ form may also carry the code-line function size this audit measures, never alone,
        # and never a file, class or folder ceiling.
        native_rules = (
            rules == {"SOURCE_COMPLEXITY"}
            if "noqa" in prefix
            else "SOURCE_COMPLEXITY" in rules
            and rules <= {"SOURCE_FUNCTION_SIZE", "SOURCE_COMPLEXITY"}
        )
        plain = prefix.strip() in {"#", "//", "/*", "*", ""}
        correct_native = native_language == ("python" if "noqa" in prefix else "cpp")
        if (
            not rules
            or not rules <= RULES
            or len(rules) != len(match["rules"].split(","))
            or not match["reason"].strip()
            or not match["owner"].strip()
            or re.fullmatch(r"[A-Za-z0-9_./@ -]+", match["owner"].strip()) is None
            or re.search(
                r"noqa\s*:|\bNOLINT\w*\b|\bNOSONAR\b|type:\s*ignore|#\s*pragma",
                metadata,
                re.IGNORECASE,
            )
            or target is None
            or duplicate
            or not (native or plain)
            or (native and (not native_rules or not correct_native))
            or (native and target != line + (native_language == "cpp"))
            or (
                not native and native_language in {"python", "cpp"} and "SOURCE_COMPLEXITY" in rules
            )
        ):
            invalid.append(line)
            continue
        records.append(SourceException(line, target, rules, native))
    return tuple(records), tuple(invalid)


def _exception_target(
    line: int, rules: frozenset[str], spans: Sequence[tuple[str, int]], native: str | None = None
) -> int | None:
    if rules in ({"SOURCE_MODULE_SIZE"}, {"SOURCE_FOLDER_SIZE"}):
        return 1 if line == 1 else None
    kind = "class" if rules == {"SOURCE_CLASS_SIZE"} else "function"
    if not rules <= (
        {"SOURCE_CLASS_SIZE"} if kind == "class" else {"SOURCE_FUNCTION_SIZE", "SOURCE_COMPLEXITY"}
    ):
        return None
    positions = (
        {line} if native == "python" else {line + 1} if native == "cpp" else {line, line + 1}
    )
    targets = {start for span_kind, start in spans if span_kind == kind and start in positions}
    return next(iter(targets)) if len(targets) == 1 else None


def apply_source_exceptions(
    path: Path,
    findings: Sequence[SourceFinding],
    comments: Sequence[tuple[int, str]],
    declarations: Iterable[tuple[str, int]],
    *,
    native_language: str | None = None,
) -> list[SourceFinding]:
    records, invalid = read_source_exceptions(
        comments, declarations, native_language=native_language
    )
    retained = [
        finding
        for finding in findings
        if not any(
            (
                finding.rule_id in record.rules
                and (
                    finding.rule_id == "SOURCE_MODULE_SIZE"
                    or finding.line_number == record.target_line
                )
            )
            or (
                finding.rule_id == "SOURCE_SUPPRESSION_FORBIDDEN"
                and record.native
                and finding.line_number == record.line_number
                and finding.message != "C++ pragma suppression"
            )
            for record in records
        )
    ]
    retained.extend(
        SourceFinding(
            path,
            line,
            "SOURCE_SUPPRESSION_FORBIDDEN",
            "local exception requires adjacent rule/reason/owner and exact native scope",
        )
        for line in invalid
    )
    return retained


def regular_source_paths(roots: Iterable[Path], pattern: str) -> tuple[Path, ...]:
    """Collect sorted unique non-symlink regular files matching ``pattern`` under ``roots``."""

    paths: list[Path] = []
    for root in roots:
        if root.is_dir():
            paths.extend(
                path for path in root.rglob(pattern) if path.is_file() and not path.is_symlink()
            )
    return tuple(sorted(set(paths)))


def exception_count(
    path: Path, comments: Sequence[tuple[int, str]], declarations: Iterable[tuple[str, int]]
) -> int:
    """Count reviewed sites even below the ceiling: there is deliberately no stale detector."""

    native = (
        "python" if path.suffix == ".py" else "cpp" if path.suffix in CPP_SOURCE_SUFFIXES else None
    )
    records, invalid = read_source_exceptions(comments, declarations, native_language=native)
    if invalid:
        raise RegistryError(f"{path}:{invalid[0]}: SOURCE_SUPPRESSION_FORBIDDEN")
    return len(records)
