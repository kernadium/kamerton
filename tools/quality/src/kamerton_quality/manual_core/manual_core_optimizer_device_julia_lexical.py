"""Bounded lexical helpers for Julia optimizer-device source enforcement."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import PurePosixPath

IMPORT = re.compile(r"(?m)^[ \t]*(using|import)[ \t]+([^;\n]+)")


def _import_target_pattern(*, function_names: bool = False) -> re.Pattern[str]:
    suffix = "!?" if function_names else ""
    identifier_tail = rf"[A-Za-z_0-9]*{suffix}"
    return re.compile(
        rf"(?P<path>\.?[A-Za-z_]{identifier_tail}(?:\.[@A-Za-z_]{identifier_tail})*)"
        rf"(?:[ \t]+as[ \t]+(?P<alias>[A-Za-z_]{identifier_tail}))?\Z"
    )


IMPORT_TARGET = _import_target_pattern()
NATIVE_IMPORT_TARGET = _import_target_pattern(function_names=True)
QUALIFIED_REFERENCE = re.compile(
    r"\b[A-Za-z_][A-Za-z_0-9]*(?:[ \t]*\.[ \t]*@?[A-Za-z_][A-Za-z_0-9]*)+"
)
DYNAMIC_SOURCE = re.compile(
    r"(?:\b(?:Base\.)?(?:eval|include|include_string|require)[ \t]*\(|@(?:eval|require)\b)"
)
STATIC_INCLUDE = re.compile(r'\binclude[ \t]*\([ \t]*"(?P<path>[^"\\]+)"[ \t]*\)')
POLICY_ROOTS = frozenset(
    {
        "Enzyme",
        "Flux",
        "Lux",
        "Optim",
        "Optimisers",
        "Optimization",
        "Zygote",
    }
)
_POLICY_SEGMENTS = frozenset({"autodiff", "optim", "optimise", "optimizer", "optimisers"})


@dataclass(frozen=True, slots=True)
class JuliaImportTarget:
    """One statically parsed Julia import path and its local binding."""

    path: str
    alias: str


@dataclass(slots=True)
class _JuliaLexState:
    source: str
    code: list[str]
    commentless: list[str]
    index: int = 0
    block_depth: int = 0
    string_delimiter: str = ""
    escaped: bool = False
    executable_interpolation_offset: int | None = None


def blank(characters: list[str], start: int, stop: int) -> None:
    """Replace non-newline source bytes with spaces over one bounded span."""

    for index in range(start, stop):
        if characters[index] != "\n":
            characters[index] = " "


def _starts_character_literal(source: str, index: int) -> bool:
    if source[index] != "'":
        return False
    previous = source[index - 1] if index else " "
    return previous.isspace() or previous in "([{,:;=+-*/%^&|<>!?"


def _scan_block_comment(state: _JuliaLexState) -> bool:
    if not state.block_depth:
        return False
    if state.source.startswith("#=", state.index):
        stop = state.index + 2
        blank(state.code, state.index, stop)
        blank(state.commentless, state.index, stop)
        state.block_depth += 1
    elif state.source.startswith("=#", state.index):
        stop = state.index + 2
        blank(state.code, state.index, stop)
        blank(state.commentless, state.index, stop)
        state.block_depth -= 1
    else:
        stop = state.index + 1
        blank(state.code, state.index, stop)
        blank(state.commentless, state.index, stop)
    state.index = stop
    return True


def _scan_string(state: _JuliaLexState) -> bool:
    if not state.string_delimiter:
        return False
    if (
        state.executable_interpolation_offset is None
        and not state.escaped
        and state.source.startswith("$(", state.index)
    ):
        state.executable_interpolation_offset = state.index
    blank(state.code, state.index, state.index + 1)
    if state.escaped:
        state.escaped = False
        state.index += 1
    elif state.source[state.index] == "\\":
        state.escaped = True
        state.index += 1
    elif state.source.startswith(state.string_delimiter, state.index):
        blank(state.code, state.index, state.index + len(state.string_delimiter))
        state.index += len(state.string_delimiter)
        state.string_delimiter = ""
    else:
        state.index += 1
    return True


def _start_block_comment(state: _JuliaLexState) -> bool:
    if not state.source.startswith("#=", state.index):
        return False
    stop = state.index + 2
    blank(state.code, state.index, stop)
    blank(state.commentless, state.index, stop)
    state.block_depth = 1
    state.index = stop
    return True


def _start_line_comment(state: _JuliaLexState) -> bool:
    if state.source[state.index] != "#":
        return False
    stop = state.source.find("\n", state.index)
    stop = len(state.source) if stop < 0 else stop
    blank(state.code, state.index, stop)
    blank(state.commentless, state.index, stop)
    state.index = stop
    return True


def _start_string(state: _JuliaLexState) -> bool:
    if state.source.startswith('"""', state.index):
        delimiter = '"""'
    elif state.source[state.index] in {'"', "`"} or _starts_character_literal(
        state.source, state.index
    ):
        delimiter = state.source[state.index]
    else:
        return False
    blank(state.code, state.index, state.index + len(delimiter))
    state.string_delimiter = delimiter
    state.index += len(delimiter)
    return True


def lex_julia(source: str) -> tuple[str, str, bool, int | None]:
    """Mask comments and literals while retaining byte-position line mapping."""

    state = _JuliaLexState(source, list(source), list(source))
    scanners = (_scan_block_comment, _scan_string, _start_block_comment, _start_line_comment)
    while state.index < len(source):
        if any(scanner(state) for scanner in scanners):
            continue
        if _start_string(state):
            continue
        state.index += 1
    valid = not state.block_depth and not state.string_delimiter
    return (
        "".join(state.code),
        "".join(state.commentless),
        valid,
        state.executable_interpolation_offset,
    )


def normalize_reference(reference: str) -> str:
    """Normalize spacing, macro markers, and one leading Julia relative dot."""

    return re.sub(r"[ \t@]", "", reference).lstrip(".")


def line_number(source: str, offset: int) -> int:
    """Return the one-based source line containing an offset."""

    return source.count("\n", 0, offset) + 1


def reference_root(reference: str) -> str:
    """Return the leading Julia namespace segment."""

    return reference.partition(".")[0]


def reference_is_permitted(reference: str, namespaces: tuple[str, ...]) -> bool:
    """Return whether a reference is at or below one permitted namespace."""

    return any(
        reference == namespace or reference.startswith(f"{namespace}.") for namespace in namespaces
    )


def reference_uses_adapter(reference: str) -> bool:
    """Return whether a qualified reference crosses into an adapter role."""

    return any(
        segment.casefold() in {"adapter", "backend_adapter"}
        or segment.casefold().endswith("optimizer_adapter")
        for segment in reference.split(".")
    )


def reference_uses_policy(reference: str) -> bool:
    """Return whether a reference crosses into optimizer-policy ownership."""

    if reference_root(reference) == "Kamerton":
        return False
    segments = tuple(segment.casefold() for segment in reference.split("."))
    return reference_root(reference) in POLICY_ROOTS or bool(
        _POLICY_SEGMENTS.intersection(segments)
    )


def resolve_reference(reference: str, aliases: dict[str, str]) -> str:
    """Resolve one statically observed leading import alias."""

    root, separator, remainder = reference.partition(".")
    resolved_root = aliases.get(root, root)
    return f"{resolved_root}.{remainder}" if separator else resolved_root


def reserved_device_program(path: PurePosixPath) -> bool:
    """Return whether a path reserves the optimizer-device program role."""

    parts = tuple(part.casefold() for part in path.parts)
    if path.parent == PurePosixPath("src/julia/Kamerton/src/compute/optimizer"):
        return True
    return path.name.casefold().endswith("optimizer_device_program.jl") or any(
        parts[index : index + 2] == ("optimizer", "device_program")
        for index in range(len(parts) - 1)
    )


def reserved_adapter(path: PurePosixPath) -> bool:
    """Return whether a path reserves the optimizer backend-adapter role."""

    return path == PurePosixPath(
        "src/julia/Kamerton/ext/runner/reactant_runner_training.jl"
    ) or path.name.casefold().endswith("optimizer_adapter.jl")


def _split_alias(
    target: str, target_pattern: re.Pattern[str] = IMPORT_TARGET
) -> tuple[str, str] | None:
    matched = target_pattern.fullmatch(target.strip())
    if matched is None:
        return None
    path = normalize_reference(matched.group("path"))
    return path, matched.group("alias") or path.rpartition(".")[2]


def parse_import_targets(
    specification: str, *, target_pattern: re.Pattern[str] = IMPORT_TARGET
) -> tuple[JuliaImportTarget, ...] | None:
    """Parse the bounded static subset of Julia using/import declarations."""

    if specification.rstrip().endswith((",", ":")) or specification.count(":") > 1:
        return None
    module, separator, imported = specification.partition(":")
    if separator:
        base = _split_alias(module, target_pattern)
        if base is None or " as " in module:
            return None
        targets: list[JuliaImportTarget] = []
        for item in imported.split(","):
            parsed = _split_alias(item, target_pattern)
            if parsed is None:
                return None
            path, alias = parsed
            targets.append(JuliaImportTarget(f"{base[0]}.{path}", alias))
        return tuple(targets)
    targets = []
    for item in module.split(","):
        parsed = _split_alias(item, target_pattern)
        if parsed is None:
            return None
        path, alias = parsed
        targets.append(JuliaImportTarget(path, alias))
    return tuple(targets)


__all__: list[str] = []
