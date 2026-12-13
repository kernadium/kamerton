"""Decode compiler-emitted Make dependencies, not shell words or arbitrary Make programs."""

from __future__ import annotations

from .source_inputs import SourceInputError


def _unsupported(reason: str) -> SourceInputError:
    return SourceInputError("compiler dep-info syntax is unsupported: " + reason)


def _backslashes(line: str, cursor: int, *, targets: bool) -> tuple[str, int]:
    start = cursor
    while cursor < len(line) and line[cursor] == "\\":
        cursor += 1
    count = cursor - start
    if cursor == len(line):
        return "\\" * count, cursor
    following = line[cursor]
    if following in " \t":
        if count % 2:
            return "\\" * (count // 2) + following, cursor + 1
        return "\\" * count, cursor
    separator = targets and (cursor + 1 == len(line) or line[cursor + 1] in " \t")
    if following == "#" or (following == ":" and not separator):
        return "\\" * (count - 1) + following, cursor + 1
    return "\\" * count, cursor  # Compiler depfiles leave ordinary backslashes literal.


def _word(line: str, cursor: int, *, targets: bool) -> tuple[str, int]:
    result: list[str] = []
    while cursor < len(line):
        character = line[cursor]
        if character in " \t" or (targets and character == ":"):
            break
        if character in "#;|":
            raise _unsupported("unescaped comment, recipe or order-only syntax")
        if character == "\\":
            decoded, cursor = _backslashes(line, cursor, targets=targets)
            result.append(decoded)
        elif character == "$":
            if line[cursor : cursor + 2] != "$$":
                raise _unsupported("unescaped dollar or Make expansion")
            result.append("$")
            cursor += 2
        else:
            result.append(character)  # Quotes have no shell meaning in a Make filename.
            cursor += 1
    return "".join(result), cursor


def _rule(line: str) -> tuple[list[str], list[str]]:
    targets: list[str] = []
    dependencies: list[str] = []
    cursor = 0
    separated = False
    while cursor < len(line):
        if line[cursor] in " \t":
            cursor += 1
            continue
        if not separated and line[cursor] == ":":
            separated = True
            cursor += 1
            continue
        word, cursor = _word(line, cursor, targets=not separated)
        if not word:
            raise _unsupported("empty filename")
        (dependencies if separated else targets).append(word)
    if not separated or not targets:
        raise _unsupported("missing dependency target separator")
    return targets, dependencies


def parse_make_dependencies(payload: str, *, expected_target: str | None = None) -> tuple[str, ...]:
    """Return literal dependency filenames from all emitted rules.

    An expected target requires every rule to name that exact single target.
    Without it, Rust's additional output rules and empty source phony rules are
    accepted. Whole-line comments are metadata, never an offload-bundle proof.
    """
    payload = payload.replace("\r\n", "\n")
    if "\0" in payload or "\r" in payload or expected_target == "":
        raise _unsupported("invalid control character or expected target")
    names: list[str] = []
    for line in payload.replace("\\\n", " ").split("\n"):
        if not line.strip():
            continue
        if line.lstrip().startswith("#"):
            if "__CLANG_OFFLOAD_BUNDLE__" in line:
                raise _unsupported(
                    "offload bundle is not complete per-frontend dependency evidence"
                )
            continue
        targets, dependencies = _rule(line)
        if expected_target is not None and targets != [expected_target]:
            raise _unsupported("compiler did not emit the requested dependency target")
        names.extend(dependencies)
    if not names:
        raise _unsupported("dep-info has no inputs")
    return tuple(names)
