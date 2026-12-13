"""Lexical Rust module-tree walking, cfg evaluation, and test-function discovery."""

from __future__ import annotations

import posixpath
import re
from dataclasses import dataclass
from pathlib import Path

from .gate_registry import RegistryError

_RUST_TEST_NAME = re.compile(r"(^|/)(?:[^/]*_tests?|tests)\.rs$")
_RUST_TEST_ATTR = re.compile(r"#\[(?:[\w:]+::)?(?:test|rstest)\b")
_RSTEST_ATTR = re.compile(r"#\[(?:[\w:]+::)?rstest\b")
_RUST_TEST_FN = re.compile(
    r"((?:#\[(?:[^\[\]]|\[[^\[\]]*\])*\]\s*)+)"
    r"(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?fn\s+(\w+)"
)
_MOD_DECL = re.compile(
    r"((?:#\[(?:[^\[\]]|\[[^\[\]]*\])*\]\s*)*)"
    r"(?:pub(?:\([^)]*\))?\s+)?mod\s+(\w+)\s*(;|\{)"
)
_INCLUDE_CALL = re.compile(r"\binclude!\s*\(")
_INCLUDE_MACRO = re.compile(r'\binclude!\s*\(\s*"([^"]+)"\s*\)')
_PATH_ATTR = re.compile(r'#\[path\s*=\s*"([^"]+)"\]')
_OUTER_CFG = re.compile(r"#\s*\[\s*cfg\s*\(")
_INNER_CFG = re.compile(r"#!\s*\[\s*cfg\s*\(")
_MACRO_RULES = re.compile(r"\bmacro_rules!\s+\w+\s*([\{\(\[])")
_FEATURE_PREDICATE = re.compile(r'feature\s*=\s*"([^"]+)"')
_TARGET_OS_PREDICATE = re.compile(r'target_os\s*=\s*"([^"]+)"')
_TARGET_FAMILY_PREDICATE = re.compile(r'target_family\s*=\s*"([^"]+)"')
_TARGET_ARCH_PREDICATE = re.compile(r'target_arch\s*=\s*"([^"]+)"')
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")


@dataclass(frozen=True, slots=True)
class RustTestFunction:
    """One Rust test function with its module path inside the file and active cfg predicates."""

    module_path: str
    name: str
    cfgs: tuple[str, ...]
    is_rstest: bool

    @property
    def full_name(self) -> str:
        return f"{self.module_path}::{self.name}" if self.module_path else self.name


@dataclass(frozen=True, slots=True)
class TargetEnvironment:
    """Target platform and feature set evaluated against Rust #[cfg(...)] predicates."""

    features: frozenset[str]
    target_os: str
    target_family: str
    target_arch: str


@dataclass(frozen=True, slots=True)
class _ModuleContext:
    root: Path
    rel_path: str
    environment: TargetEnvironment
    child_queue: list[tuple[str, bool, str]]


@dataclass(frozen=True, slots=True)
class _ScannedRust:
    unmasked: str
    masked: str

    def slice(self, start: int, end: int) -> _ScannedRust:
        return _ScannedRust(self.unmasked[start:end], self.masked[start:end])


def environment_for_target(features: frozenset[str], target_triple: str) -> TargetEnvironment:
    if "wasm32" in target_triple:
        return TargetEnvironment(features, "unknown", "wasm", "wasm32")
    arch = target_triple.split("-", 1)[0] if target_triple else "x86_64"
    return TargetEnvironment(features, "linux", "unix", arch)


def _skip_block_comment(text: str, start: int) -> int:
    depth = 1
    cursor = start + 2
    length = len(text)
    while cursor < length and depth:
        pair = text[cursor : cursor + 2]
        if pair == "/*":
            depth += 1
            cursor += 2
        elif pair == "*/":
            depth -= 1
            cursor += 2
        else:
            cursor += 1
    return cursor


def _skip_raw_string(text: str, start: int) -> int | None:
    cursor = start + 1
    length = len(text)
    while cursor < length and text[cursor] == "#":
        cursor += 1
    if cursor >= length or text[cursor] != '"':
        return None
    closing = '"' + "#" * (cursor - start - 1)
    end_pos = text.find(closing, cursor + 1)
    return length if end_pos == -1 else end_pos + len(closing)


def _skip_quoted_string(text: str, start: int) -> int:
    cursor = start + 1
    length = len(text)
    while cursor < length:
        if text[cursor] == "\\":
            cursor += 2
        elif text[cursor] == '"':
            return cursor + 1
        else:
            cursor += 1
    return length


def _skip_escaped_char_literal(text: str, start: int) -> int | None:
    length = len(text)
    if start + 3 >= length:
        return None
    escape = text[start + 2]
    if escape == "x":
        valid = (
            start + 5 < length
            and text[start + 3] in _HEX_DIGITS
            and text[start + 4] in _HEX_DIGITS
            and text[start + 5] == "'"
        )
        return start + 6 if valid else None
    if escape == "u" and start + 3 < length and text[start + 3] == "{":
        cursor = start + 4
        has_digit = False
        while cursor < length and (text[cursor] in _HEX_DIGITS or text[cursor] == "_"):
            has_digit = has_digit or text[cursor] in _HEX_DIGITS
            cursor += 1
        if has_digit and cursor + 1 < length and text[cursor] == "}" and text[cursor + 1] == "'":
            return cursor + 2
        return None
    return start + 4 if text[start + 3] == "'" else None


def _skip_char_literal(text: str, start: int) -> int | None:
    if start + 2 >= len(text):
        return None
    if text[start + 1] == "\\":
        return _skip_escaped_char_literal(text, start)
    if text[start + 1] not in ("'", "\n", "\r") and text[start + 2] == "'":
        return start + 3
    return None


def _consume_rust_literal(text: str, cursor: int) -> int | None:
    char = text[cursor]
    if char == '"':
        return _skip_quoted_string(text, cursor)
    if char == "'":
        return _skip_char_literal(text, cursor)
    if char == "r" and cursor + 1 < len(text) and text[cursor + 1] in '#"':
        return _skip_raw_string(text, cursor)
    return None


def _mask_preserving_newlines(literal: str) -> str:
    return "".join("\n" if char == "\n" else " " for char in literal)


def _split_rust_surfaces(text: str) -> _ScannedRust:
    unmasked: list[str] = []
    masked: list[str] = []
    cursor = 0
    length = len(text)
    while cursor < length:
        pair = text[cursor : cursor + 2]
        if pair == "//":
            newline = text.find("\n", cursor)
            if newline == -1:
                break
            unmasked.append("\n")
            masked.append("\n")
            cursor = newline + 1
        elif pair == "/*":
            unmasked.append(" ")
            masked.append(" ")
            cursor = _skip_block_comment(text, cursor)
        elif (literal_end := _consume_rust_literal(text, cursor)) is not None:
            literal = text[cursor:literal_end]
            unmasked.append(literal)
            masked.append(_mask_preserving_newlines(literal))
            cursor = literal_end
        else:
            char = text[cursor]
            unmasked.append(char)
            masked.append(char)
            cursor += 1
    return _ScannedRust("".join(unmasked), "".join(masked))


def strip_rust_comments(text: str, *, mask_strings: bool = False) -> str:
    """Strip line and nested block comments while preserving or masking literals."""
    surfaces = _split_rust_surfaces(text)
    return surfaces.masked if mask_strings else surfaces.unmasked


def _find_matching_delimiter(text: str, open_pos: int) -> int:
    opener = text[open_pos]
    closer = {"{": "}", "(": ")", "[": "]"}[opener]
    depth = 1
    cursor = open_pos + 1
    length = len(text)
    while cursor < length and depth:
        if text[cursor] == opener:
            depth += 1
        elif text[cursor] == closer:
            depth -= 1
        cursor += 1
    if depth != 0:
        raise RegistryError(f"Unclosed Rust delimiter {opener!r}")
    return cursor


def _blank_macro_rules(surfaces: _ScannedRust) -> _ScannedRust:
    unmasked_parts: list[str] = []
    masked_parts: list[str] = []
    cursor = 0
    while (match := _MACRO_RULES.search(surfaces.masked, cursor)) is not None:
        end_pos = _find_matching_delimiter(surfaces.masked, match.end() - 1)
        unmasked_parts.append(surfaces.unmasked[cursor : match.start()])
        masked_parts.append(surfaces.masked[cursor : match.start()])
        blank = " " * (end_pos - match.start())
        unmasked_parts.append(blank)
        masked_parts.append(blank)
        cursor = end_pos
    unmasked_parts.append(surfaces.unmasked[cursor:])
    masked_parts.append(surfaces.masked[cursor:])
    return _ScannedRust("".join(unmasked_parts), "".join(masked_parts))


def _scan_rust_code(raw: str) -> _ScannedRust:
    return _blank_macro_rules(_split_rust_surfaces(raw))


def _split_top_level(expr: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    current: list[str] = []
    for char in expr:
        if char == "(":
            depth += 1
            current.append(char)
        elif char == ")":
            depth -= 1
            current.append(char)
        elif char == "," and depth == 0:
            item = "".join(current).strip()
            if item:
                parts.append(item)
            current = []
        else:
            current.append(char)
    tail = "".join(current).strip()
    if tail:
        parts.append(tail)
    return parts


def eval_cfg(expr: str, environment: TargetEnvironment) -> bool:
    """Evaluate a Rust #[cfg(...)] predicate under test=true and the given target environment."""
    predicate = expr.strip()
    if predicate == "test":
        return True
    if predicate.startswith("not(") and predicate.endswith(")"):
        return not eval_cfg(predicate[4:-1], environment)
    if predicate.startswith("all(") and predicate.endswith(")"):
        return all(eval_cfg(item, environment) for item in _split_top_level(predicate[4:-1]))
    if predicate.startswith("any(") and predicate.endswith(")"):
        return any(eval_cfg(item, environment) for item in _split_top_level(predicate[4:-1]))
    return _eval_cfg_atom(predicate, environment)


def _eval_cfg_atom(predicate: str, environment: TargetEnvironment) -> bool:
    if predicate in ("unix", "windows"):
        return predicate == environment.target_family
    if feature_match := _FEATURE_PREDICATE.fullmatch(predicate):
        return feature_match.group(1) in environment.features
    if os_match := _TARGET_OS_PREDICATE.fullmatch(predicate):
        return os_match.group(1) == environment.target_os
    if family_match := _TARGET_FAMILY_PREDICATE.fullmatch(predicate):
        return family_match.group(1) == environment.target_family
    if arch_match := _TARGET_ARCH_PREDICATE.fullmatch(predicate):
        return arch_match.group(1) == environment.target_arch
    raise RegistryError(f"Cannot evaluate Rust cfg predicate: {predicate!r}")


def _extract_cfgs(attributes: str, masked_attributes: str | None = None) -> tuple[str, ...]:
    scan = attributes if masked_attributes is None else masked_attributes
    cfgs: list[str] = []
    for match in _OUTER_CFG.finditer(scan):
        open_paren = match.end() - 1
        end_pos = _find_matching_delimiter(scan, open_paren)
        cfgs.append(attributes[open_paren + 1 : end_pos - 1])
    return tuple(cfgs)


def _extract_inner_cfgs(block: _ScannedRust) -> tuple[str, ...]:
    """Return inner #![cfg(...)] predicates at the top brace depth of block."""
    cfgs: list[str] = []
    cursor = 0
    depth = 0
    length = len(block.masked)
    while cursor < length:
        char = block.masked[cursor]
        if char == "{":
            depth += 1
            cursor += 1
        elif char == "}":
            depth = max(0, depth - 1)
            cursor += 1
        elif depth == 0 and char == "#":
            match = _INNER_CFG.match(block.masked, cursor)
            if match is None:
                cursor += 1
                continue
            open_paren = match.end() - 1
            end_pos = _find_matching_delimiter(block.masked, open_paren)
            cfgs.append(block.unmasked[open_paren + 1 : end_pos - 1])
            cursor = end_pos
        else:
            cursor += 1
    return tuple(cfgs)


def is_rust_test(root: Path, name: str) -> bool:
    """Return True when a tracked Rust source file is a test file by name or test attributes."""
    if not name.endswith(".rs"):
        return False
    if _RUST_TEST_NAME.search(name):
        return True
    raw = (root / name).read_text(encoding="utf-8", errors="ignore")
    return _RUST_TEST_ATTR.search(_scan_rust_code(raw).masked) is not None


def _resolve_mod_file(
    context: _ModuleContext,
    mod_name: str,
    explicit_path: str | None,
    *,
    is_crate_root: bool,
    search_dir: Path | None = None,
) -> str:
    parent = Path(context.rel_path)
    uses_parent = is_crate_root or parent.name in ("lib.rs", "main.rs", "mod.rs")
    stem_dir = parent.parent / parent.stem
    base = (parent.parent if uses_parent else stem_dir) if search_dir is None else search_dir
    if explicit_path is not None:
        bases = (base, parent.parent, stem_dir) if search_dir is None else (base,)
        for candidate_base in bases:
            candidate = posixpath.normpath(posixpath.join(candidate_base.as_posix(), explicit_path))
            if (context.root / candidate).is_file():
                return candidate
        raise RegistryError(
            f"Unresolved #[path = {explicit_path!r}] mod {mod_name} in {context.rel_path}"
        )
    for candidate_path in (base / f"{mod_name}.rs", base / mod_name / "mod.rs"):
        candidate = posixpath.normpath(candidate_path.as_posix())
        if (context.root / candidate).is_file():
            return candidate
    raise RegistryError(f"Unresolved mod {mod_name} in {context.rel_path}")


def _queue_active_includes(
    context: _ModuleContext, segment: _ScannedRust, module_prefix: str
) -> None:
    for call_match in _INCLUDE_CALL.finditer(segment.masked):
        include_match = _INCLUDE_MACRO.match(segment.unmasked, call_match.start())
        if include_match is None:
            continue
        included = include_match.group(1)
        candidate = posixpath.normpath(
            posixpath.join(posixpath.dirname(context.rel_path), included)
        )
        if (context.root / candidate).is_file():
            context.child_queue.append((candidate, False, module_prefix))


def _scan_rust_block(
    context: _ModuleContext,
    block: _ScannedRust,
    module_prefix: str,
    *,
    is_crate_root: bool,
    search_dir: Path | None = None,
) -> None:
    cursor = 0
    while True:
        match = _MOD_DECL.search(block.masked, cursor)
        if match is None:
            _queue_active_includes(context, block.slice(cursor, len(block.masked)), module_prefix)
            return
        _queue_active_includes(context, block.slice(cursor, match.start()), module_prefix)
        attributes = block.unmasked[match.start(1) : match.end(1)]
        masked_attributes = block.masked[match.start(1) : match.end(1)]
        name, delimiter = match.group(2), match.group(3)
        cfgs = _extract_cfgs(attributes, masked_attributes)
        active = all(eval_cfg(expr, context.environment) for expr in cfgs)
        child_prefix = f"{module_prefix}::{name}" if module_prefix else name
        path_match = _PATH_ATTR.search(attributes)
        explicit = path_match.group(1) if path_match else None
        if delimiter == ";":
            if active:
                child = _resolve_mod_file(
                    context,
                    name,
                    explicit,
                    is_crate_root=is_crate_root,
                    search_dir=search_dir,
                )
                context.child_queue.append((child, explicit is not None, child_prefix))
            cursor = match.end()
        else:
            block_end = _find_matching_delimiter(block.masked, match.end() - 1)
            inner_block = block.slice(match.end(), block_end - 1)
            if active and all(
                eval_cfg(expr, context.environment) for expr in _extract_inner_cfgs(inner_block)
            ):
                parent = Path(context.rel_path)
                uses_parent = (
                    explicit is not None
                    or is_crate_root
                    or parent.name in ("lib.rs", "main.rs", "mod.rs")
                )
                base = (
                    (parent.parent if uses_parent else parent.parent / parent.stem)
                    if search_dir is None
                    else search_dir
                )
                _scan_rust_block(
                    context,
                    inner_block,
                    child_prefix,
                    is_crate_root=is_crate_root,
                    search_dir=base / (explicit if explicit is not None else name),
                )
            cursor = block_end


def walk_target_modules(
    root: Path, entry_rel: str, environment: TargetEnvironment
) -> dict[str, set[str]]:
    """Walk active Rust modules reachable from entry_rel under the given target environment."""
    reached: dict[str, set[str]] = {}
    visited: set[tuple[str, str]] = set()
    queue: list[tuple[str, bool, str]] = [(entry_rel, True, "")]
    while queue:
        rel_path, is_root, prefix = queue.pop()
        if (rel_path, prefix) in visited:
            continue
        visited.add((rel_path, prefix))
        raw = (root / rel_path).read_text(encoding="utf-8", errors="ignore")
        scanned = _scan_rust_code(raw)
        if not all(eval_cfg(expr, environment) for expr in _extract_inner_cfgs(scanned)):
            continue
        reached.setdefault(rel_path, set()).add(prefix)
        context = _ModuleContext(root, rel_path, environment, queue)
        _scan_rust_block(context, scanned, prefix, is_crate_root=is_root)
    return reached


def _collect_functions_in_block(
    block: _ScannedRust,
    module_prefix: str,
    inherited_cfgs: tuple[str, ...],
    functions: list[RustTestFunction],
) -> None:
    active_cfgs = inherited_cfgs + _extract_inner_cfgs(block)
    unmasked_blocks: list[str] = []
    masked_blocks: list[str] = []
    cursor = 0
    while True:
        match = _MOD_DECL.search(block.masked, cursor)
        if match is None:
            unmasked_blocks.append(block.unmasked[cursor:])
            masked_blocks.append(block.masked[cursor:])
            break
        unmasked_blocks.append(block.unmasked[cursor : match.start()])
        masked_blocks.append(block.masked[cursor : match.start()])
        if match.group(3) == ";":
            cursor = match.end()
            continue
        block_end = _find_matching_delimiter(block.masked, match.end() - 1)
        child_prefix = f"{module_prefix}::{match.group(2)}" if module_prefix else match.group(2)
        mod_attrs = block.unmasked[match.start(1) : match.end(1)]
        mod_masked_attrs = block.masked[match.start(1) : match.end(1)]
        child_cfgs = active_cfgs + _extract_cfgs(mod_attrs, mod_masked_attrs)
        _collect_functions_in_block(
            block.slice(match.end(), block_end - 1), child_prefix, child_cfgs, functions
        )
        cursor = block_end
    unmasked_body = "".join(unmasked_blocks)
    masked_body = "".join(masked_blocks)
    for fn_match in _RUST_TEST_FN.finditer(masked_body):
        attributes = unmasked_body[fn_match.start(1) : fn_match.end(1)]
        masked_attributes = masked_body[fn_match.start(1) : fn_match.end(1)]
        if not _RUST_TEST_ATTR.search(masked_attributes):
            continue
        functions.append(
            RustTestFunction(
                module_prefix,
                fn_match.group(2),
                active_cfgs + _extract_cfgs(attributes, masked_attributes),
                bool(_RSTEST_ATTR.search(masked_attributes)),
            )
        )


def extract_test_functions(root: Path, rel_path: str) -> list[RustTestFunction]:
    """Return every #[test] and #[rstest] function defined inside rel_path."""
    raw = (root / rel_path).read_text(encoding="utf-8", errors="ignore")
    functions: list[RustTestFunction] = []
    _collect_functions_in_block(_scan_rust_code(raw), "", (), functions)
    return functions
