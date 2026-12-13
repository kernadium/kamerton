"""Cargo roots and source bindings used by the existing Rust dependency reader.

Re-exports preserve the defining module's owner. Test exclusion requires a positive ``test``
conjunct, not merely that token somewhere in a predicate. Cargo bin roots remain production.
"""

from __future__ import annotations

import re
import tomllib
from collections.abc import Iterator
from pathlib import Path
from typing import cast

from ..source_audit.source_audit_rust_lexical import mask_rust_non_code

USE = re.compile(r"(?<![A-Za-z0-9_])(?:pub(?:\s*\([^)]*\))?\s+)?use\s+(?P<tree>[^;]*);")
CFG = re.compile(r"#\s*\[\s*cfg\s*\((?P<predicate>[^\]]*)\)\s*\]")
_PATH_ATTRIBUTE = re.compile(r"#\s*\[\s*path\s*=")
_PATH_LITERAL = re.compile(r'#\s*\[\s*path\s*=\s*"([A-Za-z0-9_./-]+)"\s*\]')


def path_override(source: str, masked: str, offset: int) -> str | None:
    """Decode literal module metadata; resolved ownership is checked separately."""
    start = max(masked.rfind(token, 0, offset) for token in ";{}") + 1
    attributes = tuple(_PATH_ATTRIBUTE.finditer(masked, start, offset))
    if not attributes:
        return None
    if len(attributes) != 1:
        return ""
    attribute = attributes[0]
    closing = masked.find("]", attribute.end(), offset)
    literal = _PATH_LITERAL.fullmatch(source[attribute.start() : closing + 1])
    if literal is None:
        return ""
    value = literal.group(1)
    candidate = Path(value)
    shared_external = value in {
        "../../runner_support/build_support/rustc_identity.rs",
        "../../runner_support/build_support/llvm_bundle.rs",
        "../../test_support/canonical_comparison.rs",
        "../../test_support/canonical_comparison_optimizer.rs",
        "../../../test_support/canonical_comparison.rs",
    }
    if (
        candidate.is_absolute()
        or candidate.as_posix() != value
        or (".." in candidate.parts and not shared_external)
    ):
        return ""
    return value


def overridden_module(
    path: Path,
    override: str,
    production_root: Path,
    shared_test_sources: frozenset[Path] = frozenset(),
) -> Path | None:
    """Resolve only regular owned source; the caller supplies test-gated designations only."""
    if not override:
        return None
    candidate = path.parent / override
    if any(item.is_symlink() for item in (candidate, *candidate.parents)):
        return None
    candidate = candidate.resolve()
    if candidate.suffix != ".rs" or (
        not candidate.is_relative_to(production_root.resolve())
        and candidate not in shared_test_sources
    ):
        return None
    return candidate if candidate.is_file() else None


def brace_depth(masked: str, offset: int) -> int:
    return masked.count("{", 0, offset) - masked.count("}", 0, offset)


def child_directory(path: Path) -> Path:
    if path.name in ("lib.rs", "main.rs", "build.rs", "mod.rs"):
        return path.parent
    return path.with_suffix("")


def _split(text: str) -> Iterator[str]:
    depth, start = 0, 0
    for offset, character in enumerate(text):
        depth += {"{": 1, "(": 1, "}": -1, ")": -1}.get(character, 0)
        if character == "," and depth == 0:
            yield text[start:offset].strip()
            start = offset + 1
    yield text[start:].strip()


def requires_test(predicate: str) -> bool:
    """Recognize test-only conjunctions; unknown, any and negated predicates stay production."""

    predicate = predicate.strip()
    if predicate == "test":
        return True
    conjunction = re.fullmatch(r"all\s*\((.*)\)", predicate, re.DOTALL)
    return conjunction is not None and any(requires_test(part) for part in _split(conjunction[1]))


def expand_use_tree(tree: str) -> Iterator[str]:
    tree = re.sub(r"\s*(::|[{},])\s*", r"\1", re.sub(r"\s+", " ", tree.strip()))
    brace = tree.find("{")
    if brace < 0:
        yield tree
        return
    head, body = tree[:brace], tree[brace + 1 : tree.rfind("}")]
    for part in _split(body):
        if part:
            yield from (f"{head}{leaf}" for leaf in expand_use_tree(part))


def root_aliases(root: Path, tests: tuple[tuple[int, int], ...]) -> dict[str, str]:
    """Resolve explicit root imports/re-exports, keeping ambiguous bindings unclassified."""

    masked = mask_rust_non_code((root / "lib.rs").read_text(encoding="utf-8"))
    aliases: dict[str, str] = {}
    for match in USE.finditer(masked):
        if masked.count("{", 0, match.start()) != masked.count("}", 0, match.start()):
            continue
        if any(start <= match.start() < end for start, end in tests):
            continue
        for leaf in expand_use_tree(match["tree"]):
            path, separator, alias = leaf.partition(" as ")
            parts = path.removeprefix("::").split("::")
            if parts[-1] == "self":
                parts.pop()
            name = alias if separator else parts[-1]
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                continue
            target = "::".join(parts)
            aliases[name] = (
                target if name not in aliases else (target if aliases[name] == target else "")
            )
    return {name: _binding_target(root, target, aliases) for name, target in aliases.items()}


def _binding_target(root: Path, target: str, aliases: dict[str, str]) -> str:
    if not target:
        return ""
    top = target.split("::", maxsplit=1)[0]
    if (root / f"{top}.rs").is_file() or (root / top).is_dir() or top in aliases:
        return f"crate::{target}"
    if top == "self":
        return f"crate::{target.removeprefix('self::')}"
    return target


def cargo_bin_roots(root: Path, manifest: Path) -> tuple[Path, ...]:
    """Return declared/default Cargo bins; required-feature gates do not make them tests."""

    if not manifest.is_file():
        return ()
    document = tomllib.loads(manifest.read_text(encoding="utf-8"))
    package = cast(dict[str, object], document.get("package", {}))
    rows = cast(list[dict[str, object]], document.get("bin", []))
    roots: dict[Path, None] = {}
    for row in rows:
        name = cast(str, row.get("name", ""))
        default = "src/main.rs" if name == package.get("name") else f"src/bin/{name}.rs"
        path = cast(str, row.get("path", default))
        candidate = manifest.parent / path
        # A missing/escaping root is deliberately returned for fail-closed module classification.
        roots[candidate] = None
    if package.get("autobins", True) is not False:
        for candidate in (root / "bin").glob("*.rs"):
            roots.setdefault(candidate, None)
        for candidate in (root / "bin").glob("*/main.rs"):
            roots.setdefault(candidate, None)
    return tuple(roots)
