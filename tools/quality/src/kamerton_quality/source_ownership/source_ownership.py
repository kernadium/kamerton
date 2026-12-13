"""Strict source-owner registry used by the approved coverage denominator."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import cast

from kamerton_build.strict_json import StrictJsonError, load_unique_json

from ..architecture_edges.architecture_edges_model import ArchitectureEdgeError
from ..coverage_rust import coverage_rust_roots as _rust
from ..package_layouts.python_comparison_anchors import (
    COMPARISON_ANCHOR_OWNER_PREFIX,
    load_python_comparison_anchors,
)
from .source_ownership_julia import designated_julia_owner_rows
from .source_ownership_roots import (
    CPP_MULTI_ENGINE_ROOTS,
    CPP_PRODUCTION_ROOTS,
    CPP_TEST_ROOTS,
    DOTNET_FAMILY_ROOTS,
    source_patterns_for_root,
)

BUILD_FRONTDOOR_ROOT = "tools/quality/src/kamerton_build"

_RUST_PRE_ENGINE_ROOTS = (
    "src/rust/contracts/src",
    "src/rust/cryptography/src",
    "src/rust/educational/src",
    "src/rust/tensorpack/src",
)
_DOTNET_EDUCATIONAL_ROOTS = (
    ("src/dotnet/Kamerton.Contracts", "shared"),
    ("src/dotnet/Kamerton.Educational", "engine:dotnet_educational"),
    ("src/dotnet/Kamerton.Educational.Runner", "engine:dotnet_educational"),
)
_ENGINE_ROOTS: Mapping[str, tuple[tuple[str, str], ...]] = {
    "mojo": (
        ("src/mojo", "engine:mojo"),
        ("src/mojo/kamerton_mojo/cryptography", "shared"),
    ),
    "cpp_hip": (
        ("src/cpp/contracts", "shared"),
        ("src/cpp/cryptography", "shared"),
        ("src/cpp/determinism", "shared"),
        ("src/cpp/hip/include", "engine:cpp_hip"),
        ("src/cpp/hip/source", "engine:cpp_hip"),
        ("src/cpp/tensorpack", "shared"),
    ),
    "python_triton": (("src/python/triton/src/kamerton_triton", "engine:python_triton"),),
    "python_jax": (("src/python/jax/src/kamerton_jax", "engine:python_jax"),),
    "python_iree": (("src/python/iree/src/kamerton_iree", "engine:python_iree"),),
    "rust_burn": (("src/rust/burn/src", "engine:rust_burn"),),
    "rust_cubecl": (("src/rust/cubecl/src", "engine:rust_cubecl"),),
    "rust_educational": (("src/rust/educational/src", "engine:rust_educational"),),
    "rust_optimized": (("src/rust/optimized/src", "engine:rust_optimized"),),
}


class SourceOwnershipError(ValueError):
    """Raised when source ownership is incomplete, ambiguous, or malformed."""


@dataclass(frozen=True, slots=True)
class SourceOwnershipEntry:
    """One canonical source-directory prefix and its sole owner."""

    path: str
    owner: str


def engine_source_owners(
    engine_ids: Sequence[str], julia_entries: Sequence[SourceOwnershipEntry] = ()
) -> Mapping[str, str]:
    """Derive the provenance owner checks from the existing admission root tables."""

    owners: dict[str, str] = {}
    owners.update((entry.path, entry.owner) for entry in julia_entries)
    try:
        for engine_id in engine_ids:
            if engine_id == "julia":
                if not julia_entries:
                    raise SourceOwnershipError("designated Julia ownership roots are absent")
                continue
            if engine_id == "cpp_kokkos":
                roots = CPP_MULTI_ENGINE_ROOTS
            elif engine_id == "dotnet_optimized":
                roots = DOTNET_FAMILY_ROOTS
            elif engine_id == "dotnet_educational":
                roots = _DOTNET_EDUCATIONAL_ROOTS
            elif engine_id == "rust_educational":
                roots = tuple((root, "shared") for root in _RUST_PRE_ENGINE_ROOTS)
                owners.update(roots)
                roots = _ENGINE_ROOTS[engine_id]
            else:
                roots = _ENGINE_ROOTS[engine_id]
            owners.update(roots)
    except KeyError as error:
        raise SourceOwnershipError("engine provenance ownership roots are not admitted") from error
    return owners


def verify_engine_source_owners(
    repository_root: Path,
    ownership: Sequence[SourceOwnershipEntry],
    engine_ids: Sequence[str],
) -> None:
    """Check actual language sources against independently derived admitted owners."""

    expected = engine_source_owners(
        engine_ids, _julia_entries(repository_root / "spec/source-ownership.json", engine_ids)
    )
    try:
        if "ryu-js-ffi" in _rust.crate_names(repository_root):
            expected = {**expected, "src/rust/ryu-js-ffi/src": "shared"}
        expected = {**expected, **_rust.shared_support_owners(repository_root)}
    except ValueError as error:
        raise SourceOwnershipError(str(error)) from error
    expected_entries = tuple(SourceOwnershipEntry(root, owner) for root, owner in expected.items())
    for root in expected:
        patterns = source_patterns_for_root(root)
        path = repository_root / root
        sources = (
            (path,)
            if path.is_file()
            else tuple(source for pattern in patterns for source in path.rglob(pattern))
        )
        if not sources:
            raise SourceOwnershipError(
                f"engine source root has no {'/'.join(patterns)} files: {root}"
            )
        for source in sources:
            relative = source.relative_to(repository_root).as_posix()
            # Independent expected roots retain nested shared ownership under
            # the same longest-prefix law as the declared registry.
            if owner_for_path(relative, ownership) != owner_for_path(relative, expected_entries):
                raise SourceOwnershipError(f"engine source owner differs: {source}")


def classify_source_path(
    relative: str, production_roots: Sequence[str], test_roots: Sequence[str]
) -> str | None:
    """Classify a source under exact production/test prefixes, production first."""

    if relative.startswith(tuple(f"{root}/" for root in production_roots)):
        return "production"
    if relative.startswith(tuple(f"{root}/" for root in test_roots)):
        return "test"
    return None


def _object(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise SourceOwnershipError(f"OWN101 {label} must be an object")
    return cast(Mapping[str, object], value)


def _canonical_relative_path(value: object, label: str) -> str:
    if not isinstance(value, str) or not value or "\\" in value or "\0" in value:
        raise SourceOwnershipError(f"OWN101 {label} must be a canonical relative path")
    candidate = PurePosixPath(value)
    if (
        candidate.is_absolute()
        or candidate.as_posix() != value
        or any(part in {"", ".", ".."} for part in candidate.parts)
    ):
        raise SourceOwnershipError(f"OWN101 {label} must be a canonical relative path")
    return value


def load_source_ownership(
    path: Path, engine_ids: Sequence[str] = ()
) -> tuple[SourceOwnershipEntry, ...]:
    """Validate current owner declarations and the actual finer native source units."""
    entries = load_declared_source_ownership(path, engine_ids)
    root = path.parent.parent
    try:
        check_tool_ownership(root, entries)
        verify_engine_source_owners(root, entries, engine_ids)
    except SourceOwnershipError as error:
        raise SourceOwnershipError(
            f"OWN104 current source ownership is incomplete or contradictory: {error}. "
            "Every source needs one component so coverage cannot omit code. Declare the "
            "actual owner; do not hide the file with an exclusion or an empty component. "
            "This completeness invariant is non-waivable."
        ) from error
    return entries


def check_tool_ownership(root: Path, entries: Sequence[SourceOwnershipEntry]) -> None:
    """Every retained tool source needs one declared owner, not a private stage marker."""
    for source_root in ("tools/quality/src", "tools/test-harness/src", "tools/benchmark-tui/src"):
        for path in (root / source_root).rglob("*.py"):
            owner_for_path(path.relative_to(root).as_posix(), entries)


def load_declared_source_ownership(
    path: Path, engine_ids: Sequence[str] = ()
) -> tuple[SourceOwnershipEntry, ...]:
    """Parse unique current roots; actual files are checked separately."""

    if tuple(engine_ids) != tuple(sorted(set(engine_ids))):
        raise SourceOwnershipError("OWN104 engine IDs must be sorted and unique")
    document = _load_document(path)
    raw_entries = document["entries"]
    if not isinstance(raw_entries, list):
        raise SourceOwnershipError("OWN101 entries must be an array")
    anchor_roots = _load_optional_anchor_roots(path, engine_ids)
    entries = _parse_entries(
        raw_entries,
        engine_ids,
        registry_path=path,
        anchor_roots=anchor_roots,
    )
    if entries != sorted(entries, key=lambda item: item.path):
        raise SourceOwnershipError("OWN103 ownership entries must be path-sorted")
    paths = tuple(entry.path for entry in entries)
    if len(paths) != len(set(paths)):
        raise SourceOwnershipError("OWN103 duplicate source ownership path")
    if anchor_roots:
        _verify_declared_comparison_anchors(entries, anchor_roots)
    return tuple(entries)


def _load_document(path: Path) -> Mapping[str, object]:
    try:
        parsed = load_unique_json(path)
    except StrictJsonError as error:
        raise SourceOwnershipError("OWN101 source ownership is not strict JSON") from error
    document = _object(parsed, str(path))
    if set(document) != {"entries", "ownership_model", "revision"}:
        raise SourceOwnershipError("OWN101 source ownership fields differ")
    if document["revision"] != 1 or document["ownership_model"] != "longest_prefix":
        raise SourceOwnershipError("OWN101 unsupported source ownership revision/model")
    return document


def _julia_entries(path: Path, engine_ids: Sequence[str]) -> tuple[SourceOwnershipEntry, ...]:
    if "julia" not in engine_ids:
        return ()
    try:
        raw = designated_julia_owner_rows(path)
    except ValueError as error:
        raise SourceOwnershipError(str(error)) from error
    declared = _parse_entries(raw, ("julia",))
    if declared != sorted(declared, key=lambda row: row.path) or len(
        {row.path for row in declared}
    ) != len(declared):
        raise SourceOwnershipError("OWN104 Julia source ownership is not unique and sorted")
    package = "src/julia/Kamerton"
    if any(row.path != package and not row.path.startswith(package + "/") for row in declared):
        raise SourceOwnershipError("OWN104 Julia ownership exceeds its package")
    if not any(row.owner == "engine:julia" for row in declared):
        raise SourceOwnershipError("OWN104 Julia layout contains no engine-owned source")
    if SourceOwnershipEntry(package, "shared") not in declared:
        raise SourceOwnershipError("OWN104 Julia layout lacks its shared package root")
    return tuple(declared)


def _comparison_anchor_roots(registry_path: Path, engine_ids: Sequence[str]) -> Mapping[str, str]:
    layout_path = registry_path.parent / "python-package-layout.json"
    try:
        anchors = load_python_comparison_anchors(layout_path, registered_engine_ids=engine_ids)
    except ArchitectureEdgeError as error:
        raise SourceOwnershipError(
            f"OWN104 comparison anchor layout validation failed: {error}"
        ) from error
    return {anchor.anchor_id: anchor.production_root for anchor in anchors}


def _load_optional_anchor_roots(
    registry_path: Path, engine_ids: Sequence[str]
) -> Mapping[str, str] | None:
    layout_path = registry_path.parent / "python-package-layout.json"
    if not layout_path.exists() and not layout_path.is_symlink():
        return None
    return _comparison_anchor_roots(registry_path, engine_ids)


def _validate_comparison_anchor_entry(
    owner: str,
    canonical_path: str,
    engine_ids: Sequence[str],
    anchor_roots: Mapping[str, str],
) -> None:
    anchor_id = owner.removeprefix(COMPARISON_ANCHOR_OWNER_PREFIX)
    if not anchor_id:
        raise SourceOwnershipError(f"OWN102 invalid source owner: {owner!r}")
    if anchor_id in engine_ids:
        raise SourceOwnershipError(
            f"OWN104 comparison anchor {anchor_id!r} collides with registered engine"
        )
    if anchor_id not in anchor_roots:
        raise SourceOwnershipError(f"OWN102 undeclared comparison anchor owner: {owner!r}")
    if canonical_path != anchor_roots[anchor_id]:
        raise SourceOwnershipError(
            f"OWN104 comparison anchor {anchor_id!r} path {canonical_path!r} differs "
            f"from declared production_root {anchor_roots[anchor_id]!r}"
        )


def _verify_declared_comparison_anchors(
    entries: Sequence[SourceOwnershipEntry],
    anchor_roots: Mapping[str, str],
) -> None:
    entries_by_path = {entry.path: entry.owner for entry in entries}
    for anchor_id, production_root in anchor_roots.items():
        expected_owner = f"{COMPARISON_ANCHOR_OWNER_PREFIX}{anchor_id}"
        actual_owner = entries_by_path.get(production_root)
        if actual_owner != expected_owner:
            raise SourceOwnershipError(
                f"OWN104 declared comparison anchor {anchor_id!r} root {production_root!r} "
                f"must have owner {expected_owner!r}, got {actual_owner!r}"
            )
        nested_prefix = f"{production_root}/"
        for entry in entries:
            if entry.path.startswith(nested_prefix) and entry.owner != expected_owner:
                raise SourceOwnershipError(
                    f"OWN104 nested source ownership entry {entry.path!r} with owner "
                    f"{entry.owner!r} conflicts with comparison anchor {anchor_id!r}"
                )


def _parse_entries(
    raw_entries: list[object],
    engine_ids: Sequence[str],
    *,
    registry_path: Path | None = None,
    anchor_roots: Mapping[str, str] | None = None,
) -> list[SourceOwnershipEntry]:
    allowed_owners = {"shared", *(f"engine:{engine_id}" for engine_id in engine_ids)}
    resolved_anchors = anchor_roots
    entries: list[SourceOwnershipEntry] = []
    for index, raw_entry in enumerate(raw_entries):
        entry = _object(raw_entry, f"entries[{index}]")
        if set(entry) != {"owner", "path"}:
            raise SourceOwnershipError("OWN101 ownership entry fields differ")
        owner = entry["owner"]
        canonical_path = _canonical_relative_path(entry["path"], f"entries[{index}].path")
        if isinstance(owner, str) and owner.startswith(COMPARISON_ANCHOR_OWNER_PREFIX):
            if registry_path is None:
                raise SourceOwnershipError(f"OWN102 invalid source owner: {owner!r}")
            if resolved_anchors is None:
                resolved_anchors = _comparison_anchor_roots(registry_path, engine_ids)
            _validate_comparison_anchor_entry(owner, canonical_path, engine_ids, resolved_anchors)
        elif not isinstance(owner, str) or owner not in allowed_owners:
            raise SourceOwnershipError(f"OWN102 invalid source owner: {owner!r}")
        entries.append(SourceOwnershipEntry(canonical_path, owner))
    return entries


def owner_for_path(relative_path: str, entries: Sequence[SourceOwnershipEntry]) -> str:
    """Resolve exactly one longest-prefix owner for a canonical source file."""

    path = _canonical_relative_path(relative_path, "source path")
    matches = tuple(
        entry for entry in entries if path == entry.path or path.startswith(f"{entry.path}/")
    )
    if not matches:
        native = {
            "src/cpp": "the owning native CMakeLists.txt package",
            "src/dotnet": "the owning native .csproj project",
            "src/julia": "the owning native Project.toml package",
            "src/rust": "the owning native Cargo.toml crate",
            "src/mojo": "the designated unit in spec/mojo-package-layout.json",
            "src/python": "the native package in spec/python-package-layout.json",
        }.get("/".join(PurePosixPath(path).parts[:2]))
        placement = f"Place it in {native}, then declare" if native else "Declare"
        raise SourceOwnershipError(
            f"OWN105 unclassified source: {path}. Every production source needs one component "
            f"so coverage cannot omit code. {placement} its actual component prefix in "
            "spec/source-ownership.json; do not hide it with an exclusion or maintain a "
            "per-file inventory. This completeness invariant is non-waivable."
        )
    maximum = max(len(entry.path) for entry in matches)
    winners = tuple(entry for entry in matches if len(entry.path) == maximum)
    if len(winners) != 1:
        raise SourceOwnershipError(f"OWN106 duplicate ownership for source: {path}")
    return winners[0].owner


__all__ = [
    "CPP_MULTI_ENGINE_ROOTS",
    "CPP_PRODUCTION_ROOTS",
    "CPP_TEST_ROOTS",
    "DOTNET_FAMILY_ROOTS",
    "SourceOwnershipEntry",
    "SourceOwnershipError",
    "load_declared_source_ownership",
    "load_source_ownership",
    "owner_for_path",
]
