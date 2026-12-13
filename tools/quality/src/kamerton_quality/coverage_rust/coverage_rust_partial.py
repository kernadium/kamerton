"""Development-only per-engine Rust coverage scoping without altering COV-001 or release mode."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import cast

from . import coverage_rust_roots

RUST_ENGINES = ("rust_educational", "rust_optimized", "rust_burn", "rust_cubecl")
_NATIVE_GPU_ENGINES = frozenset({"rust_burn", "rust_cubecl"})
_HOST_BUILD_SUPPORT_ENGINES = frozenset({"rust_educational", "rust_optimized"})
_WASM_ENGINES = frozenset({"rust_educational", "rust_optimized"})
_NATIVE_INPUTS_CRATE = "native_inputs"


def validate_selected_engines(selected_engines: frozenset[str]) -> tuple[str, ...]:
    """Require a non-empty strict subset of the four registered Rust engines."""

    known = frozenset(RUST_ENGINES)
    if not selected_engines or not selected_engines < known:
        raise ValueError("partial Rust coverage requires a non-empty strict subset of Rust engines")
    return tuple(engine for engine in RUST_ENGINES if engine in selected_engines)


def include_auxiliary_wasm(selected_engines: frozenset[str]) -> bool:
    """Include the two-feature kamerton-wasm leg only when both host Rust engines are enforced."""

    validate_selected_engines(selected_engines)
    return selected_engines >= _WASM_ENGINES


def deferred_shared_components(component_ids: Iterable[str]) -> frozenset[str]:
    """Identify cross-engine Rust shared components deferred until all four Rust engines enforce."""

    return frozenset(
        name
        for name in component_ids
        if name.startswith("rust_shared:") or name == "rust_test_support"
    )


def selected_crates(root: Path, selected_engines: frozenset[str]) -> tuple[str, ...]:
    """Derive enforced Rust engine crates plus their shared workspace crates from layout."""

    ordered = validate_selected_engines(selected_engines)
    full_crates = coverage_rust_roots.crate_names(root)
    if not set(coverage_rust_roots.RUST_ENGINE_CRATES.values()) <= set(full_crates):
        raise ValueError("partial Rust coverage requires the multi-engine Rust workspace layout")
    excluded_engines = {
        coverage_rust_roots.RUST_ENGINE_CRATES[engine]
        for engine in RUST_ENGINES
        if engine not in ordered
    }
    excluded_shared = set() if selected_engines & _NATIVE_GPU_ENGINES else {_NATIVE_INPUTS_CRATE}
    selected = tuple(
        crate
        for crate in full_crates
        if crate not in excluded_engines and crate not in excluded_shared
    )
    if not selected:
        raise ValueError("partial Rust coverage crate selection is empty")
    return selected


def selected_package_names(root: Path, selected_engines: frozenset[str]) -> tuple[str, ...]:
    """Map selected workspace crates to exact Cargo package names."""

    return tuple(
        f"kamerton-{crate.replace('_', '-')}" for crate in selected_crates(root, selected_engines)
    )


def selected_production_roots(root: Path, selected_engines: frozenset[str]) -> tuple[str, ...]:
    """Derive exact Rust production roots for the enforced Rust engine subset."""

    crates = selected_crates(root, selected_engines)
    roots = [f"src/rust/{crate}/src" for crate in crates]
    if "runner_support" in crates and selected_engines & _HOST_BUILD_SUPPORT_ENGINES:
        roots.append("src/rust/runner_support/build_support")
    roots.extend(coverage_rust_roots.test_support_roots(root))
    if include_auxiliary_wasm(selected_engines):
        roots.extend(row["production_root"] for row in coverage_rust_roots.auxiliary_crates(root))
    return tuple(sorted(roots))


def _filter_features(raw_features: str, allowed_packages: frozenset[str]) -> str:
    kept: list[str] = []
    for entry in raw_features.split(","):
        if "/" not in entry:
            raise ValueError(f"unexpected unscoped Rust coverage feature: {entry!r}")
        package, _feature = entry.split("/", 1)
        if package in allowed_packages:
            kept.append(entry)
    return ",".join(kept)


def _require_operand(argv: list[str], index: int, flag: str) -> str:
    if index + 1 >= len(argv):
        raise ValueError(f"rust_llvm_cov_json {flag} option has no operand")
    return argv[index + 1]


def _scope_argv(argv: list[str], allowed: frozenset[str]) -> list[str]:
    scoped: list[str] = []
    seen_packages: set[str] = set()
    index = 0
    while index < len(argv):
        token = argv[index]
        if token == "-p":
            package = _require_operand(argv, index, token)
            if package in allowed:
                scoped.extend((token, package))
                seen_packages.add(package)
            index += 2
        elif token == "--features":
            filtered = _filter_features(_require_operand(argv, index, token), allowed)
            if filtered:
                scoped.extend((token, filtered))
            index += 2
        elif token == "--no-default-features":
            if "kamerton-burn" in allowed:
                scoped.append(token)
            index += 1
        else:
            scoped.append(token)
            index += 1
    if seen_packages != allowed:
        missing = sorted(allowed - seen_packages)
        raise ValueError(f"rust_llvm_cov_json is missing selected packages: {missing}")
    return scoped


def scoped_command(
    command: Mapping[str, object], root: Path, selected_engines: frozenset[str]
) -> dict[str, object]:
    """Project the exact COV-001 rust_llvm_cov_json command to the enforced Rust engine crates."""

    if command.get("id") != "rust_llvm_cov_json":
        raise ValueError("partial Rust scoping applies only to rust_llvm_cov_json")
    raw_argv = command.get("argv")
    if (
        not isinstance(raw_argv, list)
        or not all(isinstance(token, str) for token in raw_argv)
        or tuple(raw_argv[:3]) != ("cargo", "+nightly-2026-08-27", "llvm-cov")
    ):
        raise ValueError("rust_llvm_cov_json argv is invalid")
    allowed = frozenset(selected_package_names(root, selected_engines))
    return {**command, "argv": _scope_argv(cast(list[str], raw_argv), allowed)}
