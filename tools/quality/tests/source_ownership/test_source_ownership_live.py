"""Live registered source-owner census; static contract tests remain separate."""

import re
from dataclasses import replace
from pathlib import Path

import pytest
from kamerton_quality.gate_registry import load_engine_ids
from kamerton_quality.package_layouts.python_comparison_anchors import (
    load_python_comparison_anchors,
)
from kamerton_quality.source_ownership.source_ownership import (
    CPP_MULTI_ENGINE_ROOTS,
    SourceOwnershipError,
    engine_source_owners,
    load_source_ownership,
    verify_engine_source_owners,
)
from kamerton_quality.source_ownership.source_ownership_roots import (
    CPP_SOURCE_SUFFIXES,
    HARDWARE_LIMITS_ROOT,
)


def test_should_bind_format_glob_when_the_native_census_suffixes_are_declared() -> None:
    # Given: the actual native CMake format enumerator, not a copied suffix list.
    root = Path(__file__).resolve().parents[4]
    source = (root / HARDWARE_LIMITS_ROOT / "cmake/strict_gates.cmake").read_text()
    # When: the existing live ownership control reads its one suffix loop.
    declaration = re.search(r"foreach\(suffix ([^)]+)\)", source)
    # Then: no census suffix can disappear from the ordinary formatting gate.
    assert declaration is not None
    assert frozenset(f".{suffix}" for suffix in declaration.group(1).split()) == CPP_SOURCE_SUFFIXES


def test_should_retain_active_roots_when_source_ownership_is_loaded() -> None:
    # Given: the source-ownership registry for active roots
    root = Path(__file__).resolve().parents[4]
    path = root / "spec/source-ownership.json"
    # When: owned roots are loaded
    engine_ids = load_engine_ids(root / "spec/engines.json")
    entries = load_source_ownership(path, engine_ids)
    # Then: every active root remains retained
    optimized_registered = "dotnet_optimized" in engine_ids
    triton_registered = "python_triton" in engine_ids
    cpp_registered = "cpp_hip" in engine_ids
    kokkos_registered = "cpp_kokkos" in engine_ids
    assert [
        (entry.path, entry.owner)
        for entry in entries
        if entry.path.startswith("tools/test-harness/probes/")
    ] == [("tools/test-harness/probes/hardware_limits", "shared")]
    assert {
        (entry.path, entry.owner)
        for entry in entries
        if entry.path.startswith("src/rust/host_") or entry.path == "src/rust/optimized/src"
    } == {
        ("src/rust/host_optimizer/src", "shared"),
        ("src/rust/host_parameters/src", "shared"),
        ("src/rust/host_runner/src", "shared"),
        ("src/rust/optimized/src", "engine:rust_optimized"),
    }
    assert [
        (entry.path, entry.owner) for entry in entries if entry.path == "src/rust/test_support"
    ] == [("src/rust/test_support", "shared")]
    expected_owners = {"shared", "engine:dotnet_educational", "engine:rust_educational"}
    if optimized_registered:
        expected_owners.add("engine:dotnet_optimized")
    if triton_registered:
        expected_owners.add("engine:python_triton")
    expected_owners.update(
        f"engine:{engine}" for engine in ("python_jax", "python_iree") if engine in engine_ids
    )
    if cpp_registered:
        expected_owners.add("engine:cpp_hip")
    if kokkos_registered:
        expected_owners.add("engine:cpp_kokkos")
        assert {
            (entry.path, entry.owner) for entry in entries if entry.path.startswith("src/cpp/")
        } == {*CPP_MULTI_ENGINE_ROOTS}
    expected_owners.update(
        f"engine:{engine}" for engine in engine_ids if engine.startswith("rust_")
    )
    if "julia" in engine_ids:
        expected_owners.add("engine:julia")
        julia_root = "src/julia/Kamerton"
        julia_owners = {
            julia_root: "shared",
            f"{julia_root}/bin": "engine:julia",
            f"{julia_root}/ext": "engine:julia",
        }
        assert {entry.path: entry.owner for entry in entries if entry.path in julia_owners} == (
            julia_owners
        )
    if "mojo" in engine_ids:
        expected_owners.add("engine:mojo")
    python_layout = root / "spec/python-package-layout.json"
    if python_layout.is_file():
        expected_owners.update(
            anchor.owner
            for anchor in load_python_comparison_anchors(
                python_layout, registered_engine_ids=engine_ids
            )
        )
    assert {entry.owner for entry in entries} == expected_owners


@pytest.mark.parametrize(
    "fault",
    (pytest.param("missing", id="missing-runner"), pytest.param("owner", id="engine-owned-runner")),
)
def test_should_refuse_incomplete_shared_runner_when_cpp_source_owners_are_verified(
    fault: str,
) -> None:
    # Given: the actual shared runner source and one missing or foreign owner declaration.
    root = Path(__file__).resolve().parents[4]
    engines = load_engine_ids(root / "spec/engines.json")
    entries = load_source_ownership(root / "spec/source-ownership.json", engines)
    runner = "src/cpp/runner"
    assert engine_source_owners(("cpp_hip", "cpp_kokkos"))[runner] == "shared"
    changed = tuple(
        replace(entry, owner="engine:cpp_hip") if entry.path == runner else entry
        for entry in entries
        if fault != "missing" or entry.path != runner
    )
    # When: the independent production owner census verifies the actual language sources.
    # Then: neither omission nor an engine-specific owner can hide the shared runner.
    with pytest.raises(SourceOwnershipError, match=r"owner|OWN105"):
        verify_engine_source_owners(root, changed, ("cpp_hip", "cpp_kokkos"))
