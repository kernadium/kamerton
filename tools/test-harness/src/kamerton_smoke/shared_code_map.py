"""Declarative coarse shared-code ownership map for family-specific tool helpers.

Cross-cutting shared modules (core frontdoor, spec/, canonical-reference/, multi-family
coverage or lexical helpers, and this map itself) are deliberately omitted so they fail
closed and select all families.
"""

from __future__ import annotations

from dataclasses import dataclass

from .input_ownership import DOCS_SITE_SUBTREES, HARDWARE_LIMITS_COMPONENT_ID

_BUILD_SRC = "tools/quality/src/kamerton_build/"
_QUALITY_SRC = "tools/quality/src/kamerton_quality/"
_HARNESS_SRC = "tools/test-harness/src/"
TOOLING_CONSUMERS: tuple[str, ...] = ("quality_tools", "smoke_harness")
# Any src/ change fail-closed selects every shared verification suite that reads engine source.
SHARED_SOURCE_CONSUMERS: tuple[str, ...] = ("canonical_reference", "quality_tools", "smoke_harness")


@dataclass(frozen=True, slots=True)
class SharedCodeRule:
    """One coarse mapping from family-specific shared paths to consumer components."""

    category: str
    family: str
    paths: tuple[str, ...]
    consumers: tuple[str, ...]
    includes_python_producers: bool = False


@dataclass(frozen=True, slots=True)
class CrossFamilySourceReader:
    """One file outside a component or family that directly reads or imports a target path."""

    reader_path: str
    target_paths: tuple[str, ...]
    consumers: tuple[str, ...]


def _prefixed(root: str, *leaves: str) -> tuple[str, ...]:
    return tuple(root + leaf for leaf in leaves)


SHARED_CODE_RULES: tuple[SharedCodeRule, ...] = (
    SharedCodeRule(
        category="shared:dotnet",
        family="dotnet",
        paths=(
            *_prefixed(
                _BUILD_SRC,
                "adapters/dotnet.py",
                "adapters/dotnet_tools.py",
                "dotnet_stamp.py",
            ),
            *_prefixed(
                _QUALITY_SRC,
                "architecture_edges/architecture_edges_csharp.py",
                "architecture_edges/architecture_edges_csharp_units.py",
                "coverage_part_data/dotnet_records.py",
                "decision_contracts/dotnet_design.py",
            ),
            *_prefixed(
                _HARNESS_SRC,
                "kamerton_benchmark/compiler_inputs/dotnet_snapshot.py",
                "kamerton_benchmark/compiler_inputs/dotnet_source_inputs.py",
                "kamerton_benchmark/runtime/dotnet_adapters.py",
            ),
        ),
        consumers=("dotnet_educational", "dotnet_optimized", *TOOLING_CONSUMERS),
    ),
    SharedCodeRule(
        category="shared:rust",
        family="rust",
        paths=(
            *_prefixed(
                _BUILD_SRC,
                "adapters/rust.py",
                "adapters/rust_source_build.py",
                "adapters/rust_source_inputs.py",
            ),
            *_prefixed(
                _QUALITY_SRC,
                "architecture_edges/architecture_edges_rust.py",
                "architecture_edges/architecture_edges_rust_build.py",
                "architecture_edges/architecture_edges_rust_metadata.py",
                "coverage_rust_build/",
                "manual_core/manual_core_burn_references.py",
                "manual_core/manual_core_optimizer_device_burn.py",
                "manual_core/manual_core_optimizer_device_rust.py",
                "rust_source_scan.py",
                "rust_tests.py",
                "source_audit/source_audit_rust.py",
                "test_contracts/rust_test_contract.py",
            ),
            *_prefixed(
                _HARNESS_SRC,
                "kamerton_benchmark/compiler_inputs/rust.py",
                "kamerton_smoke/rust_source_inputs.py",
            ),
        ),
        consumers=(
            "rust_educational",
            "rust_burn",
            "rust_cubecl",
            "rust_optimized",
            *TOOLING_CONSUMERS,
        ),
    ),
    SharedCodeRule(
        category="shared:cpp",
        family="cpp",
        paths=(
            _BUILD_SRC + "adapters/cpp.py",
            *_prefixed(
                _QUALITY_SRC,
                "architecture_edges/architecture_edges_cpp_units.py",
                "coverage_cpp/coverage_cpp_build_inputs.py",
                "coverage_cpp/coverage_cpp_runtime.py",
                "ctest_cpp.py",
                "development/cpp_producer_metadata.py",
                "development/native_probe_metadata.py",
                "manual_core/manual_core_optimizer_device_cpp.py",
                "source_audit/source_audit_cpp.py",
            ),
            *_prefixed(
                _HARNESS_SRC,
                "kamerton_benchmark/compiler_inputs/cpp.py",
                "kamerton_smoke/cpp_build_inputs.py",
                "kamerton_smoke/cpp_configure_inputs.py",
                "kamerton_smoke/cpp_dependency_inputs.py",
                "kamerton_smoke/cpp_module_inputs.py",
                "kamerton_smoke/cpp_receipt_inputs.py",
                "kamerton_smoke/cpp_source_inputs.py",
                "kamerton_smoke/native_probe_inputs.py",
            ),
        ),
        consumers=("cpp_hip", "cpp_kokkos", HARDWARE_LIMITS_COMPONENT_ID, *TOOLING_CONSUMERS),
    ),
    SharedCodeRule(
        category="shared:julia",
        family="julia",
        paths=(
            _BUILD_SRC + "adapters/julia.py",
            *_prefixed(
                _QUALITY_SRC,
                "architecture_edges/architecture_edges_julia.py",
                "architecture_edges/architecture_edges_julia_contracts.py",
                "coverage_julia/",
                "manual_core/manual_core_optimizer_device_julia.py",
                "manual_core/manual_core_optimizer_device_julia_lexical.py",
                "source_audit/source_audit_julia.py",
                "source_ownership/source_ownership_julia.py",
                "test_contracts/julia_test_contract.py",
            ),
        ),
        consumers=("julia", *TOOLING_CONSUMERS),
    ),
    SharedCodeRule(
        category="shared:mojo",
        family="mojo",
        paths=(
            *_prefixed(_BUILD_SRC, "adapters/mojo.py", "adapters/mojo_source_inputs.py"),
            *_prefixed(
                _QUALITY_SRC,
                "architecture_edges/architecture_edges_mojo.py",
                "manual_core/manual_core_optimizer_device_mojo.py",
                "source_audit/mojo_c_source_audit.py",
                "source_audit/mojo_source_audit.py",
                "test_contracts/mojo_test_contract.py",
            ),
            *_prefixed(_HARNESS_SRC, "kamerton_smoke/mojo_source_inputs.py"),
        ),
        consumers=("mojo", *TOOLING_CONSUMERS),
    ),
    SharedCodeRule(
        category="shared:python",
        family="python",
        paths=(
            _BUILD_SRC + "adapters/python.py",
            *_prefixed(
                _QUALITY_SRC,
                "architecture_edges/architecture_edges_python.py",
                "coverage_execution/coverage_python_core.py",
                "coverage_execution/coverage_python_core_policy.py",
                "coverage_execution/coverage_python_runtime.py",
                "coverage_part_data/python_observations.py",
                "coverage_part_data/python_parts.py",
                "package_layouts/python_routes.py",
            ),
        ),
        consumers=(
            "python_triton",
            "python_jax",
            "python_iree",
            "canonical_reference",
            *TOOLING_CONSUMERS,
        ),
        includes_python_producers=True,
    ),
)


# Short advisory list of cross-family readers beyond the fail-closed SHARED_SOURCE_CONSUMERS rule
# (engine-to-engine fixtures/configs plus benchmark_tui and hardware_limits_native).
CROSS_FAMILY_SOURCE_READERS: tuple[CrossFamilySourceReader, ...] = (
    # benchmark_tui reads live shared Python source for recording identity metadata.
    CrossFamilySourceReader(
        reader_path="tools/benchmark-tui/scripts/recording_identity.py",
        target_paths=("src/python/shared/src/",),
        consumers=("benchmark_tui",),
    ),
    CrossFamilySourceReader(
        reader_path="tools/benchmark-tui/tests/fixtures/manifest.json",
        target_paths=("src/python/shared/src/",),
        consumers=("benchmark_tui",),
    ),
    # C++ shared lint configs, cryptography, and vendored headers read outside src/cpp/.
    CrossFamilySourceReader(
        reader_path="tools/test-harness/probes/hardware_limits/cmake/strict_gates.cmake",
        target_paths=("src/cpp/.clang-format", "src/cpp/.clang-tidy"),
        consumers=(HARDWARE_LIMITS_COMPONENT_ID,),
    ),
    CrossFamilySourceReader(
        reader_path="tools/test-harness/probes/hardware_limits/cpu/CMakeLists.txt",
        target_paths=("src/cpp/cryptography/", "src/cpp/test/vendor/"),
        consumers=(HARDWARE_LIMITS_COMPONENT_ID,),
    ),
    CrossFamilySourceReader(
        reader_path="tools/test-harness/probes/hardware_limits/rocm/CMakeLists.txt",
        target_paths=("src/cpp/cryptography/", "src/cpp/test/vendor/"),
        consumers=(HARDWARE_LIMITS_COMPONENT_ID,),
    ),
    CrossFamilySourceReader(
        reader_path="tools/test-harness/probes/hardware_limits/cmake/source-inputs.json",
        target_paths=("src/cpp/cryptography/", "src/cpp/test/vendor/doctest/doctest.h"),
        consumers=(HARDWARE_LIMITS_COMPONENT_ID,),
    ),
    CrossFamilySourceReader(
        reader_path="src/julia/Kamerton/deps/reactant_hip_target/CMakeLists.txt",
        target_paths=("src/cpp/.clang-tidy",),
        consumers=("julia",),
    ),
    CrossFamilySourceReader(
        reader_path="spec/quality-gates.json",
        target_paths=("src/cpp/configuration/cmake/rocm_toolchain.cmake",),
        consumers=("julia",),
    ),
    # .NET Q8 hard-case JSON fixture read directly by C++, Julia, Mojo, and Rust tests.
    CrossFamilySourceReader(
        reader_path="src/cpp/test/q8_hard_case_test_support.hpp",
        target_paths=("src/dotnet/Kamerton.TestSupport/Optimizer/q8-hard-cases.json",),
        consumers=("cpp_hip", "cpp_kokkos"),
    ),
    CrossFamilySourceReader(
        reader_path="src/julia/Kamerton/test/optimizer/optimizer_q8_hard_cases_tests.jl",
        target_paths=("src/dotnet/Kamerton.TestSupport/Optimizer/q8-hard-cases.json",),
        consumers=("julia",),
    ),
    CrossFamilySourceReader(
        reader_path="src/mojo/tests/optimizer/step/q8_hard_case_support.mojo",
        target_paths=("src/dotnet/Kamerton.TestSupport/Optimizer/q8-hard-cases.json",),
        consumers=("mojo",),
    ),
    CrossFamilySourceReader(
        reader_path="src/rust/host_optimizer/src/q8_moment_codec/test_cases.rs",
        target_paths=("src/dotnet/Kamerton.TestSupport/Optimizer/q8-hard-cases.json",),
        consumers=("rust_educational", "rust_burn", "rust_cubecl", "rust_optimized"),
    ),
    # Mojo build and snapshot metadata reading Rust formatter workspace manifests/locks.
    CrossFamilySourceReader(
        reader_path="src/mojo/Makefile",
        target_paths=(
            "src/rust/Cargo.lock",
            "src/rust/rust-toolchain.toml",
            "src/rust/ryu-js-ffi/Cargo.toml",
        ),
        consumers=("mojo",),
    ),
    CrossFamilySourceReader(
        reader_path="src/mojo/quality-gates.mk",
        target_paths=("src/rust/Cargo.lock", "src/rust/rust-toolchain.toml"),
        consumers=("mojo",),
    ),
    CrossFamilySourceReader(
        reader_path="src/mojo/kamerton_mojo/runner/native/native_snapshot_context.mojo",
        target_paths=("src/rust/Cargo.lock",),
        consumers=("mojo",),
    ),
    # Python engine tests importing shared harness producer-metadata test helpers.
    CrossFamilySourceReader(
        reader_path=(
            "src/python/triton/tests/runner/training/test_training_producer_identity_contract.py"
        ),
        target_paths=(
            "tools/test-harness/tests/fixture_git_support.py",
            "tools/test-harness/tests/python_producer_source_test_support.py",
            "tools/test-harness/tests/python_producer_versions_test_support.py",
        ),
        consumers=("python_triton",),
    ),
    CrossFamilySourceReader(
        reader_path="src/python/jax/tests/runner/capabilities/test_capability_evidence.py",
        target_paths=("tools/test-harness/tests/python_producer_versions_test_support.py",),
        consumers=("python_jax",),
    ),
)


def _matches_rule_path(path: str, entry: str) -> bool:
    if entry.endswith("/"):
        return path == entry.rstrip("/") or path.startswith(entry)
    return path == entry


def shared_code_rule(path: str) -> SharedCodeRule | None:
    """Return the declared family-specific shared-code rule for path, or None if cross-cutting."""
    for rule in SHARED_CODE_RULES:
        if any(_matches_rule_path(path, entry) for entry in rule.paths):
            return rule
    return None


def cross_family_source_consumers(path: str) -> frozenset[str]:
    """Return extra component IDs whose files directly read or import path."""
    owners: set[str] = set()
    for entry in CROSS_FAMILY_SOURCE_READERS:
        if any(_matches_rule_path(path, target) for target in entry.target_paths):
            owners.update(entry.consumers)
    return frozenset(owners)


def is_non_python_shared_code_path(path: str) -> bool:
    """Whether path belongs exclusively to documentation or a non-Python family shared helper."""
    if any(path == prefix.rstrip("/") or path.startswith(prefix) for prefix in DOCS_SITE_SUBTREES):
        return True
    rule = shared_code_rule(path)
    return rule is not None and not rule.includes_python_producers
