"""Cross-family source edits select every declared external reader across selection seams."""

from __future__ import annotations

from pathlib import Path

import pytest
from kamerton_build import changed_components
from kamerton_quality.development import development_selection as selection
from kamerton_quality.development.development_runtime import RuntimeIdentity
from kamerton_quality.development.selection_explanation import classify_path
from kamerton_quality.gate_registry import QualityComponent, validate_quality_registry
from kamerton_smoke import shared_code_map
from kamerton_smoke.input_ownership import input_consumers
from kamerton_smoke.shared_code_map import (
    CROSS_FAMILY_SOURCE_READERS,
    CrossFamilySourceReader,
    cross_family_source_consumers,
)

from tools.quality.tests.native_toolchains.fixture_host_support import fixture_git

_ROOT = Path(__file__).resolve().parents[4]
_BASELINE = "a" * 40
_RUNTIME = RuntimeIdentity(
    "sha256:" + "1" * 64,
    {"python": "observed-3.14"},
    "observed-host-kernel",
    "observed-amdgpu-driver",
)
_RUST_OWNERS = {"rust_educational", "rust_burn", "rust_cubecl", "rust_optimized"}
_SHARED_SOURCE = {"canonical_reference", "quality_tools", "smoke_harness"}


def _components() -> tuple[QualityComponent, ...]:
    return validate_quality_registry(_ROOT / "spec/quality-gates.json", _ROOT)


@pytest.mark.parametrize(
    ("changed_path", "expected_components", "expected_trigger"),
    (
        pytest.param(
            "src/rust/educational/src/lib.rs",
            {*_RUST_OWNERS, *_SHARED_SOURCE},
            "family:rust",
            id="ordinary-rust-file-selects-shared-suites",
        ),
        pytest.param(
            "src/cpp/hip/source/engine.cpp",
            {"cpp_hip", "cpp_kokkos", *_SHARED_SOURCE},
            "family:cpp",
            id="ordinary-cpp-file-selects-shared-suites",
        ),
        pytest.param(
            "src/dotnet/Kamerton.Educational/Engine.cs",
            {"dotnet_educational", "dotnet_optimized", *_SHARED_SOURCE},
            "family:dotnet",
            id="ordinary-dotnet-file-selects-shared-suites",
        ),
        pytest.param(
            "src/julia/Kamerton/src/Kamerton.jl",
            {"julia", *_SHARED_SOURCE},
            "family:julia",
            id="ordinary-julia-file-selects-shared-suites",
        ),
        pytest.param(
            "src/mojo/kamerton-engine-mojo.mojo",
            {"mojo", *_SHARED_SOURCE},
            "family:mojo",
            id="ordinary-mojo-file-selects-shared-suites",
        ),
        pytest.param(
            "src/mojo/tests/max_gpu/compiled/probe.mojo",
            {"mojo", *_SHARED_SOURCE},
            "shared:mojo",
            id="mojo-compiled-gpu-test-selects-shared-suites",
        ),
        pytest.param(
            "src/python/jax/src/kamerton_jax/__init__.py",
            {"python_triton", "python_jax", "python_iree", "python_pytorch", *_SHARED_SOURCE},
            "family:python",
            id="ordinary-python-file-selects-shared-suites",
        ),
        pytest.param(
            "src/python/shared/src/kamerton_python_shared/source_identity.py",
            {
                "python_triton",
                "python_jax",
                "python_iree",
                "python_pytorch",
                "benchmark_tui",
                *_SHARED_SOURCE,
            },
            "cross-family:python",
            id="python-shared-src-also-selects-benchmark-tui",
        ),
        pytest.param(
            "src/dotnet/Kamerton.TestSupport/Optimizer/q8-hard-cases.json",
            {
                "dotnet_educational",
                "dotnet_optimized",
                "cpp_hip",
                "cpp_kokkos",
                "julia",
                "mojo",
                *_RUST_OWNERS,
                *_SHARED_SOURCE,
            },
            "cross-family:dotnet",
            id="dotnet-q8-fixture-selects-all-consuming-families",
        ),
        pytest.param(
            "src/cpp/.clang-tidy",
            {
                "cpp_hip",
                "cpp_kokkos",
                "hardware_limits_native",
                "julia",
                *_SHARED_SOURCE,
            },
            "cross-family:cpp",
            id="cpp-clang-tidy-selects-hardware-limits-and-julia-reactant",
        ),
        pytest.param(
            "src/rust/rust-toolchain.toml",
            {*_RUST_OWNERS, "mojo", *_SHARED_SOURCE},
            "cross-family:rust",
            id="rust-toolchain-selects-mojo-and-shared-suites",
        ),
    ),
)
def test_should_select_declared_cross_family_readers_when_target_source_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    changed_path: str,
    expected_components: set[str],
    expected_trigger: str,
) -> None:
    # Given: the live component roster with genuine prior passes and one changed source path.
    components = _components()
    baselines = dict.fromkeys((row.component_id for row in components), _BASELINE)

    def fake_git(_root: Path, *arguments: str) -> tuple[str, ...]:
        if arguments[0] == "diff":
            return (changed_path,)
        return () if arguments[0] == "ls-files" else (_BASELINE,)

    monkeypatch.setattr(selection, "_git", fake_git)

    # When: ordinary development selection and input_consumers resolve the changed source path.
    selected = selection.select_components(
        tmp_path, components, baselines, (_RUNTIME, _RUNTIME), instrumented=False
    )

    # Then: every declared cross-family consumer runs while unrelated families remain kept.
    assert selected.run == expected_components
    assert input_consumers(changed_path, components, instrumented=False) == expected_components
    assert selected.triggers == (expected_trigger,)
    assert classify_path(changed_path, components, instrumented=False) == expected_trigger


@pytest.mark.parametrize(
    ("changed_path", "expected_shared"),
    (
        pytest.param(
            "src/rust/educational/src/lib.rs",
            _SHARED_SOURCE,
            id="rust-source-selects-all-three-shared-suites",
        ),
        pytest.param(
            "src/cpp/hip/source/engine.cpp",
            _SHARED_SOURCE,
            id="cpp-source-selects-all-three-shared-suites",
        ),
        pytest.param(
            "src/dotnet/Kamerton.Educational/Engine.cs",
            _SHARED_SOURCE,
            id="dotnet-source-selects-all-three-shared-suites",
        ),
        pytest.param(
            "src/julia/Kamerton/src/Kamerton.jl",
            _SHARED_SOURCE,
            id="julia-source-selects-all-three-shared-suites",
        ),
        pytest.param(
            "src/mojo/kamerton-engine-mojo.mojo",
            _SHARED_SOURCE,
            id="mojo-source-selects-all-three-shared-suites",
        ),
        pytest.param(
            "src/python/jax/src/kamerton_jax/__init__.py",
            _SHARED_SOURCE,
            id="python-source-selects-all-three-shared-suites",
        ),
        pytest.param(
            "src/cpp/.clang-format",
            {"hardware_limits_native", *_SHARED_SOURCE},
            id="cpp-clang-format-adds-hardware-limits",
        ),
        pytest.param(
            "src/cpp/cryptography/source/sha256.cpp",
            {"hardware_limits_native", *_SHARED_SOURCE},
            id="cpp-cryptography-adds-hardware-limits",
        ),
        pytest.param(
            "src/python/shared/src/kamerton_python_shared/source_identity.py",
            {"benchmark_tui", *_SHARED_SOURCE},
            id="python-shared-src-adds-benchmark-tui",
        ),
    ),
)
def test_should_select_cross_family_shared_components_when_scoped_family_check_runs(
    tmp_path: Path,
    changed_path: str,
    expected_shared: set[str],
) -> None:
    # Given: a git fixture whose only diff against HEAD edits one family-owned source path.
    target = tmp_path / changed_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("base\n", encoding="utf-8")
    fixture_git(tmp_path, "init", "-q", "-b", "main")
    fixture_git(tmp_path, "add", "-A")
    fixture_git(
        tmp_path,
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "commit",
        "-q",
        "-m",
        "base",
    )
    target.write_text("edited\n", encoding="utf-8")
    components = (
        {"component_id": "canonical_reference", "path": "canonical-reference"},
        {"component_id": "benchmark_tui", "path": "tools/benchmark-tui"},
        {
            "component_id": "hardware_limits_native",
            "path": "tools/test-harness/probes/hardware_limits",
        },
        {"component_id": "quality_tools", "path": "tools/quality"},
        {"component_id": "smoke_harness", "path": "tools/test-harness"},
    )
    shared = (
        "canonical_reference",
        "benchmark_tui",
        "hardware_limits_native",
        "quality_tools",
        "smoke_harness",
    )

    # When: changed_shared computes which shared components a scoped family check must run.
    observed = changed_components.changed_shared(tmp_path, components, shared, "HEAD")

    # Then: every shared component with a declared cross-family reader on that file is selected.
    assert observed == expected_shared


@pytest.mark.parametrize(
    ("helper_path", "expected_importers"),
    (
        pytest.param(
            "tools/test-harness/tests/fixture_git_support.py",
            frozenset({"python_triton"}),
            id="fixture-git-helper-selects-python-triton",
        ),
        pytest.param(
            "tools/test-harness/tests/python_producer_source_test_support.py",
            frozenset({"python_triton"}),
            id="producer-source-helper-selects-python-triton",
        ),
        pytest.param(
            "tools/test-harness/tests/python_producer_versions_test_support.py",
            frozenset({"python_triton", "python_jax"}),
            id="producer-versions-helper-selects-triton-and-jax",
        ),
    ),
)
def test_should_select_importing_python_components_when_harness_producer_helper_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    helper_path: str,
    expected_importers: frozenset[str],
) -> None:
    # Given: the live component roster and a change touching one cross-imported harness helper.
    components = _components()
    baselines = dict.fromkeys((row.component_id for row in components), _BASELINE)

    def fake_git(_root: Path, *arguments: str) -> tuple[str, ...]:
        if arguments[0] == "diff":
            return (helper_path,)
        return () if arguments[0] == "ls-files" else (_BASELINE,)

    monkeypatch.setattr(selection, "_git", fake_git)

    # When: cross-family reader ownership and --changed selection resolve the harness helper.
    declared = cross_family_source_consumers(helper_path)
    selected = selection.select_components(
        tmp_path, components, baselines, (_RUNTIME, _RUNTIME), instrumented=False
    )

    # Then: the exact importing Python components are declared and selected under --changed.
    assert declared == expected_importers
    assert expected_importers <= selected.run
    assert "smoke_harness" in selected.run
    assert expected_importers <= input_consumers(helper_path, components, instrumented=False)
    for entry in CROSS_FAMILY_SOURCE_READERS:
        assert (_ROOT / entry.reader_path).is_file(), entry.reader_path
        for target in entry.target_paths:
            assert (_ROOT / target.rstrip("/")).exists(), target


def test_should_union_cross_family_consumers_when_scoped_tool_path_has_external_reader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a narrowed tools/ helper that gains a declared external engine reader.
    components = _components()
    scoped_path = "tools/test-harness/tests/benchmark_registered_runtime_support.py"
    baseline = input_consumers(scoped_path, components, instrumented=False)
    assert baseline == frozenset({"smoke_harness", "quality_tools"})
    planted = (
        *CROSS_FAMILY_SOURCE_READERS,
        CrossFamilySourceReader(
            reader_path=(
                "src/python/triton/tests/runner/training/"
                "test_training_producer_identity_contract.py"
            ),
            target_paths=(scoped_path,),
            consumers=("python_triton",),
        ),
    )
    monkeypatch.setattr(shared_code_map, "CROSS_FAMILY_SOURCE_READERS", planted)

    # When: input_consumers resolves the narrowed non-src/ path with that cross-family reader.
    observed = input_consumers(scoped_path, components, instrumented=False)

    # Then: the declared external consumer is unioned alongside the tool's own owners.
    assert observed == frozenset({"smoke_harness", "quality_tools", "python_triton"})
