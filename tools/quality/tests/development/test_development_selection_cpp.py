"""Known C++ inputs select their real owners without relaxing shared input refusal."""

from __future__ import annotations

from pathlib import Path

import pytest
from kamerton_quality.coverage_evidence import coverage_part_replay as replay
from kamerton_quality.development import development_selection as selection
from kamerton_quality.gate_registry import QualityComponent, validate_quality_registry

from tools.quality.tests.development.development_support import (
    PYTHON_ENGINE_COMPONENTS,
)
from tools.quality.tests.development.development_support import (
    REPOSITORY_ROOT as _ROOT,
)
from tools.quality.tests.native_toolchains.fixture_host_support import (
    fixture_git as _git,
)
from tools.quality.tests.native_toolchains.fixture_host_support import (
    stage_fixture_git,
)

_BASELINE = "a" * 40
_IDENTITY = selection.RuntimeIdentity(
    "sha256:" + "1" * 64, {"python": "observed"}, "kernel", "driver"
)
_CHECKERS = {"quality_tools", "smoke_harness"}
_SRC_SHARED = {"canonical_reference", "quality_tools", "smoke_harness"}
_DIAGNOSTIC = "tools/test-harness/probes/hardware_limits/rocm/"
_INPUTS = (
    (
        "spec/coverage/cpp-nonreportable-files.json",
        {"quality_tools"},
    ),
    *(
        (_DIAGNOSTIC + name, {"hardware_limits_native"})
        for name in (
            "CMakeLists.txt",
            "tests/help_failure_control.cmake",
            "tests/help_failure_fixture.sh",
            "tests/require_help.cmake",
        )
    ),
    *(
        ("src/cpp/kokkos/" + name, {"cpp_hip", "cpp_kokkos"})
        for name in (
            "CMakeLists.txt",
            "include/kamerton/kokkos/backend/device_compute_element.hpp",
            "include/kamerton/kokkos/backend/device_tensor.hpp",
            "source/backend/compute_element.hpp",
            "tests/backend/dtype_conversion_tests.cpp",
            "tests/data_type/compute_element_tests.cpp",
        )
    ),
)


@pytest.fixture
def components() -> tuple[QualityComponent, ...]:
    return validate_quality_registry(_ROOT / "spec/quality-gates.json", _ROOT)


@pytest.mark.parametrize(
    "relative,owners",
    _INPUTS,
    ids=(
        "cpp-manifest",
        "diagnostic-cmake",
        "diagnostic-exit-control",
        "diagnostic-shell-fixture",
        "diagnostic-help-wrapper",
        "kokkos-cmake",
        "kokkos-element-declaration",
        "kokkos-device-header",
        "kokkos-compute-helper",
        "kokkos-device-test",
        "kokkos-host-test",
    ),
)
def test_should_select_known_consumers_when_cpp_owned_input_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    components: tuple[QualityComponent, ...],
    relative: str,
    owners: set[str],
) -> None:
    # Given: Every actual registered component has a genuine PASS baseline.
    baselines = dict.fromkeys((row.component_id for row in components), _BASELINE)
    monkeypatch.setattr(
        selection, "_git", lambda _root, *args: (relative,) if args[0] == "diff" else ()
    )
    # When: The existing selector resolves a manifest, diagnostic input or Kokkos owner.
    observed = selection.select_components(tmp_path, components, baselines, (_IDENTITY, _IDENTITY))
    # Then: Actual consumers run; unrelated language baselines remain named and unchanged.
    expected = (
        owners
        if relative.endswith("cpp-nonreportable-files.json")
        else (owners | _SRC_SHARED if relative.startswith("src/") else owners | _CHECKERS)
    )
    assert observed.run == expected
    assert observed.kept == dict.fromkeys(baselines.keys() - observed.run, _BASELINE)
    assert not observed.requires_full


@pytest.mark.parametrize(
    "relative,owners",
    _INPUTS,
    ids=(
        "cpp-manifest",
        "diagnostic-cmake",
        "diagnostic-exit-control",
        "diagnostic-shell-fixture",
        "diagnostic-help-wrapper",
        "kokkos-cmake",
        "kokkos-element-declaration",
        "kokkos-device-header",
        "kokkos-compute-helper",
        "kokkos-device-test",
        "kokkos-host-test",
    ),
)
def test_should_change_complete_input_vectors_when_cpp_fixture_or_source_bytes_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    components: tuple[QualityComponent, ...],
    relative: str,
    owners: set[str],
) -> None:
    # Given: Real source bytes, including the executed shell fixture, enter every owner vector.
    target = tmp_path / relative
    target.parent.mkdir(parents=True)
    target.write_text("original input\n")
    shared = "canonical-reference/src/shared_contract.py"
    control = tmp_path / shared
    control.parent.mkdir(parents=True)
    control.write_text("unchanged shared input\n")
    monkeypatch.setattr(selection, "_git", lambda *_args: (relative, shared))
    scopes = {name: replay.part_owners(name, components) for name in ("cpp", "dotnet", "julia")} | {
        "hardware": frozenset({"hardware_limits_native"}),
        "integrity": frozenset(row.component_id for row in components),
    }
    before = {
        name: selection.component_input_digests(tmp_path, components, scope, _IDENTITY)
        for name, scope in scopes.items()
    }
    # When: Current consumed bytes change, without deleting any already-hashed vector key.
    target.write_text("changed actual input\n")
    after = {
        name: selection.component_input_digests(tmp_path, components, scope, _IDENTITY)
        for name, scope in scopes.items()
    }
    # Then: CPP/integrity and the diagnostic owner bind changes; .NET/Julia remain identical.
    expected = (
        {"integrity"}
        if relative.endswith("cpp-nonreportable-files.json")
        else {"cpp", "integrity"} | ({"hardware"} if "hardware_limits_native" in owners else set())
    )
    assert {name for name in before if before[name] != after[name]} == expected
    assert relative in after["integrity"]
    assert (relative in after["cpp"]) == ("cpp" in expected)


@pytest.mark.parametrize(
    "relative",
    (
        "spec/coverage/unclassified-manifest.json",
        "tools/test-harness/probes/hardware_limits_extra/toolchain.lock",
        "tools/test-harness/probes/hardware_limits/cpu/CMakeLists.txt",
        "tools/test-harness/probes/hardware_limits/common/publication.cpp",
        "spec/quality-gates.json",
        ".clang-tidy",
        "canonical-reference/src/shared_contract.py",
    ),
    ids=(
        "unknown-manifest",
        "unknown-neighbor-root",
        "unclassified-cpu-root",
        "unclassified-diagnostic-common",
        "shared-registry",
        "global-tool",
        "shared-source",
    ),
)
def test_should_keep_global_refusal_when_unknown_or_shared_input_changes(
    components: tuple[QualityComponent, ...], relative: str
) -> None:
    # Given: An unknown neighboring root or an actual policy/toolchain/shared input.
    identifiers = frozenset(row.component_id for row in components)
    # When: The same consumer resolver handles it after the known C++ cases.
    observed = selection._consumers(relative, components)
    # Then: No broad C++ exemption can remove any registered component's dependency.
    assert observed == identifiers


def test_should_keep_independent_consumers_when_cpp_family_or_julia_bridge_changes(
    components: tuple[QualityComponent, ...],
) -> None:
    # Given: Common C++ and the independent Julia bridge have different consumed read sets.
    common = "src/cpp/contracts/include/kamerton/contracts/protocol.hpp"
    bridge = "src/julia/Kamerton/deps/reactant_hip_target/CMakeLists.txt"
    # When: Existing family ownership resolves each path, without a Kokkos special case.
    shared = selection._consumers(common, components)
    julia = selection._consumers(bridge, components)
    # Then: CPP does not select Julia, while bridge ownership still selects the Julia owner.
    assert shared == {"cpp_hip", "cpp_kokkos", *_SRC_SHARED}
    assert julia == {"julia", *_SRC_SHARED}


def test_should_select_verification_when_known_classifier_changes(
    components: tuple[QualityComponent, ...],
) -> None:
    # Given: The new small classifier is consumed only by existing verification selection.
    known = "tools/quality/src/kamerton_quality/development/development_selection.py"
    unknown = "tools/quality/src/kamerton_quality/unclassified_selector.py"
    # When: Existing complete input maps classify the known helper and unknown neighbor.
    actual = selection._consumers(known, components)
    fallback = selection._consumers(unknown, components)
    # Then: The known leaf selects verification and the Python producers that read the whole
    # source root, never every component; unknown source still fails closed.
    assert actual == {"quality_tools", *PYTHON_ENGINE_COMPONENTS, "python_pytorch"}
    assert actual < {row.component_id for row in components}
    assert fallback == {row.component_id for row in components}


def test_should_recompute_both_git_readsets_when_complete_cpp_delta_changes(
    tmp_path: Path, components: tuple[QualityComponent, ...]
) -> None:
    # Given: Both real Git source roots retain the same shared registry and prior input bytes.
    original = tmp_path / "original"
    original.mkdir()
    for relative in ("spec/quality-gates.json", *(path for path, _owners in _INPUTS)):
        target = original / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("original input\n")
    _git(original, "init", "--quiet")
    stage_fixture_git(original)
    _git(original, "add", ".")
    _git(
        original,
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "commit",
        "-qm",
        "original",
    )
    baseline = _git(original, "rev-parse", "HEAD")
    current = tmp_path / "current"
    _git(tmp_path, "clone", "--quiet", str(original), str(current))
    stage_fixture_git(current)
    # When: The entire concrete CPP batch changes, both vectors are freshly read from Git.
    for relative, _owners in _INPUTS:
        (current / relative).write_text("changed current input\n")
    vectors = {
        name: tuple(
            selection.component_input_digests(
                root, components, replay.part_owners(name, components), _IDENTITY
            )
            for root in (original, current)
        )
        for name in ("cpp", "dotnet", "julia")
    }
    selected = selection.select_components(
        current,
        components,
        dict.fromkeys((row.component_id for row in components), baseline),
        (_IDENTITY, _IDENTITY),
    )
    # Then: CPP changes while .NET/Julia remain equal, without editing stored reports or keys.
    assert vectors["cpp"][0] != vectors["cpp"][1]
    assert vectors["dotnet"][0] == vectors["dotnet"][1]
    assert vectors["julia"][0] == vectors["julia"][1]
    assert selected.run == {"cpp_hip", "cpp_kokkos", "hardware_limits_native", *_SRC_SHARED}
