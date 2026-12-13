"""Changing a tool version within an allowed range or series still reruns affected checks."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import pytest
from kamerton_build import doctor
from kamerton_build.version_predicates import match_probe_output
from kamerton_quality.development import development_runtime as runtime
from kamerton_quality.development import development_selection as selection
from kamerton_quality.gate_registry import validate_quality_registry

from tools.quality.tests.build_frontdoor.build_frontdoor_support import (
    ROOT,
    matching_tool_versions,
    repository,
)

_BASELINE = "a" * 40
_BROWSER_GATE_COUNT = 2


@dataclass(frozen=True, slots=True)
class _RangeChangeCase:
    predicate: str
    version_before: str
    version_after: str
    keys: tuple[str, ...]
    expected_rerun: frozenset[str]
    expected_kept: frozenset[str]


def _stub_git_clean(monkeypatch: pytest.MonkeyPatch) -> None:
    def git(_root: Path, *arguments: str) -> tuple[str, ...]:
        if arguments[0] in {"diff", "ls-files"}:
            return ()
        return (_BASELINE,)

    monkeypatch.setattr(selection, "_git", git)


def _base_identity() -> runtime.RuntimeIdentity:
    return runtime.RuntimeIdentity(
        "sha256:" + "1" * 64,
        {
            ".venv/bin/python": '{"distributions":[["pytest","9.1.1"]],"python":"3.14.10"}',
            "cpp_hip::cmake --version": "cmake version 4.3.0",
            "cpp_kokkos::cmake --version": "cmake version 4.3.0",
            "hardware_limits_native::cmake --version": "cmake version 4.3.0",
            "rust_educational::chromium-browser --version": "Chromium 158.0.8127.36",
            "rust_optimized::chromium-browser --version": "Chromium 158.0.8127.36",
            "dotnet_educational::dotnet --version": "11.0.100",
            "rust_burn::cargo +1.99.1 --version": "cargo 1.99.1",
        },
        "7.3.6-200.fc44.x86_64",
        "observed-gpu-firmware",
    )


def test_should_rerun_canonical_reference_when_python_patch_changes_within_series(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: two CPython 3.14 patch versions that both pass doctor's ==3.14.* series predicate.
    registry = repository(tmp_path)
    tool_versions = matching_tool_versions(registry)
    for patch_output in ("Python 3.14.10", "Python 3.14.11"):
        monkeypatch.setattr(
            doctor,
            "_probe",
            lambda argv, _root, py=patch_output: (True, tool_versions.get(argv[0], py)),
        )
        monkeypatch.setattr("kamerton_build.doctor.shutil.which", lambda _name: "/fixture/tool")
        report = doctor.inspect(registry, registry.select("python", None))
        assert report["toolchains"][0]["status"] == "ready"
        assert report["observed_tool_versions"]["python"] == patch_output.split()[-1]

    components = validate_quality_registry(ROOT / "spec/quality-gates.json", ROOT)
    baselines = dict.fromkeys((row.component_id for row in components), _BASELINE)
    _stub_git_clean(monkeypatch)
    before = _base_identity()
    after = replace(
        before,
        tool_versions={
            **before.tool_versions,
            ".venv/bin/python": '{"distributions":[["pytest","9.1.1"]],"python":"3.14.11"}',
        },
    )

    # When: development selection compares the two passing 3.14.x patch environments.
    selected = selection.select_components(tmp_path, components, baselines, (before, after))

    # Then: the shared Python patch change invalidates canonical_reference and forces a full rerun.
    assert selected.requires_full is True
    assert "canonical_reference" in selected.run
    assert not selected.kept


@pytest.mark.parametrize(
    "case",
    (
        pytest.param(
            _RangeChangeCase(
                ">=3.28",
                "cmake version 4.3.0",
                "cmake version 4.3.1",
                (
                    "cpp_hip::cmake --version",
                    "cpp_kokkos::cmake --version",
                    "hardware_limits_native::cmake --version",
                ),
                frozenset({"cpp_hip", "cpp_kokkos", "hardware_limits_native"}),
                frozenset({"dotnet_educational", "rust_burn"}),
            ),
            id="cmake-within-minimum",
        ),
        pytest.param(
            _RangeChangeCase(
                ">=157",
                "Chromium 158.0.8127.36",
                "Chromium 159.0rc1",
                (
                    "rust_educational::chromium-browser --version",
                    "rust_optimized::chromium-browser --version",
                ),
                frozenset({"rust_educational", "rust_optimized"}),
                frozenset({"dotnet_educational", "rust_burn", "cpp_hip"}),
            ),
            id="chromium-preview-within-minimum",
        ),
    ),
)
def test_should_rerun_only_affected_consumers_when_tool_changes_within_allowed_range(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: _RangeChangeCase
) -> None:
    # Given: two distinct observed tool versions that BOTH satisfy the approved range predicate.
    assert match_probe_output(case.predicate, case.version_before)[0] is True
    assert match_probe_output(case.predicate, case.version_after)[0] is True
    components = validate_quality_registry(ROOT / "spec/quality-gates.json", ROOT)
    baselines = dict.fromkeys((row.component_id for row in components), _BASELINE)
    _stub_git_clean(monkeypatch)
    before = _base_identity()
    updated = dict(before.tool_versions)
    for key in case.keys:
        updated[key] = case.version_after
    after = replace(before, tool_versions=updated)

    # When: development selection compares the unchanged source tree across the in-range upgrade.
    selected = selection.select_components(tmp_path, components, baselines, (before, after))

    # Then: every consumer of that range-checked tool reruns while unrelated components stay kept.
    assert selected.requires_full is False
    assert selected.run == case.expected_rerun
    assert case.expected_kept <= set(selected.kept)


def test_should_probe_chromium_browser_when_registered_wasm_gate_runs_check_browser() -> None:
    # Given: the real registered Rust WebAssembly browser test command from spec/quality-gates.json.
    components = validate_quality_registry(ROOT / "spec/quality-gates.json", ROOT)
    browser_commands = [
        command
        for component in components
        if component.component_id in {"rust_educational", "rust_optimized"}
        for rows in component.gates.values()
        for command in rows
        if any("check-browser.mjs" in arg for arg in command)
    ]
    # When: runtime metadata discovery maps those commands to read-only version probes.
    # Then: chromium-browser --version is probed alongside node --version so upgrades invalidate.
    assert len(browser_commands) == _BROWSER_GATE_COUNT
    for command in browser_commands:
        probes = runtime._command_probes(command)
        assert ("chromium-browser", "--version") in probes
        assert ("node", "--version") in probes
