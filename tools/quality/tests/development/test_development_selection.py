"""Change-based development selection; prior evidence never becomes fresh full coverage."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import pytest
from kamerton_quality import cli
from kamerton_quality.development import development_selection as selection
from kamerton_quality.development.development_runtime import runtime_identity, runtime_projection
from kamerton_quality.gate_registry import (
    QualityComponent,
    RegistryError,
    SourceBudgets,
    validate_quality_registry,
)

_BASELINE = "a" * 40
_OLDER = "b" * 40
_IDENTITY = selection.RuntimeIdentity(
    "sha256:" + "1" * 64,
    {"python": "observed-3.14"},
    "observed-host-kernel",
    "observed-amdgpu-driver",
)
_COMPONENTS = tuple(
    QualityComponent(
        identifier,
        "interpreted",
        Path(path),
        {gate: ((gate,),) for gate in ("format", "duplication", "test")},
        SourceBudgets(450, 80, 300, 10),
    )
    for identifier, path in (
        ("dotnet_educational", "src/dotnet"),
        ("julia", "src/julia/Kamerton"),
        ("quality_tools", "tools/quality"),
    )
)


@pytest.mark.parametrize(
    "field",
    (
        pytest.param("host_kernel", id="kernel-missing-before-and-after"),
        pytest.param("gpu_driver", id="driver-missing-before-and-after"),
    ),
)
def test_should_select_all_ordinary_consumers_when_both_shared_version_observations_are_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    # Given: Equal but incomplete observations are not evidence that shared versions are unchanged.
    _git_inputs(monkeypatch, {})
    identity = (
        replace(_IDENTITY, host_kernel="")
        if field == "host_kernel"
        else replace(_IDENTITY, gpu_driver="")
    )
    owners = frozenset(row.component_id for row in _COMPONENTS)
    # When: The ordinary selector uses retention input projection without instrumented-only rules.
    selected = selection.select_components(
        tmp_path,
        _COMPONENTS,
        dict.fromkeys(owners, _BASELINE),
        (identity, identity),
        instrumented=False,
    )
    # Then: Missing shared context selects all; fresh capture still records unknown honestly.
    assert selected.run == owners and selected.requires_full and not selected.kept
    assert runtime_projection(identity, owners, instrumented=False, for_reuse=False)[field] == ""


def test_should_rerun_ordinary_owner_when_both_own_version_observations_are_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: Equal empty own versions cannot certify equality in ordinary retained selection.
    _git_inputs(monkeypatch, {})
    identity = replace(
        _IDENTITY, tool_versions={**_IDENTITY.tool_versions, "dotnet_educational::compiler": ""}
    )
    owners = frozenset(row.component_id for row in _COMPONENTS)
    # When: The actual ordinary caller performs version-scoped component selection.
    selected = selection.select_components(
        tmp_path,
        _COMPONENTS,
        dict.fromkeys(owners, _BASELINE),
        (identity, identity),
        instrumented=False,
    )
    # Then: Only the affected owner reruns; unrelated languages retain their genuine baseline.
    assert selected.run == {"dotnet_educational"} and not selected.requires_full
    assert selected.kept == dict.fromkeys(owners - selected.run, _BASELINE)


@pytest.mark.parametrize("known", (True, False), ids=("shared-host-fixture", "unknown-neighbor"))
def test_should_select_harness_consumers_when_shared_synthetic_launcher_fixture_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, known: bool
) -> None:
    # Given: A known HOST-only fixture dependency, beside an unclassified neighboring input.
    harness = replace(
        _COMPONENTS[-1], component_id="smoke_harness", path=Path("tools/test-harness")
    )
    components = (*_COMPONENTS, harness)
    name = "benchmark_registered_runtime_support.py" if known else "unclassified_launcher.py"
    _git_inputs(monkeypatch, {_BASELINE: ("tools/test-harness/tests/" + name,)})
    baselines = dict.fromkeys((row.component_id for row in components), _BASELINE)
    # When: Existing consumed-readset selection resolves the concrete changed file.
    observed = selection.select_components(tmp_path, components, baselines, (_IDENTITY, _IDENTITY))
    # Then: Harness/verification consumers run; unknown inputs still select every component.
    expected = {"smoke_harness", "quality_tools"} if known else set(baselines)
    assert observed.run == expected


def _git_inputs(
    monkeypatch: pytest.MonkeyPatch,
    changes: Mapping[str, tuple[str, ...]],
    untracked: tuple[str, ...] = (),
) -> None:
    def git(_root: Path, *arguments: str) -> tuple[str, ...]:
        if arguments[0] == "diff":
            return changes.get(arguments[-2], ())
        return untracked if arguments[0] == "ls-files" else (_BASELINE,)

    monkeypatch.setattr(selection, "_git", git)


@pytest.mark.parametrize(
    ("paths", "expected"),
    (
        pytest.param(
            ("src/dotnet/Kamerton.Educational/Engine.cs",),
            {"dotnet_educational", "quality_tools"},
            id="dotnet-excludes-julia",
        ),
        pytest.param(
            ("src/python/shared/source_identity.py",), {"quality_tools"}, id="family-consumer"
        ),
        pytest.param(
            ("canonical-reference/src/judge.py",),
            {row.component_id for row in _COMPONENTS},
            id="canonical-global",
        ),
        pytest.param(
            ("tests/conformance/goldens/case.bin",),
            {row.component_id for row in _COMPONENTS},
            id="golden-global",
        ),
        pytest.param(
            ("spec/decisions/GRAPH-001.json",),
            {row.component_id for row in _COMPONENTS},
            id="contract-global",
        ),
        pytest.param(
            ("unmapped-input",), {row.component_id for row in _COMPONENTS}, id="unknown-global"
        ),
        pytest.param(
            ("checkout-policy.json",),
            {row.component_id for row in _COMPONENTS},
            id="checkout-policy-remains-conservatively-global",
        ),
        pytest.param(
            ("src/dotnet/removed.cs", "src/julia/renamed.jl"),
            {row.component_id for row in _COMPONENTS},
            id="deleted-and-renamed-input-owners",
        ),
    ),
)
def test_should_select_consumers_when_tracked_input_paths_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    paths: tuple[str, ...],
    expected: set[str],
) -> None:
    # Given: Each component has a genuine PASS baseline and the actual tracked diff.
    _git_inputs(monkeypatch, {_BASELINE: paths})
    baselines = dict.fromkeys((row.component_id for row in _COMPONENTS), _BASELINE)
    # When: Existing roots and the small consumer map select affected components.
    observed = selection.select_components(tmp_path, _COMPONENTS, baselines, (_IDENTITY, _IDENTITY))
    # Then: Only real consumers run unless a shared/global/unknown path changed.
    assert observed.run == expected
    assert observed.kept == dict.fromkeys(baselines.keys() - expected, _BASELINE)
    assert not observed.requires_full


def test_should_select_every_registered_owner_when_its_source_root_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: The actual approved component roster, each with a genuine prior PASS identity.
    root = Path(__file__).resolve().parents[4]
    components = validate_quality_registry(root / "spec/quality-gates.json", root)
    baselines = dict.fromkeys((row.component_id for row in components), _BASELINE)
    selected: dict[str, frozenset[str]] = {}
    # When: Each registered component's own source root independently supplies a changed input.
    for component in components:
        changed_path = (component.path / "changed_source.py").as_posix()
        _git_inputs(monkeypatch, {_BASELINE: (changed_path,)})
        observed = selection.select_components(
            tmp_path, components, baselines, (_IDENTITY, _IDENTITY)
        )
        selected[component.component_id] = observed.run
    # Then: No early family-prefix return can omit an actual registered owner.
    missing = [identifier for identifier, run in selected.items() if identifier not in run]
    assert missing == []


def test_should_select_both_registered_python_additions_when_shared_python_source_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: The actual roster and a shared Python change under matching runtime identities.
    root = Path(__file__).resolve().parents[4]
    components = validate_quality_registry(root / "spec/quality-gates.json", root)
    baselines = dict.fromkeys((row.component_id for row in components), _BASELINE)
    _git_inputs(monkeypatch, {_BASELINE: ("src/python/shared/source_identity.py",)})
    # When: Shared-family consumers are combined with the registered Python owners.
    observed = selection.select_components(tmp_path, components, baselines, (_IDENTITY, _IDENTITY))
    # Then: JAX and IREE run alongside Triton and shared suites, without unrelated native engines.
    assert observed.run == {
        "python_triton",
        "python_jax",
        "python_iree",
        "python_pytorch",
        "canonical_reference",
        "quality_tools",
        "smoke_harness",
    }
    assert observed.kept == dict.fromkeys(baselines.keys() - observed.run, _BASELINE)
    assert not observed.requires_full


@pytest.mark.parametrize(
    "input_kind",
    (
        pytest.param("untracked", id="new-ignored-fixture"),
        pytest.param("older", id="each-own-pass-baseline"),
        pytest.param("missing", id="no-genuine-pass"),
        pytest.param("failed", id="failed-is-not-a-pass"),
    ),
)
def test_should_run_component_when_its_actual_inputs_or_baseline_are_unbound(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    input_kind: str,
) -> None:
    # Given: One component has an earlier baseline, new input or no valid genuine PASS.
    baselines = dict.fromkeys((row.component_id for row in _COMPONENTS), _BASELINE)
    _git_inputs(
        monkeypatch,
        {_OLDER: ("src/dotnet/test/data.bin",)},
        ("src/dotnet/test/ignored-data.bin",) if input_kind == "untracked" else (),
    )
    baselines["dotnet_educational"] = {"older": _OLDER, "missing": "", "failed": "failed"}.get(
        input_kind, _BASELINE
    )
    # When: Selection compares each prior commit separately, including relevant new inputs.
    observed = selection.select_components(tmp_path, _COMPONENTS, baselines, (_IDENTITY, _IDENTITY))
    # Then: A missing or changed component runs while unaffected Julia keeps named earlier evidence.
    assert "dotnet_educational" in observed.run and "julia" not in observed.run
    assert observed.kept["julia"] == _BASELINE
    assert f"julia@{_BASELINE}" in observed.landing_note()
    assert "EARLIER PASS" in observed.landing_note()


@pytest.mark.parametrize(
    ("field", "value", "full"),
    (
        pytest.param(
            "environment_fingerprint", "sha256:" + "2" * 64, True, id="actual-environment-change"
        ),
        pytest.param(
            "tool_versions", {"python": "changed-observed-version"}, True, id="toolchain-change"
        ),
        pytest.param("environment_fingerprint", "mutable-tag", True, id="environment-unbound"),
        pytest.param("host_kernel", "changed-host-kernel", True, id="host-kernel-change"),
        pytest.param("gpu_driver", "changed-amdgpu-driver", True, id="host-driver-change"),
    ),
)
def test_should_force_required_scope_when_actual_global_runtime_identity_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: object,
    full: bool,
) -> None:
    # Given: A genuine last-full identity and one adjacent actual runtime change.
    _git_inputs(monkeypatch, {})
    current = runtime_identity(
        {
            "environment_fingerprint": _IDENTITY.environment_fingerprint,
            "tool_versions": _IDENTITY.tool_versions,
            "host_kernel": _IDENTITY.host_kernel,
            "gpu_driver": _IDENTITY.gpu_driver,
            "unbound_inputs": (),
            field: value,
        }
    )
    # When: One global identity is compared; no component-local snapshots are invented.
    observed = selection.select_components(
        tmp_path,
        _COMPONENTS,
        dict.fromkeys((row.component_id for row in _COMPONENTS), _BASELINE),
        (_IDENTITY, current),
    )
    # Then: Shared recorded versions, including kernel/driver, select ALL.
    assert observed.requires_full is full
    assert observed.run == {row.component_id for row in _COMPONENTS}


def test_should_refuse_development_acceptance_when_language_evidence_destinations_are_absent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: No explicit state/output destination for the development entrypoint.
    monkeypatch.setattr(
        "kamerton_quality.coverage_core.coverage_gate.load_coverage_decision",
        lambda _paths: {"execution": {}},
    )
    arguments = argparse.Namespace(
        repository_root=tmp_path, development=True, development_state=None
    )
    # When: The existing quality CLI receives an explicit development request.
    with pytest.raises(RegistryError, match="requires --development-output"):
        cli._run_check(arguments)
    # Then: No partial language run silently creates evidence without its required destination.
    assert not (tmp_path / "build").exists()


def test_should_select_all_when_git_inputs_are_unavailable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: Earlier PASS identities exist but their actual Git diff cannot be read.
    def unavailable(_root: Path, *_arguments: str) -> tuple[str, ...]:
        raise RegistryError("unavailable Git")

    monkeypatch.setattr(selection, "_git", unavailable)
    # When: The selector cannot bind current inputs to those historical commits.
    observed = selection.select_components(
        tmp_path,
        _COMPONENTS,
        dict.fromkeys((row.component_id for row in _COMPONENTS), _BASELINE),
        (_IDENTITY, _IDENTITY),
    )
    # Then: No component is skipped on an unverified input comparison.
    assert observed.run == {row.component_id for row in _COMPONENTS} and not observed.kept
