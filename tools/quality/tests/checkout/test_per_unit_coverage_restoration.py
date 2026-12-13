"""Per-unit coverage restoration enforces restored units while suspended units stay ordinary."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

import pytest
from kamerton_quality.coverage_core import coverage_gate, coverage_source
from kamerton_quality.coverage_dotnet import coverage_dotnet_build
from kamerton_quality.coverage_evidence import coverage_part_replay, coverage_raw_reuse
from kamerton_quality.coverage_execution import coverage_execution, coverage_failure
from kamerton_quality.development import development_runtime
from kamerton_quality.gate_registry import RegistryError
from kamerton_quality.language_verification import (
    model,
    refactoring,
    release,
    results,
    session,
    state,
    workflow,
)

from tools.quality.tests.checker_controls.engine_registry_fixture_support import (
    write_engine_registry,
)
from tools.quality.tests.checkout.coverage_restoration_support import (
    PartialWorkflowInputs,
    execute_stubbed_partial_workflow,
)
from tools.quality.tests.checkout.test_development_refactoring import (
    _RUNTIME,
    _component,
    _policy,
)
from tools.quality.tests.language_verification.test_release_context import _setup as _release_setup
from tools.quality.tests.language_verification.test_retained_preparation import _preparation

_SOURCE = {"KAMERTON_SOURCE_COMMIT": "a" * 40, "KAMERTON_SOURCE_TREE": "b" * 40}


def _all_eight_unit_languages() -> tuple[model.Language, ...]:
    components = tuple(
        _component(name)
        for name in (
            "dotnet_educational",
            "rust_burn",
            "cpp_hip",
            "julia",
            "python_triton",
            "canonical_reference",
            "mojo",
            "quality_tools",
        )
    )
    return model.languages(components)


@dataclass(frozen=True, slots=True)
class NativeFixtureSpec:
    part_id: str = "dotnet"
    source_path: str = "src/dotnet/Sample.cs"
    content: bytes = b"namespace Kamerton { public static class Sample {} }\n"
    owner_engine: str = "dotnet_educational"
    engine_ids: tuple[str, ...] = ("dotnet_educational", "dotnet_optimized")


_DOTNET_FIXTURE = NativeFixtureSpec()


def _install_native_fixture(
    root: Path,
    *,
    covered_statements: int,
    spec: NativeFixtureSpec = _DOTNET_FIXTURE,
) -> tuple[coverage_raw_reuse.CoveragePart, dict[str, object]]:
    source = root / spec.source_path
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_bytes(spec.content)
    digest = hashlib.sha256(spec.content).hexdigest()
    write_engine_registry(root, spec.engine_ids)
    (root / "spec/quality-gates.json").write_text(json.dumps({"shared_component_minimums": {}}))
    part = coverage_raw_reuse.CoveragePart(
        spec.part_id,
        {
            "attempt_id": "attempt-1",
            "source_commit": "a" * 40,
            "source_tree": "b" * 40,
            "repository_root": str(root),
        },
        {spec.owner_engine: "c" * 64},
        (),
        {},
        {
            "status": "passed",
            "language_id": spec.part_id,
            "include_in_aggregate": True,
            "files": [
                {
                    "path": spec.source_path,
                    "owner": f"engine:{spec.owner_engine}",
                    "source_sha256": digest,
                    "counts": coverage_source.counts_document(
                        coverage_source.CoverageCounts(covered_statements, 100, 0, 0)
                    ),
                }
            ],
        },
        "",
        (),
        {},
    )
    decision: dict[str, object] = {
        "thresholds": {"protected_source_subfloors": []},
        "execution": {"test_reuse": {"approved_duplicate_commands": []}},
    }
    return part, decision


def _run_partial_workflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, covered_statements: int
) -> tuple[int, dict[str, object], list[str], list[str], tuple[model.Language, ...]]:
    policy = _policy(tmp_path, dotnet=refactoring.ENFORCED)
    ordered = _all_eight_unit_languages()
    part, decision = _install_native_fixture(tmp_path, covered_statements=covered_statements)
    run = execute_stubbed_partial_workflow(
        tmp_path,
        monkeypatch,
        PartialWorkflowInputs(policy, ordered, part, decision, _SOURCE),
    )
    return (
        run.exit_code,
        run.document,
        list(run.ordinary_seen),
        list(run.collectors_seen),
        ordered,
    )


def test_should_admit_collectors_when_one_unit_is_enforced_and_seven_are_suspended(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: One unit is enforced while the other seven units remain suspended for refactoring.
    policy = _policy(tmp_path, dotnet=refactoring.ENFORCED)
    carrier = coverage_execution._RunState(
        tmp_path, coverage_execution.default_coverage_paths(tmp_path), {}, True
    )
    commands: tuple[dict[str, object], ...] = ({"id": "coverage_census", "argv": ["census"]},)
    seen: list[str] = []
    monkeypatch.setattr(session, "validate_quality_registry", lambda *_args: ())
    monkeypatch.setattr(coverage_raw_reuse, "source_environment", lambda *_args: _SOURCE)
    monkeypatch.setattr(development_runtime, "observe_runtime", lambda *_args: _RUNTIME)
    monkeypatch.setattr(
        coverage_part_replay, "require_part_policy", lambda _root: seen.append("policy")
    )

    def prepare_env(
        *_args: object, **_kwargs: object
    ) -> tuple[coverage_execution._RunState, tuple[dict[str, object], ...]]:
        seen.append("env")
        return carrier, commands

    monkeypatch.setattr(coverage_execution, "_prepare_environment", prepare_env)
    # When: Session admission initializes the partially restored development run.
    current = session.admit(tmp_path, tmp_path / "build/attempt")
    # Then: Collector policy and environment are admitted so the enforced unit can run coverage.
    assert sum(not policy.enabled(unit) for unit in refactoring.UNITS) == len(refactoring.UNITS) - 1
    assert seen == ["policy", "env"]
    assert current.commands == commands
    assert current.collects("dotnet")
    assert not current.collects("rust")


@pytest.mark.parametrize(
    ("covered_statements", "expected_exit", "expected_dotnet_status"),
    (
        pytest.param(85, 0, "passed", id="enforced-passes-floor"),
        pytest.param(79, 1, "failed", id="enforced-below-floor"),
    ),
)
def test_should_judge_only_enforced_unit_floors_when_one_unit_is_enforced_and_seven_suspended(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    covered_statements: int,
    expected_exit: int,
    expected_dotnet_status: str,
) -> None:
    # Given: Dotnet is enforced with its unchanged 8000 bps floor and seven units are suspended.
    # When: The real language workflow executes and judges against real unchanged floors.
    exit_code, document, ordinary_seen, collectors_seen, ordered = _run_partial_workflow(
        tmp_path, monkeypatch, covered_statements=covered_statements
    )
    # Then: Only dotnet runs coverage; exit is 0 on passing floor and 1 when below floor.
    verdicts = cast(dict[str, dict[str, object]], document["languages"])
    assert exit_code == expected_exit
    assert collectors_seen == ["dotnet"]
    assert len(ordinary_seen) == len(ordered)
    assert set(ordinary_seen) == {row.language_id for row in ordered}
    assert verdicts["dotnet"]["status"] == expected_dotnet_status
    if expected_exit == 0:
        assert verdicts["dotnet"]["coverage_status"] == "passed"
    else:
        assert "coverage floors failed" in str(verdicts["dotnet"]["coverage_error"])
    for language_id in ("rust", "cpp", "julia", "python", "mojo", "shared_python_tooling"):
        assert verdicts[language_id]["status"] == "passed"
        assert verdicts[language_id]["coverage_status"] == refactoring.SUSPENDED
        assert verdicts[language_id]["coverage_collected"] is False


def test_should_retain_suspended_dotnet_preparation_when_another_unit_is_enforced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: Rust educational is enforced while dotnet is suspended after a healthy preflight build.
    policy = _policy(tmp_path, rust_educational=refactoring.ENFORCED)
    current = replace(_preparation(tmp_path), source=_SOURCE, coverage_policy=policy)
    current.attempt.mkdir(parents=True, exist_ok=True)
    ordered = (
        model.Language("dotnet", (_component("dotnet_educational"),)),
        model.Language("rust", (_component("rust_burn"),)),
    )
    monkeypatch.setattr(state, "select_passes", lambda *_args: ({}, {}))
    monkeypatch.setattr(session, "require_unchanged", lambda *_args: _RUNTIME)
    monkeypatch.setattr(coverage_gate, "load_coverage_decision", lambda *_args: {})
    monkeypatch.setattr(
        workflow,
        "_collect",
        lambda lang, _cur, _cmp: results.Collected(lang, tmp_path, True, None, (), _RUNTIME),
    )
    monkeypatch.setattr(
        results,
        "finish",
        lambda *_args: (
            {},
            {
                "dotnet": {
                    "status": "passed",
                    "coverage_status": refactoring.SUSPENDED,
                    "coverage_collected": False,
                },
                "rust": {"status": "passed", "coverage_status": "passed"},
            },
        ),
    )
    document: dict[str, object] = {"quick_globals": ({"status": "passed"},)}
    # When: Workflow cleanup disposes the owned .NET preflight round.
    status = workflow._execute(current, ordered, "base", None, document)
    # Then: Preparation is archived as suspended rather than quarantined or mislabeled retained.
    cleanup = cast(dict[str, object], document["owned_round_cleanup"])
    assert status == 0
    assert cleanup["status"] == "retained_successful_preparation"
    assert cleanup["coverage"] == refactoring.SUSPENDED
    assert coverage_failure.round_residue(tmp_path) == ()
    assert not (tmp_path / coverage_dotnet_build.BUILD_ROOT / "failed").exists()


def test_should_allow_partial_restoration_retention_when_mode_matches_and_refuse_changes(
    tmp_path: Path,
) -> None:
    # Given: Dotnet is enforced while rust remains suspended for refactoring.
    _policy(tmp_path, dotnet=refactoring.ENFORCED)
    dotnet = model.Language("dotnet", (_component("dotnet_educational"),))
    rust = model.Language("rust", (_component("rust_burn"),))
    # When: Retention checks matching covered/suspended passes and opposite stale passes.
    enforced_mode = state._ordinary_only(tmp_path, dotnet, {})
    suspended_mode = state._ordinary_only(
        tmp_path, rust, {"coverage_status": refactoring.SUSPENDED}
    )
    # Then: Matching passes remain eligible and any mode switch still requires a fresh pass.
    assert enforced_mode is False
    assert suspended_mode is True
    with pytest.raises(RegistryError, match="mode changed"):
        state._ordinary_only(tmp_path, dotnet, {"coverage_status": refactoring.SUSPENDED})
    with pytest.raises(RegistryError, match="mode changed"):
        state._ordinary_only(tmp_path, rust, {})


def test_should_enforce_all_units_in_release_mode_when_development_registry_suspends_seven(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A partial-restoration development registry suspending seven of eight units.
    _policy(tmp_path, dotnet=refactoring.ENFORCED)
    _release_setup(monkeypatch)
    monkeypatch.setattr(refactoring, "load", lambda _root: pytest.fail("release read dev policy"))

    def run_locked(
        _root: Path,
        *,
        observe: Callable[[Sequence[Mapping[str, object]]], None],
        preflight: Callable[[str], None],
        log_directory: Path,
        **_kwargs: object,
    ) -> int:
        del log_directory
        preflight("source_runtime_admitted")
        observe([{"id": "coverage_census", "observed_exit": 0}])
        return 0

    monkeypatch.setattr(coverage_execution, "_run_execute_locked", run_locked)
    # When: Full release verification executes on the same repository.
    output = tmp_path / "build/release"
    status = release.run(tmp_path, lambda _covered: True, output)
    # Then: Release ignores the development registry and runs full coverage enforcement.
    report = json.loads((output / "report.json").read_text())
    assert status == 0
    assert report["status"] == "passed"
    assert report["coverage"]["status"] == "passed"


def test_should_keep_enforced_tooling_rows_exact_when_only_tooling_is_restored(
    tmp_path: Path,
) -> None:
    # Given: Tooling and native components under two partial-restoration states.
    original = (
        _component("quality_tools"),
        _component("smoke_harness"),
        _component("dotnet_educational"),
    )
    tooling_enforced = _policy(tmp_path, shared_python_tooling=refactoring.ENFORCED)
    dotnet_only = _policy(tmp_path, dotnet=refactoring.ENFORCED)
    # When: Ordinary development rows are routed for each policy.
    exact = refactoring.ordinary_components(tmp_path, original, policy=tooling_enforced)
    suspended_tools = refactoring.ordinary_components(tmp_path, original, policy=dotnet_only)
    # Then: Restored tooling rows stay exact; suspended tooling keeps the refactoring test plugin.
    assert exact == original
    assert refactoring.TEST_PLUGIN in suspended_tools[0].gates["test"][0]
    assert refactoring.TEST_PLUGIN in suspended_tools[1].gates["test"][0]
    assert suspended_tools[2] == original[2]
