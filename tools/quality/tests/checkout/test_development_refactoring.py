"""Development mode is committed policy, not a release waiver or a coverage pass."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from kamerton_quality.checker_controls import checker_registry
from kamerton_quality.coverage_evidence import coverage_part_replay, coverage_raw_reuse
from kamerton_quality.coverage_execution import coverage_execution, coverage_failure
from kamerton_quality.development import development_runtime
from kamerton_quality.development.development_runtime import RuntimeIdentity
from kamerton_quality.gate_registry import QualityComponent, RegistryError, SourceBudgets
from kamerton_quality.language_verification import (
    capture,
    judgment,
    model,
    refactoring,
    results,
    session,
    state,
    workflow,
)

_RUNTIME = RuntimeIdentity("sha256:" + "1" * 64, {"python": "observed"}, "kernel", "driver")


def _policy(root: Path, **overrides: str) -> refactoring.Policy:
    path = root / refactoring.POLICY_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    values = dict.fromkeys(refactoring.UNITS, refactoring.SUSPENDED) | overrides
    path.write_text(
        json.dumps({"schema": "kamerton.development-verification/v1", "coverage": values})
    )
    return refactoring.load(root)


def _current(root: Path, policy: refactoring.Policy) -> session.Session:
    carrier = SimpleNamespace(root=root, journal_started=False)
    return session.Session(
        cast(coverage_execution._RunState, carrier),
        _RUNTIME,
        {},
        (),
        root,
        (),
        coverage_policy=policy,
    )


def _component(identifier: str) -> QualityComponent:
    return QualityComponent(
        identifier,
        "interpreted",
        Path(identifier),
        {"test": ((".venv/bin/python", "-m", "pytest", "tests"),), "lint": (("lint",),)},
        SourceBudgets(450, 80, 300, 10),
    )


def test_should_require_eleven_explicit_states_when_registry_is_loaded(tmp_path: Path) -> None:
    # Given: The reviewed all-suspended registry, independent of caller environment.
    policy = _policy(tmp_path)
    # When: Development mode reports the eleven units over seven existing collectors.
    document = policy.document()
    # Then: Every unit is suspended and release always enforces its separate full path.
    assert set(policy.units) == refactoring.UNITS
    assert policy.all_suspended
    assert document["release_coverage"] == "always_enforced"
    assert document["partial_restoration"] == (
        "enforced units run coverage with unchanged floors after the shared global "
        "preflight precondition; suspended units stay ordinary"
    )
    assert not policy.enabled("python")
    assert not policy.enabled("rust")


@pytest.mark.parametrize(
    "variant", [pytest.param("missing", id="missing"), pytest.param("unknown", id="unknown")]
)
def test_should_refuse_invalid_registry_when_a_state_is_missing_or_unknown(
    tmp_path: Path, variant: str
) -> None:
    # Given: A registry with an incomplete or unapproved state.
    _policy(tmp_path)
    path = tmp_path / refactoring.POLICY_PATH
    document = json.loads(path.read_text())
    if variant == "missing":
        del document["coverage"]["rust_educational"]
    else:
        document["coverage"]["rust_educational"] = "skip"
    path.write_text(json.dumps(document))
    # When: Build-owned policy is read.
    with pytest.raises(RegistryError, match="development coverage") as caught:
        refactoring.load(tmp_path)
    # Then: Neither an implicit state nor a caller-defined skip is accepted.
    assert str(caught.value).startswith("development coverage")


def test_should_refuse_mixed_pair_when_python_and_canonical_share_a_collector(
    tmp_path: Path,
) -> None:
    # Given: Only Python is marked enforced while canonical remains suspended.
    # When: The existing shared collector cannot honor the mixed states.
    with pytest.raises(RegistryError, match="share one collector") as caught:
        _policy(tmp_path, python=refactoring.ENFORCED)
    # Then: The registry refuses rather than collecting the unfinished canonical unit.
    assert str(caught.value).endswith("must restore together")


def test_should_change_only_tool_tests_when_build_routes_refactoring_rows(tmp_path: Path) -> None:
    # Given: Tool and engine ordinary commands, with committed suspension.
    policy = _policy(tmp_path)
    original = (
        _component("quality_tools"),
        _component("smoke_harness"),
        _component("python_jax"),
    )
    # When: Development routes its ordinary rows; strict release never calls this routing.
    routed = refactoring.ordinary_components(tmp_path, original, policy=policy)
    # Then: Only tooling pytest rows adapt during suspension; enforced and engine rows stay exact.
    assert routed[0].gates["test"][0] == (
        ".venv/bin/python",
        "-m",
        "pytest",
        *refactoring.QUALITY_PARALLEL_ARGS,
        "tests",
        "-p",
        refactoring.TEST_PLUGIN,
    )
    assert routed[0].gates["lint"] == original[0].gates["lint"]
    assert routed[1].gates["test"][0] == (
        *original[1].gates["test"][0],
        "-p",
        refactoring.TEST_PLUGIN,
    )
    assert routed[2] == original[2]
    enforced = refactoring.Policy(dict.fromkeys(refactoring.UNITS, refactoring.ENFORCED))
    assert refactoring.ordinary_components(tmp_path, original, policy=enforced) == original


def test_should_preserve_ordinary_controls_when_mixed_tool_modules_are_selected() -> None:
    # Given: Coverage-owned modules, a mixed module and an ordinary source test.
    # When: Build-owned selection classifies paths and cases.
    # Then: Coverage machinery is excluded while its ordinary neighbors remain selected.
    assert refactoring.suspended_tool_path(
        "tools/quality/tests/coverage_core/test_coverage_gate.py"
    )
    assert refactoring.suspended_tool_test(
        "tools/quality/tests/checker_controls/test_checker_registry.py",
        "test_should_fire_every_builtin_rule_when_direct_controls_execute[coverage]",
    )
    assert not refactoring.suspended_tool_test(
        "tools/quality/tests/checker_controls/test_checker_registry.py",
        "test_should_fire_every_builtin_rule_when_direct_controls_execute[ordinary]",
    )
    assert not refactoring.suspended_tool_path(
        "tools/quality/tests/source_organization/test_source_audit_julia.py"
    )
    assert not refactoring.suspended_tool_test("src/python/tests/test_coverage_math.py", "coverage")


def test_should_avoid_preparation_when_all_units_are_suspended(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A current admitted source/runtime carrier and no coverage roots or artifacts.
    current = _current(tmp_path, _policy(tmp_path))
    monkeypatch.setattr(session, "require_unchanged", lambda _current: _RUNTIME)
    monkeypatch.setattr(coverage_failure, "recover_round", lambda _root: pytest.fail("recovery"))
    # When: Development prepares an all-suspended run.
    observed = session.prepare(current)
    # Then: No coverage lifecycle begins and the report cannot be mistaken for coverage PASS.
    receipt = json.loads((tmp_path / "preflight.json").read_text())
    assert observed.coverage_failure is None
    assert receipt["commands"] == []
    assert receipt["coverage_collected"] is False
    assert receipt["coverage_status"] == refactoring.SUSPENDED


def test_should_admit_source_runtime_without_collector_setup_when_refactoring_is_committed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: Mandatory source/runtime identity is available and the registry suspends every unit.
    _policy(tmp_path)
    source = {"KAMERTON_SOURCE_COMMIT": "a" * 40, "KAMERTON_SOURCE_TREE": "b" * 40}
    monkeypatch.setattr(session, "validate_quality_registry", lambda *_args: ())
    monkeypatch.setattr(coverage_raw_reuse, "source_environment", lambda *_args: source)
    monkeypatch.setattr(development_runtime, "observe_runtime", lambda *_args: _RUNTIME)
    monkeypatch.setattr(
        coverage_execution,
        "_prepare_environment",
        lambda *_args, **_kwargs: pytest.fail("coverage environment"),
    )
    monkeypatch.setattr(
        coverage_part_replay,
        "require_part_policy",
        lambda *_args: pytest.fail("collector policy"),
    )
    # When: The real admission branch constructs an ordinary-only session.
    current = session.admit(tmp_path, tmp_path)
    # Then: Source/runtime remain exact, while collector preparation and commands are absent.
    assert current.source == source
    assert current.runtime == _RUNTIME
    assert current.commands == ()
    assert not current.state.journal_started


def test_should_prepare_collectors_when_only_one_unit_is_restored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: One unit restored independently while the remaining units stay suspended.
    policy = _policy(tmp_path, rust_educational=refactoring.ENFORCED)
    carrier = coverage_execution._RunState(
        tmp_path, coverage_execution.default_coverage_paths(tmp_path), {}, False
    )
    carrier.bound = ("sha256:" + "2" * 64, {})
    current = session.Session(carrier, _RUNTIME, {}, (), tmp_path, (), coverage_policy=policy)
    integrity = coverage_raw_reuse.CoveragePart("integrity", {}, {}, (), {}, {}, "", (), {})
    seen: list[str] = []
    monkeypatch.setattr(session, "require_unchanged", lambda _current: _RUNTIME)
    monkeypatch.setattr(coverage_failure, "recover_round", lambda _root: seen.append("recover"))
    monkeypatch.setattr(session, "_fresh_collection", lambda _current: seen.append("fresh"))
    monkeypatch.setattr(coverage_execution, "_bind_run_input", lambda _state: seen.append("bind"))
    monkeypatch.setattr(
        coverage_execution,
        "validate_execution_prerequisites",
        lambda *_args: seen.append("validate"),
    )
    monkeypatch.setattr(
        capture,
        "run_part",
        lambda _current, part_id, _directory: (
            (integrity, ()) if part_id == "integrity" else pytest.fail(f"unexpected part {part_id}")
        ),
    )
    # When: Development prepares the partial-restoration session.
    observed = session.prepare(current)
    # Then: Collector preflight runs cleanly instead of refusing partial restoration globally.
    assert observed.coverage_failure is None
    assert observed.integrity == integrity
    assert seen == ["recover", "fresh", "bind", "validate"]
    assert json.loads((tmp_path / "preflight.json").read_text())["failure"] is None


def test_should_run_only_ordinary_rows_when_a_suspended_language_is_collected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A suspended language with mandatory runtime/source admission already observed.
    current = _current(tmp_path, _policy(tmp_path))
    language = model.Language("rust", (_component("rust_burn"),))
    monkeypatch.setattr(session, "require_unchanged", lambda _current: _RUNTIME)
    monkeypatch.setattr(
        capture, "approved_tests", lambda *_args, **_kwargs: pytest.fail("coverage policy")
    )
    monkeypatch.setattr(capture, "run_part", lambda *_args, **_kwargs: pytest.fail("collector"))

    def ordinary(*args: object) -> tuple[bool, None]:
        cast(Path, args[3]).write_text("ordinary row\n")
        return True, None

    monkeypatch.setattr(capture, "run_ordinary", ordinary)
    # When: The same workflow dispatches the language.
    observed = workflow._collect(language, current, "comparison")
    # Then: Ordinary execution is genuine and no collector or covered-test lookup occurred.
    assert observed.ordinary_passed
    assert observed.part is None
    assert observed.errors == ()


def test_should_require_fresh_proof_when_registry_restores_a_suspended_pass(tmp_path: Path) -> None:
    # Given: An ordinary-only pass and a newly restored unit.
    _policy(tmp_path, rust_educational=refactoring.ENFORCED)
    language = model.Language("rust", (_component("rust_burn"),))
    # When: Retention compares the committed mode to the original producer's claim.
    with pytest.raises(RegistryError, match="fresh matching pass") as caught:
        state._ordinary_only(tmp_path, language, {"coverage_status": refactoring.SUSPENDED})
    # Then: No old ordinary PASS can be relabeled as covered success.
    assert "mode changed" in str(caught.value)


def test_should_report_plain_pass_when_suspended_ordinary_execution_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: An actual ordinary log, unavailable reuse versions and suspended collection.
    current = _current(tmp_path, _policy(tmp_path))
    language = model.Language("rust", (_component("rust_burn"),))
    log = tmp_path / "ordinary.jsonl"
    log.write_text("ordinary result\n")
    row = results.Collected(
        language, tmp_path, True, None, (), _RUNTIME, hashlib.sha256(log.read_bytes()).hexdigest()
    )
    monkeypatch.setattr(RuntimeIdentity, "reusable", lambda *_args: False)
    monkeypatch.setattr(judgment, "judge_language", lambda *_args, **_kwargs: pytest.fail("floor"))
    # When: The normal result finalizer sees successful ordinary work without a collector.
    verdict, retained = results.finish_one(row, {}, current, {})
    # Then: The ordinary PASS is explicit and cannot claim measured or retained coverage.
    assert verdict["status"] == "passed"
    assert verdict["coverage_status"] == refactoring.SUSPENDED
    assert verdict["coverage_collected"] is False
    assert retained is None


def test_should_refuse_maintenance_sweep_when_refactoring_suspends_its_clean_controls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A suspended registry and a sentinel before any mutation preparation can run.
    _policy(tmp_path)
    reached: list[Path] = []

    def strict_route(root: Path) -> None:
        reached.append(root)
        raise RuntimeError("strict route reached")

    monkeypatch.setattr(checker_registry, "_coverage_arguments", strict_route)
    # When: Explicit development refuses early; the standalone strict default ignores suspension.
    with pytest.raises(RegistryError, match="mutation sweep unavailable"):
        checker_registry.run_mutations(tmp_path, tmp_path / "output.json", True, development=True)
    assert reached == []
    with pytest.raises(RuntimeError, match="strict route reached"):
        checker_registry.run_mutations(tmp_path, tmp_path / "output.json", True)
    # Then: No mutation was run and strict maintenance was not silently weakened.
    assert reached == [tmp_path]
