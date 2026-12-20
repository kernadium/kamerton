"""Ordinary failure isolation never bypasses mandatory source/runtime admission."""

from __future__ import annotations

import hashlib
import subprocess
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from kamerton_quality import gate_registry
from kamerton_quality.architecture_edges import architecture_edges
from kamerton_quality.coverage_core import coverage_gate
from kamerton_quality.coverage_evidence import coverage_raw_reuse
from kamerton_quality.coverage_execution import coverage_execution, coverage_failure
from kamerton_quality.coverage_rust import coverage_rust_environment
from kamerton_quality.dependencies import dependency_inventory
from kamerton_quality.development.development_runtime import RuntimeIdentity
from kamerton_quality.language_verification import (
    capture,
    model,
    quick_checks,
    reporting,
    results,
    session,
    state,
    workflow,
)

from tools.quality.tests.language_verification.test_language_workflow import _component

_RUNTIME = RuntimeIdentity("sha256:" + "1" * 64, {"python": "fixture"}, "kernel", "driver")


def _current(tmp_path: Path) -> session.Session:
    native = cast(
        coverage_execution._RunState,
        SimpleNamespace(root=tmp_path, paths=object(), journal_started=False),
    )
    return session.Session(native, _RUNTIME, {}, (), tmp_path / "build/attempt", ())


def test_should_record_all_named_globals_when_format_fails_and_inventory_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: Independent global checks include an ordinary failure and a raised diagnostic.
    monkeypatch.setattr(quick_checks, "run_forwarded", lambda *_args, **_kwargs: 1)
    monkeypatch.setattr(gate_registry, "run_source_tree_checks", lambda *_args: True)
    monkeypatch.setattr(architecture_edges, "run_gate", lambda *_args: True)

    def fail(_root: Path) -> None:
        raise ValueError("inventory discrepancy")

    monkeypatch.setattr(dependency_inventory, "verify_dependency_inventory", fail)
    monkeypatch.setattr(dependency_inventory, "check_dependency_document", lambda *_args: None)
    monkeypatch.setattr(gate_registry, "run_registered_gates", lambda *_args, **_kwargs: True)
    # When: The once-only global runner executes its complete existing check census.
    rows = quick_checks.run(tmp_path, "base", ())
    # Then: Later checks still run and each failure keeps its exact check identity/cause.
    assert [row["check_id"] for row in rows] == [
        "format",
        "source",
        "architecture",
        "dependency_inventory",
        "dependency_document",
        "duplication",
    ]
    assert rows[0]["status"] == "failed" and rows[-1]["status"] == "passed"
    assert rows[3] == {
        "check_id": "dependency_inventory",
        "status": "failed",
        "error_type": "ValueError",
        "error": "inventory discrepancy",
    }


def test_should_run_every_language_when_an_ordinary_quick_global_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: Mandatory admission passes but an ordinary global has already failed.
    integrity = coverage_raw_reuse.CoveragePart("integrity", {}, {}, (), {}, {}, "", (), {})
    current = replace(_current(tmp_path), integrity=integrity)
    current.attempt.mkdir(parents=True)
    components = (_component("python_triton"), _component("mojo"))
    ordered = model.languages(components)
    global_row: dict[str, object] = {"check_id": "format", "status": "failed"}
    document: dict[str, object] = {"quick_globals": (global_row,)}
    seen: list[str] = []
    monkeypatch.setattr(state, "select_passes", lambda *_args: ({}, {}))
    monkeypatch.setattr(session, "require_unchanged", lambda *_args: _RUNTIME)
    monkeypatch.setattr(
        session, "finish_owned_round", lambda *_args, **_kwargs: {"status": "not_started"}
    )
    monkeypatch.setattr(coverage_gate, "load_coverage_decision", lambda *_args: {})

    def collect(
        language: model.Language, _current: session.Session, _comparison: str
    ) -> results.Collected:
        seen.append(language.language_id)
        return results.Collected(language, tmp_path, True, None, (), _RUNTIME)

    monkeypatch.setattr(workflow, "_collect", collect)
    monkeypatch.setattr(
        results,
        "finish",
        lambda *_args: ({}, {row.language_id: {"status": "passed"} for row in ordered}),
    )
    # When: The real orchestration reaches every selected language after the failed global.
    status = workflow._execute(current, ordered, "base", None, document)
    # Then: Independent language verdicts survive but the whole attempt remains failed.
    assert seen == ["python", "mojo"]
    assert status == 1
    assert document["status"] == "failed"
    assert document["integrity_part"] == state.part_document(integrity)


def test_should_run_ordinary_but_not_collectors_when_coverage_preflight_alone_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: Mandatory admission passed, then one named collector-specific preflight failed.
    current = replace(
        _current(tmp_path), coverage_failure={"step": "coverage_census", "error": "census failure"}
    )
    current.attempt.mkdir(parents=True)
    language = model.Language("python", (_component("python_triton"),))
    monkeypatch.setattr(session, "require_unchanged", lambda *_args: _RUNTIME)
    seen: list[str] = []

    def ordinary(
        _root: Path,
        _language: model.Language,
        _comparison: str,
        output: Path,
        _covered: object = None,
    ) -> tuple[bool, None]:
        output.write_text("{}\n")
        seen.append("ordinary")
        return True, None

    monkeypatch.setattr(capture, "run_ordinary", ordinary)
    monkeypatch.setattr(
        capture, "run_part", lambda *_args: pytest.fail("collection bypassed failed preflight")
    )
    # When: The independently admitted ordinary checks execute without a collector claim.
    row = workflow._collect(language, current, "base")
    # Then: Ordinary success is scoped; coverage is unavailable with its exact preflight blocker.
    verdict, entry = results.finish_one(
        row, {}, current, {"execution": {"test_reuse": {"approved_duplicate_commands": []}}}
    )
    assert seen == ["ordinary"] and row.ordinary_passed
    assert entry is None and verdict["coverage_status"] == "unavailable"
    assert verdict["blocked_by"] == current.coverage_failure


def test_should_name_collector_binding_failure_when_mandatory_admission_has_passed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: Source/runtime admission passed, then the actual coverage-input binding refuses.
    current = _current(tmp_path)
    current.attempt.mkdir(parents=True)
    current.state.observations = []
    monkeypatch.setattr(coverage_failure, "recover_round", lambda *_args: None)
    monkeypatch.setattr(session, "_fresh_collection", lambda *_args: None)
    monkeypatch.setattr(session, "require_unchanged", lambda *_args: _RUNTIME)

    def refuse(_state: coverage_execution._RunState) -> None:
        raise ValueError("source census unavailable")

    monkeypatch.setattr(coverage_execution, "_bind_run_input", refuse)
    # When: The collection-specific preflight records its precise first failed step.
    prepared = session.prepare(current)
    # Then: Collection becomes unavailable without relabeling this as source/runtime admission.
    assert prepared.coverage_failure == {
        "step": "coverage_input_binding",
        "error_type": "ValueError",
        "error": "source census unavailable",
    }
    assert (
        gate_registry.load_json_object(current.attempt / "preflight.json")["failure"]
        == prepared.coverage_failure
    )


def test_should_make_all_languages_unavailable_when_source_runtime_admission_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A source/runtime admission failure cannot be treated as an ordinary test failure.
    components = (_component("python_triton"), _component("mojo"))
    monkeypatch.setattr(gate_registry, "validate_quality_registry", lambda *_args: components)
    monkeypatch.setattr(
        quick_checks, "run", lambda *_args: pytest.fail("global children bypassed admission")
    )

    def fail(*_args: object) -> session.Session:
        raise session.AdmissionError("source identity changed")

    monkeypatch.setattr(session, "admit", fail)
    monkeypatch.setattr(
        capture, "run_ordinary", lambda *_args: pytest.fail("ordinary bypassed admission")
    )
    # When: The real entrypoint stops before dispatching any unsafe child.
    output = tmp_path / "build/attempt"
    status = workflow.run(tmp_path, "base", None, output)
    # Then: Every language is named unavailable and no successful check is fabricated.
    report = gate_registry.load_json_object(output / "report.json")
    assert status == 1
    assert {
        row["status"] for row in cast(dict[str, Mapping[str, str]], report["languages"]).values()
    } == {"unavailable"}


def test_should_record_language_failure_when_native_gate_input_setup_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A rejected ambient native override occurs before any ordinary command launches.
    language = model.Language("rust", (_component("rust_burn"),))

    def fail(*_args: object, **_kwargs: object) -> dict[str, str]:
        raise ValueError("ambient burn_ override refused")

    monkeypatch.setattr(coverage_rust_environment, "registered_gate_inputs", fail)
    # When: The ordinary language runner owns setup and its output record in the same guard.
    log = tmp_path / "ordinary.jsonl"
    passed, error = capture.run_ordinary(tmp_path, language, "base", log)
    # Then: The failure is local, with a real empty log rather than an attempt-wide exception.
    assert not passed and error == "ValueError: ambient burn_ override refused"
    assert log.is_file() and log.read_bytes() == b""


def test_should_keep_later_verdict_when_one_language_log_fails_final_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A first language log changed after execution; the second is still byte-identical.
    current = _current(tmp_path)
    components = (_component("python_triton"), _component("mojo"))
    ordered = model.languages(components)
    rows: list[results.Collected] = []
    for language in ordered:
        directory = tmp_path / language.language_id
        directory.mkdir()
        log = directory / "ordinary.jsonl"
        log.write_text("{}\n")
        digest = hashlib.sha256(log.read_bytes()).hexdigest()
        rows.append(results.Collected(language, directory, True, None, (), _RUNTIME, digest))
    (rows[0].directory / "ordinary.jsonl").write_text("changed\n")
    monkeypatch.setattr(gate_registry, "validate_quality_registry", lambda *_args: components)
    monkeypatch.setattr(results, "judged_parts", lambda *_args, **_kwargs: ())
    monkeypatch.setattr(reporting, "pass_entry", lambda *_args: {"status": "passed"})
    # When: Finalization validates each language independently rather than aborting the loop.
    passes, verdicts = results.finish(
        tuple(rows), {}, current, {"execution": {"test_reuse": {"approved_duplicate_commands": []}}}
    )
    # Then: The tampered log fails locally while the independent later language remains passed.
    assert verdicts["python"]["status"] == "failed"
    assert "log changed" in str(verdicts["python"]["coverage_error"])
    assert verdicts["mojo"]["status"] == "passed" and set(passes) == {"mojo"}


@pytest.mark.parametrize(
    "error",
    (
        pytest.param(AttributeError("malformed observation"), id="malformed-observation-object"),
        pytest.param(subprocess.TimeoutExpired("git", 30), id="bounded-git-observation-timeout"),
        pytest.param(RuntimeError("unexpected observation failure"), id="unexpected-runtime-error"),
        pytest.param(IndexError("malformed observation index"), id="unexpected-index-error"),
    ),
)
def test_should_select_fresh_language_when_its_observation_reader_cannot_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    # Given: An observation-reader failure is distinct from source/input eligibility controls.
    language = model.Language("python", (_component("python_triton"),))

    def fail(*_args: object) -> None:
        raise error

    monkeypatch.setattr(state, "validate_pass", fail)
    # When: Per-language selection handles the reader failure without losing the attempt.
    kept, refusals = state.select_passes(tmp_path, (language,), {}, _RUNTIME)
    # Then: It selects fresh verification and preserves the actual reader refusal.
    assert kept == {} and refusals == {"python": str(error)}
