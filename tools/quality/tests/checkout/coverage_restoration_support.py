"""Shared stubbed partial-workflow execution fixture for checkout coverage restoration tests."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from kamerton_quality import gate_registry
from kamerton_quality.coverage_core import coverage_gate
from kamerton_quality.coverage_evidence import coverage_raw_reuse, coverage_scope
from kamerton_quality.coverage_execution import coverage_execution
from kamerton_quality.development.development_runtime import RuntimeIdentity
from kamerton_quality.language_verification import (
    capture,
    model,
    refactoring,
    results,
    session,
    state,
    workflow,
)

from tools.quality.tests.checkout.test_development_refactoring import _RUNTIME


@dataclass(frozen=True, slots=True)
class PartialWorkflowInputs:
    """Fixture inputs for one stubbed partial-restoration language workflow run."""

    policy: refactoring.Policy
    ordered: tuple[model.Language, ...]
    part: coverage_raw_reuse.CoveragePart
    decision: Mapping[str, object]
    source_env: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class PartialWorkflowRun:
    """Observed outcome and collector calls from one stubbed partial-workflow run."""

    exit_code: int
    document: dict[str, object]
    ordinary_seen: tuple[str, ...]
    collectors_seen: tuple[str, ...]
    rust_engine_scopes: tuple[frozenset[str] | None, ...]


def execute_stubbed_partial_workflow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    inputs: PartialWorkflowInputs,
) -> PartialWorkflowRun:
    """Wire the common workflow stubs and execute one partial-restoration language pass."""
    attempt = tmp_path / "build/attempt"
    attempt.mkdir(parents=True)
    carrier = cast(
        coverage_execution._RunState,
        SimpleNamespace(
            root=tmp_path,
            paths=coverage_execution.default_coverage_paths(tmp_path),
            journal_started=False,
        ),
    )
    current = session.Session(
        carrier,
        _RUNTIME,
        inputs.source_env,
        (),
        attempt,
        (),
        coverage_policy=inputs.policy,
    )
    ordinary_seen: list[str] = []
    collectors_seen: list[str] = []
    rust_engine_scopes: list[frozenset[str] | None] = []

    def run_ordinary(
        _root: Path,
        language: model.Language,
        _comparison: str,
        output: Path,
        _covered: object = None,
    ) -> tuple[bool, None]:
        ordinary_seen.append(language.language_id)
        output.write_text('{"component_id":"ok"}\n')
        return True, None

    def run_part(
        _inputs: capture.PartRunInputs,
        part_id: str,
        _directory: Path,
        *,
        fail_fast: bool = False,
        scope: coverage_scope.CoverageScope = coverage_scope.FULL_COVERAGE_SCOPE,
    ) -> tuple[coverage_raw_reuse.CoveragePart, tuple[str, ...]]:
        del fail_fast
        collectors_seen.append(part_id)
        rust_engine_scopes.append(scope.rust_engines)
        return inputs.part, ()

    monkeypatch.setattr(state, "select_passes", lambda *_args: ({}, {}))
    monkeypatch.setattr(session, "require_unchanged", lambda *_args: _RUNTIME)
    monkeypatch.setattr(capture, "approved_tests", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(capture, "run_ordinary", run_ordinary)
    monkeypatch.setattr(capture, "run_part", run_part)
    monkeypatch.setattr(coverage_gate, "load_coverage_decision", lambda *_args: inputs.decision)
    monkeypatch.setattr(results, "_validate_observed_part", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        gate_registry,
        "validate_quality_registry",
        lambda *_args: tuple(comp for row in inputs.ordered for comp in row.components),
    )
    monkeypatch.setattr(RuntimeIdentity, "reusable", lambda *_args: False)
    document: dict[str, object] = {"quick_globals": ({"status": "passed"},)}
    exit_code = workflow._execute(current, inputs.ordered, "base", None, document)
    return PartialWorkflowRun(
        exit_code=exit_code,
        document=document,
        ordinary_seen=tuple(ordinary_seen),
        collectors_seen=tuple(collectors_seen),
        rust_engine_scopes=tuple(rust_engine_scopes),
    )
