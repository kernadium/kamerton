"""Small authored current-policy fixtures, independent from live measurement results."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import pytest
from kamerton_quality.coverage_core.coverage_gate import canonical_json_bytes
from kamerton_quality.coverage_evidence import coverage_observations
from kamerton_quality.coverage_execution import (
    coverage_execution,
    coverage_failure,
)
from kamerton_quality.coverage_execution import (
    coverage_python_core_policy as policy,
)

SUITE = "python_coverage_run"
ARGV = ["python", "-m", "coverage", "run"]
CANONICAL_FLOOR = 9834
FIXTURE = Path(__file__).parents[1] / "fixtures/coverage/python-core-policy.json"


def decision() -> dict[str, Any]:
    """Only consumer-relevant policy, with its own fixed floors and no live bootstrap pin."""
    return cast(dict[str, Any], json.loads(FIXTURE.read_bytes()))


def install_decision(root: Path) -> None:
    path = root / "spec/decisions/COV-001.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_json_bytes(decision()))
    registry = root / "spec/quality-gates.json"
    if not registry.exists():
        registry.write_bytes(canonical_json_bytes({"shared_component_minimums": {}}))


def selected_core_record(root: Path) -> dict[str, object]:
    """Use the actual selector with authored current policy, without fabricated run history."""
    install_decision(root)
    record = dict(policy.select_core(root, SUITE))
    record.update(actual_core=record["expected_core"], status="passed")
    return record


def stage_aborted_raw_round(
    monkeypatch: pytest.MonkeyPatch,
    state: coverage_execution._RunState,
    commands: Sequence[dict[str, object]],
    raw_relative: str,
    *,
    attempt_digest: str,
) -> Path:
    """Install a controlled KeyboardInterrupt abort immediately after creating a raw output."""
    tmp_path = state.root
    install_decision(tmp_path)
    monkeypatch.setattr(
        coverage_observations,
        "current_reuse_context",
        lambda _root, **_kwargs: {
            key: "a" * (40 if key.startswith("source_") else 64)
            for key in coverage_observations._REUSE_CONTEXT_FIELDS
        },
    )
    attempt = tmp_path / "build/coverage/dotnet/failed" / attempt_digest / "attempt-00000000"
    attempt.mkdir(parents=True)
    monkeypatch.setattr(coverage_failure, "recover_round", lambda _root: None)
    monkeypatch.setattr(coverage_execution, "_prepare_run", lambda _root: (state, tuple(commands)))
    monkeypatch.setattr(coverage_execution, "_initialize_dotnet_round", lambda *_args: None)
    monkeypatch.setattr(coverage_failure, "quarantine_round", lambda *_args: attempt)

    def abort_after_raw(*_args: object, **_kwargs: object) -> tuple[tuple[str, ...], int]:
        target = tmp_path / raw_relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"created by the aborted round")
        raise KeyboardInterrupt

    monkeypatch.setattr(coverage_execution, "_launch_command", abort_after_raw)
    return attempt
