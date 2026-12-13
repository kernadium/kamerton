"""Quick-global children belong to an identity admitted before, not after, their execution."""

from __future__ import annotations

from pathlib import Path

import pytest
from kamerton_quality import gate_registry
from kamerton_quality.language_verification import quick_checks, session, workflow

from tools.quality.tests.language_verification.test_failure_isolation import _RUNTIME, _current
from tools.quality.tests.language_verification.test_language_workflow import _component


@pytest.mark.parametrize(
    ("global_status", "fail_fast"),
    (
        pytest.param("passed", False, id="passed"),
        pytest.param("failed", True, id="failed-fail-fast"),
    ),
)
def test_should_bind_identity_before_globals_when_development_execution_begins(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    global_status: str,
    fail_fast: bool,
) -> None:
    # Given: Admission, globals and collector preflight are independent observed stage seams.
    current = _current(tmp_path)
    seen: list[str] = []
    monkeypatch.setattr(
        gate_registry, "validate_quality_registry", lambda *_args: (_component("mojo"),)
    )

    def admit(*_args: object) -> session.Session:
        seen.append("admit")
        return current

    def globals_(*_args: object, **_kwargs: object) -> tuple[dict[str, object], ...]:
        seen.append("globals")
        return ({"check_id": "format", "status": global_status},)

    def unchanged(*_args: object) -> object:
        seen.append("unchanged")
        return _RUNTIME

    def prepare(value: session.Session) -> session.Session:
        seen.append("preflight")
        return value

    monkeypatch.setattr(session, "admit", admit)
    monkeypatch.setattr(quick_checks, "run", globals_)
    monkeypatch.setattr(session, "require_unchanged", unchanged)
    monkeypatch.setattr(session, "prepare", prepare)
    monkeypatch.setattr(workflow, "_execute", lambda *_args: 0)
    # When: The real entrypoint crosses the global-child boundary.
    result = workflow.run(tmp_path, "base", None, current.attempt, fail_fast=fail_fast)
    # Then: Source identity was captured first and verified again before collector preparation.
    if global_status == "failed" and fail_fast:
        assert result == 1 and seen == ["admit", "globals", "unchanged"]
    else:
        assert result == 0 and seen == ["admit", "globals", "unchanged", "preflight"]


def test_should_refuse_later_work_when_source_changes_during_global_children(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A global child changes the source/context captured by initial admission.
    current = _current(tmp_path)
    monkeypatch.setattr(
        gate_registry, "validate_quality_registry", lambda *_args: (_component("mojo"),)
    )
    monkeypatch.setattr(session, "admit", lambda *_args: current)
    seen: list[str] = []

    def globals_(*_args: object, **_kwargs: object) -> tuple[dict[str, str], ...]:
        seen.append("globals")
        return ({"check_id": "format", "status": "passed"},)

    def changed(*_args: object) -> object:
        raise session.AdmissionError("source changed during globals")

    monkeypatch.setattr(quick_checks, "run", globals_)
    monkeypatch.setattr(session, "require_unchanged", changed)
    monkeypatch.setattr(
        session, "prepare", lambda *_args: pytest.fail("unsafe source reached preflight")
    )
    # When: The real post-global identity guard runs before any language/preflight child.
    result = workflow.run(tmp_path, "base", None, current.attempt)
    report = gate_registry.load_json_object(current.attempt / "report.json")
    # Then: Prior diagnostic results survive but cannot qualify the changed source.
    assert result == 1 and seen == ["globals"]
    assert "source changed during globals" in str(report["admission_failure"])
    assert report["quick_globals"] == [{"check_id": "format", "status": "passed"}]
