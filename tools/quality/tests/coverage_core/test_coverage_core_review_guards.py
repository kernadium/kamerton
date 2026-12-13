"""Review controls at real exception, marker, current-policy and coordinator seams."""

from __future__ import annotations

import json
import os
import runpy
import subprocess
import sys
import threading
import time
from collections.abc import Mapping
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import pytest
from kamerton_quality.coverage_core.coverage_gate import CoverageError, canonical_json_bytes
from kamerton_quality.coverage_core.coverage_guarantees import (
    CoverageGuaranteeError,
    verify_coverage_guarantees,
)
from kamerton_quality.coverage_evidence import coverage_evidence as evidence
from kamerton_quality.coverage_evidence import coverage_parts_annex
from kamerton_quality.coverage_evidence.coverage_observations import SupplementalExecutionEvidence
from kamerton_quality.coverage_execution import coverage_execution_commands as commands
from kamerton_quality.coverage_execution import coverage_execution_dependencies as dependencies
from kamerton_quality.coverage_execution import coverage_execution_parallel as parallel
from kamerton_quality.coverage_execution import coverage_python_core as core
from kamerton_quality.coverage_execution import coverage_python_core_policy as policy

from tools.quality.tests.coverage_core.coverage_core_test_support import (
    FIXTURE as PYTHON_CORE_POLICY_FIXTURE,
)
from tools.quality.tests.coverage_core.coverage_core_test_support import (
    install_decision as _decision,
)
from tools.quality.tests.coverage_core.coverage_core_test_support import selected_core_record

ROOT = Path(__file__).resolve().parents[4]
SUITE = "python_coverage_run"
PREFIX = "canonical-reference/src/kamerton_canonical"


def test_should_fail_core_mismatch_when_real_system_exit_zero_crosses_the_cli(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: pytest's real zero-exit exception after its active collector drifts.
    actual_core = ["SysMonitor"]

    def cli(_module: str, **_kwargs: object) -> None:
        actual_core[0] = "CTracer"
        raise SystemExit(0)

    monkeypatch.setattr(
        core, "select_core", lambda *_args: {"command_id": SUITE, "expected_core": "SysMonitor"}
    )
    collector = SimpleNamespace(sys_info=lambda: [("core", actual_core[0])])
    monkeypatch.setattr(core, "Coverage", SimpleNamespace(current=lambda: collector))
    monkeypatch.setattr(runpy, "run_module", cli)
    # When: the actual module front door encounters that otherwise-passing suite termination.
    result = core.main([SUITE, "-m", "pytest"])
    stderr = capsys.readouterr().err
    record, _remaining = core.observation(stderr.encode(), SUITE)
    # Then: it fails at the source instead of leaking SystemExit0 past the mismatch guard.
    assert result == 1
    assert record["status"] == "failed" and record["actual_core"] == "CTracer"
    assert "actually used CTracer" in stderr


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(b"", id="missing"),
        pytest.param((core.MARKER + "{}\n").encode() * 2, id="duplicate"),
        pytest.param((core.MARKER + "{not-json}\n").encode(), id="malformed-json"),
        pytest.param(
            (core.MARKER + '{"command_id":"a","command_id":"b"}\n').encode(),
            id="duplicate-json-key",
        ),
    ],
)
def test_should_keep_real_stderr_when_attestation_is_rejected(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    payload: bytes,
) -> None:
    # Given: a real failure explanation followed by an absent or malformed marker.
    state = commands._RunState(tmp_path, commands.default_coverage_paths(tmp_path), {}, False)
    # When: the coordinator consumes stderr before retaining the core observation.
    with pytest.raises(CoverageError, match="COV001_PYTHON_CORE"):
        commands._observe_child_stderr(state, SUITE, True, b"real child explanation\n" + payload)
    # Then: the original cause is visible even though no record can be accepted.
    assert "real child explanation" in capsys.readouterr().err
    assert SUITE not in state.python_core_observations


_STREAMING_CHILD = """
import os, sys, time
from pathlib import Path
os.write(1, b"suite output\\n")
os.write(2, b"streamed before exit\\n" + sys.argv[1].encode())
deadline = time.monotonic() + 10
while not Path(sys.argv[2]).exists() and time.monotonic() < deadline:
    time.sleep(0.01)
"""


def test_should_stream_suite_stderr_when_the_child_has_not_yet_exited(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    # Given: a real suite child that reports, then waits until the test has seen its report.
    marker = (core.MARKER + json.dumps({"command_id": SUITE}) + "\n").encode()
    release = tmp_path / "release"
    argv = (sys.executable, "-c", _STREAMING_CHILD, marker.decode(), str(release))
    results: list[subprocess.CompletedProcess[bytes]] = []
    worker = threading.Thread(
        target=lambda: results.append(
            core.run_child(argv, tmp_path, dict(os.environ), log_stem=tmp_path / "suite")
        )
    )
    # When: the real streaming adapter drains the child while it is still running.
    worker.start()
    seen, deadline = "", time.monotonic() + 10
    while "streamed before exit" not in seen and time.monotonic() < deadline:
        seen += capfd.readouterr().err
        time.sleep(0.01)
    release.touch()
    worker.join(10)
    # Then: diagnostics arrived before exit, and only the bounded marker stayed for the coordinator.
    assert "streamed before exit" in seen and core.MARKER not in seen
    assert results[0].returncode == 0 and results[0].stderr == marker
    assert (tmp_path / "suite.stderr.log").read_bytes() == b"streamed before exit\n"
    assert (tmp_path / "suite.stdout.log").read_bytes() == b"suite output\n"


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param("floor", id="unsupported-floor-claim"),
        pytest.param("source", id="foreign-source"),
        pytest.param("loss", id="unsupported-loss-claim"),
        pytest.param("missing", id="false-no-margin"),
        pytest.param("covered", id="forged-covered-count"),
        pytest.param("total", id="forged-total-count"),
        pytest.param("digest", id="forged-raw-digest"),
    ],
)
def test_should_bind_record_to_real_policy_when_core_proof_is_validated(
    tmp_path: Path,
    fault: str,
) -> None:
    # Given: current SysMonitor selection bound to the real policy and source, not a floor.
    record = selected_core_record(tmp_path)
    original = record.copy()
    core.validate_record(original, SUITE, root=tmp_path)
    if fault == "floor":
        record["minimum_basis_points"] = 8000
    elif fault == "source":
        record["source_root"] = "src/foreign"
    elif fault == "loss":
        record["placeholder_branch_loss"] = 5
    elif fault == "missing":
        record["reason"] = "no_retained_suite_margin"
    elif fault == "digest":
        record["retained_report_sha256"] = "0" * 64
    else:
        record["covered_units" if fault == "covered" else "total_units"] = (
            9910 if fault == "covered" else 9990
        )
    # When: root-bound validation re-derives the current source and closed collector selection.
    # Then: old margin claims cannot replace or join the fresh-only selection.
    assert original["source_root"] == PREFIX
    assert original["source_root"] == policy.suite_spec(tmp_path, SUITE)
    assert "minimum_basis_points" not in original
    assert original["expected_core"] == "SysMonitor"
    assert original["reason"] == "required_sysmonitor_fresh_floor"
    assert "retained_report" not in original
    assert (
        not {"placeholder_branch_loss", "covered_units", "total_units", "retained_report_sha256"}
        & original.keys()
    )
    with pytest.raises(CoverageError, match="COV001_PYTHON_CORE"):
        core.validate_record(record, SUITE, root=tmp_path)


def test_should_retain_core_record_when_parallel_completion_publishes_the_command(
    tmp_path: Path,
) -> None:
    # Given: one completed command carrying its actual core record in coordinator-owned state.
    argv = ("python", "-m", "coverage", "run")
    command = {"id": SUITE, "argv": list(argv), "expected_exit": 0}
    state = commands._RunState(tmp_path, commands.default_coverage_paths(tmp_path), {}, False)
    state.python_core_observations[SUITE] = {"recorded": True}
    collection = parallel._Collection(
        state,
        [command],
        lambda *_args: None,
        lambda *_args: (argv, 0),
        lambda *_args: None,
        lambda *_args: None,
    )
    future: Future[parallel.LaunchResult] = Future()
    future.set_result((argv, 0))
    # When: the actual parallel completion seam publishes the ordered command observation.
    collection.complete(future, 0)
    # Then: the core record is copied unchanged, and deleting it cannot pass receipt validation.
    assert state.observations[0]["python_coverage_core"] == {"recorded": True}
    stripped = {
        key: value for key, value in state.observations[0].items() if key != "python_coverage_core"
    }
    with pytest.raises(CoverageError, match="Python core record"):
        core.validate_command_observation(stripped, command, True, tmp_path)


def test_should_require_root_bound_core_proof_when_retention_builds_supplemental_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: the real selected policy and a minimal retention request.
    _decision(tmp_path)
    request = evidence.RetentionRequest(
        tmp_path,
        tmp_path / "raw",
        tmp_path / "output",
        "a" * 64,
        {},
        (),
        (),
        tmp_path / "check",
        tmp_path / "mutation",
        tmp_path / "execution",
    )
    seen: list[SupplementalExecutionEvidence] = []

    def capture(
        _path: Path,
        _identity: str,
        _commands: object,
        _raw: bytes,
        supplemental: SupplementalExecutionEvidence,
    ) -> tuple[Mapping[str, object], tuple[Mapping[str, object], ...]]:
        seen.append(supplemental)
        return {}, ()

    monkeypatch.setattr(evidence, "load_execution_observations", capture)
    # When: the real evidence-retention seam constructs its reader input.
    evidence._execution_evidence(request, (), b"", (None, None), evidence.RetainedExtras())
    # Then: the downstream validator is explicitly bound to the current root and policy.
    assert len(seen) == 1
    assert seen[0].python_core_required is True
    assert seen[0].repository_root == tmp_path


@pytest.mark.parametrize(
    "field",
    [
        pytest.param("actual_core_required", id="actual-core-required"),
        pytest.param("default_core", id="default-core"),
    ],
)
def test_should_refuse_relaxed_attestation_when_coverage_guarantees_are_checked(field: str) -> None:
    # Given: the selected decision with one attestation guarantee relaxed.
    decision = json.loads((ROOT / "spec/decisions/COV-001.json").read_bytes())
    decision["execution"]["python_coverage_core"][field] = False
    # When: the guarantee reader checks the changed actual-core requirement.
    # Then: the coverage guarantee checker refuses the relaxed attestation guarantee.
    with pytest.raises(CoverageGuaranteeError):
        verify_coverage_guarantees(decision)


def test_should_refuse_unbound_suite_when_a_future_registered_python_run_is_wrapped() -> None:
    # Given: a future coverage run with no source-floor mapping yet installed.
    # When: the launch dispatcher receives the unmapped coverage command.
    # Then: the dispatcher refuses the unbound suite instead of executing it unattested.
    with pytest.raises(CoverageError, match="source-floor binding"):
        core.wrapped_argv(ROOT, "future_python_coverage_run", ("python", "-m", "coverage", "run"))


def test_should_refuse_a_predecessor_when_only_a_standalone_annex_is_available(
    tmp_path: Path,
) -> None:
    # Given: a predecessor decision and standalone annex bytes, not current folded policy.
    _decision(tmp_path)
    path = tmp_path / "spec/decisions/COV-001.json"
    document = json.loads(path.read_bytes())
    document["revision"] = 40
    path.write_bytes(canonical_json_bytes(document))
    (tmp_path / "spec/coverage-parts-annex.json").write_text(
        "not selected runtime JSON", encoding="utf-8"
    )
    # When: current coverage requests its selected folded declaration.
    # Then: the standalone annex cannot authorize a predecessor fallback.
    with pytest.raises(ValueError, match="Current coverage policy is missing"):
        coverage_parts_annex.load_parts_annex(tmp_path)


@pytest.mark.parametrize(
    "revision",
    [
        pytest.param(None, id="missing"),
        pytest.param(True, id="boolean"),
        pytest.param("41", id="string"),
        pytest.param(0, id="zero"),
    ],
)
def test_should_refuse_bad_revision_when_folded_policy_is_loaded(
    tmp_path: Path, revision: object
) -> None:
    # Given: an isolated selected decision with an invalid revision, not a live-policy dependency.
    _decision(tmp_path)
    path = tmp_path / "spec/decisions/COV-001.json"
    value = json.loads(path.read_bytes())
    value["revision"] = revision
    path.write_bytes(canonical_json_bytes(value))
    # When: the folded-policy reader examines the malformed revision.
    # Then: invalid revisions cannot choose a fallback annex or bypass the folded policy.
    with pytest.raises(ValueError, match="revision is invalid"):
        coverage_parts_annex.load_parts_annex(tmp_path)


@pytest.mark.parametrize(
    "route",
    [pytest.param("wrapper", id="launch-wrapper"), pytest.param("part", id="part-replay")],
)
def test_should_refuse_registered_suite_when_coverage_instrumentation_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    # Given: a registered suite accidentally changed to an ordinary unattested pytest command.
    _decision(tmp_path)
    argv = ["python", "-m", "pytest"]
    monkeypatch.setattr(
        dependencies,
        "registered_part_commands",
        lambda *_args, **_kwargs: ({"id": SUITE, "argv": argv, "expected_exit": 0},),
    )
    # When: each production launch or part-admission boundary receives the noncoverage argv.
    # Then: wrapping must refuse instead of silently launching that registered suite.
    with pytest.raises(ValueError, match="invocation differs"):
        if route == "wrapper":
            core.wrapped_argv(tmp_path, SUITE, tuple(argv))
        else:
            dependencies.require_part_commands(
                tmp_path, "python", [{"id": SUITE, "argv": argv, "observed_exit": 0}]
            )


def _project_fixture_shape(template: object, source: object) -> object:
    if isinstance(template, dict):
        assert isinstance(source, dict)
        return {key: _project_fixture_shape(template[key], source[key]) for key in template}
    return source


def test_should_match_live_cov001_fields_when_python_core_policy_fixture_is_checked() -> None:
    # Given: the canonical python-core-policy fixture and the live COV-001 decision document.
    raw_fixture = PYTHON_CORE_POLICY_FIXTURE.read_bytes()
    fixture = json.loads(raw_fixture)
    live = json.loads((ROOT / "spec/decisions/COV-001.json").read_bytes())
    # When: every key present in the fixture is projected from live COV-001.json.
    expected = _project_fixture_shape(fixture, live)
    # Then: every retained policy field matches live COV-001 byte-for-byte in canonical JSON.
    assert fixture == expected
    assert raw_fixture == canonical_json_bytes(expected)
