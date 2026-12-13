"""Ordinary JAX owners and report codecs behind session callbacks; CPU standing only."""

import json
from pathlib import Path
from unittest.mock import Mock

import jax
import pytest
import rfc8785
from kamerton_canonical.runner.protocol.request_records import ParsedRequest, parse_request
from kamerton_python_shared.runner.session_wire import SessionError, SessionOpen
from kamerton_python_test_support.session_sync_control import (
    HeldSyncGate,
    run_held_session_control,
)

from kamerton_jax._internal import optimizer_step_adapter
from kamerton_jax.runner import ordinary_session
from kamerton_jax.runner._ordinary_admission import OrdinaryAdmission
from kamerton_jax.runner._ordinary_publication import OrdinaryPublication
from kamerton_jax.runner.graph.forward_sequence_execution import execute_forward_sequence
from kamerton_jax.runner.graph.ordinary_forward import _prediction_payloads
from kamerton_jax.runner.training import ordinary_training
from kamerton_jax.runner.training._training_inputs import (
    admit_training,
    authenticate_training_inputs,
)
from kamerton_jax.runner.training.ordinary_training import _execute_training
from runner.graph.test_current_ordinary_graph import _standing
from runner.graph.test_prepared_forward_sequence import admitted_forward
from runner.training.test_current_ordinary_training import (
    TrainingSettings,
    _initial,
    _training_document,
)

__all__ = ["admitted_forward"]

_NONCE = "0123456789abcdef0123456789abcdef"


def test_should_publish_the_same_forward_bytes_when_session_ranges_complete(
    admitted_forward: tuple[ParsedRequest, OrdinaryAdmission, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: The existing finite BF16 CPU fixture and independently checked source callback seam.
    request, admission, directory = admitted_forward
    monkeypatch.setattr(ordinary_session, "_source", lambda _directory: {"test_source": "fixed"})
    expected = execute_forward_sequence(request, admission, directory)
    report_path = directory / "graph-outputs/report.json"
    prepared = ordinary_session._prepare(
        "forward", SessionOpen(request.canonical_json, _NONCE, 5), directory, report_path
    )
    # When: The same ordinary native owner completes two unequal session ranges.
    try:
        prepared.run(2)
        prepared.run(3)
        assert not report_path.exists()
        reference = prepared.finish()
    finally:
        prepared.close()
    # Then: Native output bytes and actual report identity survive the shared adapter boundary.
    report = json.loads(report_path.read_bytes())
    output = next(item for item in report["outputs"] if item["name"] == "output")
    assert (directory / output["path"]).read_bytes() == _prediction_payloads(
        admission.configuration, expected, None
    )["output"]
    assert report["status"] == "success" and prepared.completed_work == 5
    assert reference["path"] == "graph-outputs/report.json"


@pytest.mark.parametrize(
    "source_changes",
    (
        pytest.param(False, id="unchanged-source"),
        pytest.param(True, id="changed-source"),
    ),
)
def test_should_publish_the_same_training_state_when_session_ranges_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source_changes: bool
) -> None:
    # Given: Existing ordinary BF16 train inputs with explicit CPU standing, not GPU acceptance.
    _standing(monkeypatch)
    document = _training_document(
        tmp_path,
        _initial(tmp_path, "adamw32"),
        verb="train",
        settings=TrainingSettings(compute="bf16", steps=3),
    )
    monkeypatch.setattr(ordinary_session, "_source", lambda _directory: {"test_source": "fixed"})
    request = parse_request(rfc8785.dumps(document))
    report_path = tmp_path / "trained/report.json"
    publication = OrdinaryPublication(request.output_directory, tmp_path, report_path)
    admission = admit_training(request, tmp_path, publication)
    inputs = authenticate_training_inputs(request, admission, tmp_path)
    expected = _execute_training(admission, inputs)
    prepared = ordinary_session._prepare(
        "train", SessionOpen(request.canonical_json, _NONCE, 3), tmp_path, report_path
    )
    # When: Native training advances continuously in two ranges before one final publication.
    try:
        prepared.run(1)
        assert prepared.completed_work == 1 and not report_path.exists()
        prepared.run(2)
        if source_changes:
            # A planted post-execution source change must refuse before atomic publication.
            monkeypatch.setattr(ordinary_training, "producer_facts", Mock(return_value=object()))
            with pytest.raises(RuntimeError, match="source/runtime changed"):
                prepared.finish()
            assert not report_path.exists()
            return
        prepared.finish()
    finally:
        prepared.close()
    # Then: Every inline transaction is retained, and no session-only numerical path is involved.
    report = json.loads(report_path.read_bytes())
    assert report["status"] == "success"
    assert len(report["provenance"]["train_steps"]) == 3
    assert report["provenance"]["update_evidence"]["after"]["update_count"] == "3"
    assert report["provenance"]["train_steps"] == expected.train_steps
    assert all(
        (tmp_path / reference["path"]).read_bytes() == expected.payloads[reference["name"]]
        for reference in report["outputs"]
    )


def test_should_publish_jax_failure_report_when_session_callback_refuses(
    admitted_forward: tuple[ParsedRequest, OrdinaryAdmission, Path],
) -> None:
    # Given: A valid JAX forward request opening and an admission refusal.
    request, _admission, directory = admitted_forward
    report_path = directory / "graph-outputs/failure-report.json"
    # When: JAX's bound session failure callback handles a transport admission error.
    exit_code = ordinary_session._failure(
        SessionOpen(request.canonical_json, _NONCE, 5),
        directory,
        report_path,
        SessionError("bad control", 2),
    )
    # Then: JAX writes its ordinary protocol failure report and returns exit code 2.
    report = json.loads(report_path.read_bytes())
    assert exit_code == 2 and report["status"] == "usage_or_configuration_error"
    assert report["outputs"] == [] and "bad control" in report["error"]["message"]


def test_should_hold_run_ack_until_optimizer_device_sync_completes_when_train_session_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: An ordinary BF16 train session whose collective status device_get wait is held back.
    _standing(monkeypatch)
    document = _training_document(
        tmp_path,
        _initial(tmp_path, "adamw32"),
        verb="train",
        settings=TrainingSettings(compute="bf16", steps=1),
    )
    monkeypatch.setattr(ordinary_session, "_source", lambda _directory: {"test_source": "fixed"})
    report_path = tmp_path / "trained/report.json"
    gate = HeldSyncGate.create()
    target_ids: set[int] = set()
    held = [False]
    real_aggregate = optimizer_step_adapter._aggregate_invalid_statuses
    real_device_get = jax.device_get

    def track_status(statuses: tuple[jax.Array, ...]) -> jax.Array:
        combined = real_aggregate(statuses)
        target_ids.add(id(combined))
        return combined

    def held_device_get(value: object) -> object:
        if id(value) in target_ids and not held[0]:
            held[0] = True
            return gate.block_and_run(lambda: real_device_get(value))
        return real_device_get(value)

    monkeypatch.setattr(optimizer_step_adapter, "_aggregate_invalid_statuses", track_status)
    monkeypatch.setattr(jax, "device_get", held_device_get)
    # When: serve_session executes RUN(1) while jax.device_get(collective_status) is held.
    ack, finished = run_held_session_control(
        document,
        lambda opening: ordinary_session._prepare("train", opening, tmp_path, report_path),
        gate,
        work_limit=1,
    )
    # Then: RUN ACK waited for collective_status device_get, and FINISH published step 1 cleanly.
    assert held == [True]
    assert ack["completed_total_work"] == 1 and finished["completed_total_work"] == 1
    report = json.loads(report_path.read_bytes())
    assert report["status"] == "success"
    assert report["provenance"]["update_evidence"]["after"]["update_count"] == "1"
