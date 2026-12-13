"""The supervisor's evidence selects the comparison proof; a claimed engine name cannot."""

from __future__ import annotations

from copy import deepcopy

import pytest
from kamerton_benchmark.comparison.trained_weights import TrainedWeightsProof
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    require_array,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.ordinary.ordinary_requests import output_declaration
from kamerton_benchmark.ordinary.ordinary_session import SessionState
from supervision.test_train_sequence_wire import _cyclic_inputs_and_report

_EXECUTION: JsonObject = {
    "engine_id": "python_pytorch",
    "backend_id": "pytorch",
    "provider_id": "torch",
    "target_id": "cpu",
    "device_id": "cpu",
}


def _finished(request: JsonObject, *, count: int = 5) -> SessionState:
    return SessionState(
        "0" * 32,
        sha256_bytes(canonical_json_bytes(request)),
        {},
        10,
        ready=True,
        finished=True,
        completed_work=count,
        attempted_work=count,
    )


def _documents() -> tuple[JsonObject, JsonObject, dict[str, JsonObject]]:
    inputs, report = _cyclic_inputs_and_report()
    output = output_declaration("next_parameters")
    request: JsonObject = {
        "verb": "train",
        "requested_execution": deepcopy(_EXECUTION),
        "expected_outputs": [output],
        "configuration": {"optimizer_configuration": {"optimizer_variant": "adamw32"}},
    }
    report.update(
        verb="train",
        requested_execution=deepcopy(_EXECUTION),
        request_sha256=sha256_bytes(canonical_json_bytes(request)),
        outputs=[output],
    )
    require_object(report["provenance"], "provenance")["update_evidence"] = None
    return request, report, inputs


@pytest.mark.parametrize(
    "fault",
    [
        "none",
        "wrong_request",
        "wrong_report",
        "foreign_route",
        "optimizer",
        "four_outputs",
        "optimizer_claim",
    ],
    ids=("valid", "request", "report", "engine", "optimizer", "extra-outputs", "state-claim"),
)
def test_should_verify_only_trained_weights_when_joining_a_comparison_request(fault: str) -> None:
    # Given: an admitted training request and its reported outputs.
    request, report, _ = _documents()
    if fault == "foreign_route":
        require_object(request["requested_execution"], "route")["engine_id"] = "python_jax"
    if fault == "optimizer":
        request["configuration"] = {"optimizer_configuration": {"optimizer_variant": "adamw8"}}
    proof = TrainedWeightsProof.for_finished_session("python_pytorch", "train", _finished(request))
    assert proof is not None
    if fault == "wrong_request":
        request["request_id"] = "another"
    if fault == "wrong_report":
        report["request_sha256"] = "b" * 64
    if fault == "four_outputs":
        report["outputs"] = [output_declaration("next_parameters")] * 4
    if fault == "optimizer_claim":
        require_object(report["provenance"], "provenance")["update_evidence"] = {}
    # When: join both documents to the completed session.
    # Then: neither a foreign request nor a full optimizer-state claim may pass.
    if fault == "none":
        proof.verify_document(request, report=False)
        proof.verify_document(report, report=True)
    else:
        with pytest.raises(BenchmarkError):
            proof.verify_document(request, report=False)
            proof.verify_document(report, report=True)


@pytest.mark.parametrize(
    "fault",
    ["none", "ranked", "forward", "no_finish", "no_ready", "missing_ack", "no_work", "over_limit"],
    ids=("complete", "ranked", "forward", "unfinished", "unready", "missing-ack", "empty", "limit"),
)
def test_should_require_confirmed_work_when_finishing_a_comparison_training_session(
    fault: str,
) -> None:
    # Given: the recorded lifecycle and counters for one session.
    request, _, _ = _documents()
    state = _finished(request)
    selected = "cpp_hip" if fault == "ranked" else "python_pytorch"
    operation = "forward" if fault == "forward" else "train"
    if fault == "no_finish":
        state.finished = False
    if fault == "no_ready":
        state.ready = False
    if fault == "missing_ack":
        state.attempted_work += 1
    if fault in {"no_work", "over_limit"}:
        state.completed_work = state.attempted_work = 0 if fault == "no_work" else 11
    # When: resolve the weights-only proof for the operation and lifecycle.
    # Then: only completed comparison training yields such a proof.
    if fault in {"ranked", "forward"}:
        assert TrainedWeightsProof.for_finished_session(selected, operation, state) is None
    elif fault == "none":
        proof = TrainedWeightsProof.for_finished_session(selected, operation, state)
        assert proof is not None and (proof.completed, proof.work_limit) == (5, 10)
    else:
        with pytest.raises(BenchmarkError):
            TrainedWeightsProof.for_finished_session(selected, operation, state)


@pytest.mark.parametrize(
    "fault",
    ["none", "other_pair", "wrong_input", "wrong_target", "missing_final", "stalled_generation"],
    ids=("valid", "pair", "input", "target", "missing-final", "generation"),
)
def test_should_verify_final_sources_when_replaying_cyclic_training(fault: str) -> None:
    # Given: a retained report and an independently counted training prefix.
    request, report, inputs = _documents()
    state = _finished(request, count=4 if fault == "other_pair" else 5)
    proof = TrainedWeightsProof.for_finished_session("python_pytorch", "train", state)
    assert proof is not None
    provenance = require_object(report["provenance"], "provenance")
    step = require_object(require_array(provenance["train_steps"], "steps")[0], "final")
    if fault == "missing_final":
        provenance["train_steps"] = []
    elif fault in {"wrong_input", "wrong_target"}:
        step[f"{fault.removeprefix('wrong_')}_artifact_identity"] = {}
    elif fault == "stalled_generation":
        step["outgoing_parameter_generation_id"] = step["incoming_parameter_generation_id"]
    # When: verify the final pair and parameter generation against the prefix.
    # Then: mismatched inputs, outputs or generations are refused.
    if fault == "none":
        proof.verify_steps(inputs, report)
    else:
        with pytest.raises(BenchmarkError):
            proof.verify_steps(inputs, report)
