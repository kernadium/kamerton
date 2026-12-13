"""Real small loss operands through synthetic inference state custody, not engine evidence."""

from __future__ import annotations

import struct
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.machine.measurement_memory import publish_memory_response
from kamerton_benchmark.machine.measurement_memory_observer import MemorySampler
from kamerton_benchmark.measurement.measurement_execution import MeasurementContext
from kamerton_benchmark.measurement.measurement_inference_inputs import (
    INFERENCE_CONTROL_ROLE,
    inference_control,
    inference_cycle_steps,
)
from kamerton_benchmark.measurement.measurement_output_loss import (
    final_output_loss,
    retain_final_output,
)
from kamerton_benchmark.measurement.measurement_state_records import (
    lease_initial_state,
    run_recorded_sample,
)
from kamerton_benchmark.measurement.measurement_state_replay import verify_sample_record
from kamerton_benchmark.measurement.measurement_work import StorageContext
from kamerton_benchmark.models import WORKER_RESPONSE_SCHEMA
from kamerton_benchmark.ordinary.ordinary_requests import (
    artifact_reference,
    inference_configuration,
    ordinary_request,
    output_declaration,
)
from kamerton_benchmark.results.report import derived_sample_id
from kamerton_benchmark.storage.artifacts import file_record
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.supervision.process_supervision import CLEAN_DESCENDANTS_STATUS
from kamerton_canonical.tensorpack import TensorDType

from inference.test_benchmark_inference_output_loss import _execution, _fixture, _pack

_SCOPE: JsonObject = dict.fromkeys(
    (
        "binding_sha256",
        "cell_id",
        "job_id",
        "plan_sha256",
        "requested_execution_sha256",
        "result_identity",
    ),
    "TEST_ONLY",
)
_POSITION: JsonObject = {"arm": "A", "ordinal": 0, "pair_index": 0}


def _sequence_references(
    storage: StorageContext,
    sample: Path,
    profile: JsonObject,
    count: int,
) -> list[JsonValue]:
    """Real bounded K input packs and one count control for a synthetic engine."""
    store, bundle = storage
    initial = load_json(bundle / "preparation/outputs/report.json", "synthetic initial weights")
    parameter = require_object(
        require_array(initial["outputs"], "initial outputs")[0], "initial parameter"
    )
    inputs: list[JsonValue] = [lease_initial_state(store, bundle, sample, "parameters", parameter)]
    control = inference_control(count)
    store.create_once_bytes(sample / "inputs" / INFERENCE_CONTROL_ROLE, control)
    inputs.append(
        artifact_reference(
            INFERENCE_CONTROL_ROLE,
            "inputs/" + INFERENCE_CONTROL_ROLE,
            control,
            "kamerton:engine_protocol:1.0",
            "application/json",
        )
    )
    for ordinal, _step in enumerate(inference_cycle_steps(profile)):
        payload = _pack("input", TensorDType.FP32, struct.pack("<f", (ordinal + 1) / 8) * 4)
        name = f"step_{ordinal:08d}_input"
        store.create_once_bytes(sample / "inputs" / name, payload)
        inputs.append(
            artifact_reference(
                name,
                "inputs/" + name,
                payload,
                "kamerton:tensorpack:1.0",
                "application/vnd.kamerton.tensorpack.v1",
            )
        )
    return inputs


def _completed_request(
    storage: StorageContext, sample: Path, profile: JsonObject, count: int
) -> JsonObject:
    """An explicit fake engine envelope over real small final output/target bytes."""
    store, bundle = storage
    inputs = _sequence_references(storage, sample, profile, count)
    request = ordinary_request(
        "test_only_inference_state",
        "forward",
        _execution("fp32"),
        inference_configuration(profile, _execution("fp32")),
        (inputs, [output_declaration("output")]),
    )
    store.create_once_json(sample / "request.json", request)
    prior = load_json(sample / "outputs/report.json", "small actual output")
    output = {
        **output_declaration("output"),
        **require_object(require_array(prior["outputs"], "outputs")[0], "output"),
    }
    report: JsonObject = {
        "contract_id": request["contract_id"],
        "request_id": request["request_id"],
        "request_sha256": sha256_bytes(canonical_json_bytes(request)),
        "verb": "forward",
        "status": "success",
        "exit_code": 0,
        "requested_execution": request["requested_execution"],
        "resolved_execution": request["requested_execution"],
        "inputs": inputs,
        "outputs": [output],
        "capabilities": None,
        "error": None,
        "refusal": None,
        "provenance": {
            "train_steps": [],
            "snapshots": [],
            "selftest": None,
            "source_state_configuration_sha256": None,
            "update_evidence": None,
        },
    }
    # The synthetic engine owns this already-created report, just as the real child does.
    (sample / "outputs/report.json").write_bytes(canonical_json_bytes(report))
    response: JsonObject = {
        "schema": WORKER_RESPONSE_SCHEMA,
        "kind": "execution",
        "status": "succeeded",
        "exit_code": 0,
        "duration_ns": 1234,
        "descendant_cleanup_status": CLEAN_DESCENDANTS_STATUS,
        "completion_files": [
            file_record(sample, sample / path) for path in ("outputs/output", "outputs/report.json")
        ],
        "memory_observation": MemorySampler(
            proc_root=bundle / "TEST_ONLY-no-proc",
            sys_root=bundle / "TEST_ONLY-no-sys",
            observe_graphics=False,
        ).finish(),
    }
    store.create_once_json(sample / "worker-response.json", response)
    publish_memory_response(bundle, sample.relative_to(bundle).as_posix(), response)
    return request


@pytest.mark.parametrize(
    "position",
    [_POSITION, {"stage": "correctness", "ordinal": 0}, {"stage": "score", "ordinal": 0}],
    ids=["position0", "position1", "position2"],
)
@pytest.mark.parametrize(
    "count",
    (
        pytest.param(7, id="partial-second-cycle"),
        pytest.param(10, id="partial-third-cycle"),
    ),
)
def test_should_replay_final_loss_when_only_weights_are_leased_and_outputs_are_disposed(
    tmp_path: Path, count: int, position: JsonObject
) -> None:
    # Given: Real small final loss operands, synthetic weights, and no optimizer/cache state.
    with closing(FileStore(tmp_path / "store")) as store:
        bundle, sample, profile = _fixture(
            store, "fp32", count, sample_name=derived_sample_id(_SCOPE, position)
        )
        payload = b"TEST_ONLY_WEIGHTS_NOT_NUMERICAL_AUTHORITY"
        parameter = artifact_reference(
            "initial_parameters",
            "outputs/initial_parameters",
            payload,
            "kamerton:tensorpack:1.0",
            "application/vnd.kamerton.tensorpack.v1",
        )
        store.create_once_bytes(bundle / "preparation/outputs/initial_parameters", payload)
        initial: JsonObject = {"outputs": [parameter]}
        store.create_once_json(bundle / "preparation/outputs/report.json", initial)
        context = cast(
            MeasurementContext,
            SimpleNamespace(store=store, bundle=bundle, cell=SimpleNamespace(operation="forward")),
        )

        def complete(binding: dict[str, str]) -> JsonObject:
            request = _completed_request(StorageContext(store, bundle), sample, profile, count)
            binding["sha256"] = sha256_bytes(canonical_json_bytes(request))
            retain_final_output(store, bundle, sample, profile, _execution("fp32"))
            loss = final_output_loss(bundle, sample, profile, _execution("fp32"), count)
            store.create_once_json(sample / "output-loss.json", loss)
            return {"sample_output_loss": loss}

        # When: The actual records-only coordinator writes its terminal record before cleanup.
        result = run_recorded_sample(context, _SCOPE, position, count, complete)
        request = load_json(sample / "request.json", "retained request")
        replayed = verify_sample_record(bundle, sample, request, initial, profile)

        # Then: Weights return, no optimizer is invented, and actual final loss remains replayable.
        assert (bundle / "preparation/outputs/initial_parameters").read_bytes() == payload
        assert not (sample / "inputs/parameters").exists()
        assert not (sample / "outputs/output").exists()
        assert (sample / "loss-output").is_file() and (sample / "loss-target").is_file()
        assert replayed["verb"] == "forward"
        assert "memory" not in result
        assert require_object(result["sample_output_loss"], "loss")["final_ordinal"] == count - 1
        record = load_json(sample / "state-record.json", "inference terminal")
        assert record["status"] == "succeeded"
        assert record["last_training_loss"] == {
            "status": "not_measured",
            "reason": "inference_not_training",
        }

        # A mutation control changes a retained scalar without changing either actual operand.
        loss_path = sample / "output-loss.json"
        altered = load_json(loss_path, "retained loss")
        altered["value"] = 999
        loss_path.write_bytes(canonical_json_bytes(altered))

        # Replay must recompute loss instead of trusting a plausible scalar sidecar.
        with pytest.raises(BenchmarkError, match="actual final-prefix output loss differs"):
            verify_sample_record(bundle, sample, request, initial, profile)
