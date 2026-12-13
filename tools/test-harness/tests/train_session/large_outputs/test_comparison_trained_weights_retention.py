"""Large weights-only comparison outputs keep raw bytes for trained-weights proof replay.

Uses network-1 (33,896,832-byte FP32 master TensorPack > 16 MiB) through budget accounting,
retention, inventory verification, and comparison replay with TrainedWeightsProof.
"""

from __future__ import annotations

from contextlib import closing
from functools import cache
from math import prod
from pathlib import Path

import pytest
from kamerton_benchmark.adaptive.adaptive_budget import retained_usage
from kamerton_benchmark.comparison.trained_weights import TrainedWeightsProof
from kamerton_benchmark.jsonio import (
    MAXIMUM_JSON_BYTES,
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.models import BenchmarkCell, BenchmarkPlan
from kamerton_benchmark.ordinary.ordinary_requests import (
    artifact_reference,
    configuration,
    ordinary_request,
    output_declaration,
)
from kamerton_benchmark.ordinary.ordinary_session import SessionState
from kamerton_benchmark.ordinary.ordinary_train import consume_completion
from kamerton_benchmark.storage.artifacts import file_record
from kamerton_benchmark.storage.completion_bytes import (
    admitted_shape_configuration,
    fp32_parameter_extent,
    train_optimizer_state_limit,
)
from kamerton_benchmark.storage.payload_records import (
    MAXIMUM_RECORD_BYTES,
    RECORD_SCHEMA,
    record_path,
    recorded_identities,
    retain_payload_records,
    retained_bytes,
)
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.time_budget.measurement_selection import train_session_parameters
from kamerton_benchmark.time_budget.time_budget_shared import preflight_train_session
from kamerton_benchmark.train_session.parameters import TRAIN_SESSION_BASIS
from kamerton_canonical.configuration import plan_parameter_shapes
from kamerton_canonical.tensorpack import (
    TensorDType,
    TensorPackResourceBudget,
    TensorRecord,
    encode_tensor_records,
)
from payload_record_test_support import (
    REPO_ROOT,
    TENSORPACK,
    inputs_by_name,
    stage_small_train_inputs,
    success_report,
    train_step_provenance,
    training_profile,
    verify_bundle_inventory,
    write_artifact,
    zero_reference,
)

_PYTORCH_EXECUTION: JsonObject = {
    "engine_id": "python_pytorch",
    "backend_id": "pytorch",
    "provider_id": "torch",
    "target_id": "cpu",
    "device_id": "cpu",
    "configuration_id": "test_only_pytorch_trained_weights_retention",
    "master_dtype": "fp32",
    "storage_dtype": "fp32",
    "compute_dtype": "fp32",
    "accumulation_dtype": "fp32",
    "materialization_permission": "forbid",
}
_DISPOSED_INPUT_RECORDS = 2


@cache
def _valid_network1_masters() -> bytes:
    cfg = configuration(training_profile(1), _PYTORCH_EXECUTION, training=True)
    model = admitted_shape_configuration(cfg).model_configuration
    extent, count, total = fp32_parameter_extent(model)
    rows = [
        TensorRecord(
            name=tensor.name.canonical_name,
            dtype=TensorDType.FP32,
            shape=tensor.shape.dimensions,
            payload=bytes(prod(tensor.shape.dimensions) * TensorDType.FP32.byte_count),
        )
        for tensor in plan_parameter_shapes(model)
    ]
    return encode_tensor_records(
        sorted(rows, key=lambda row: row.name),
        TensorPackResourceBudget(
            maximum_file_byte_count=extent,
            maximum_tensor_count=count,
            maximum_total_payload_byte_count=total,
        ),
    )


def _stage_pytorch_sample(
    sample: Path, *, output_payload: bytes
) -> tuple[JsonObject, JsonObject, TrainedWeightsProof]:
    profile = training_profile(1)
    cfg = configuration(profile, _PYTORCH_EXECUTION, training=True)
    model = admitted_shape_configuration(cfg).model_configuration
    param_extent = fp32_parameter_extent(model)[0]
    assert param_extent == len(output_payload) > MAXIMUM_JSON_BYTES
    probe_opt: JsonObject = {
        "name": "optimizer_state_tensorpack",
        "path": "inputs/optimizer_state_tensorpack",
        "contract_id": TENSORPACK[0],
        "media_type": TENSORPACK[1],
    }
    opt_extent = train_optimizer_state_limit(
        ordinary_request("probe", "train", _PYTORCH_EXECUTION, cfg, ([probe_opt], [])), probe_opt
    )
    assert opt_extent is not None and opt_extent > MAXIMUM_JSON_BYTES
    write_artifact(sample / "inputs/parameters", param_extent)
    write_artifact(sample / "inputs/optimizer_state_tensorpack", opt_extent)
    inputs: list[JsonValue] = [
        zero_reference("parameters", "inputs", param_extent),
        zero_reference("optimizer_state_tensorpack", "inputs", opt_extent),
        *stage_small_train_inputs(sample, step_count=2),
    ]
    request = ordinary_request(
        "test_only_pytorch_train_network1",
        "train",
        _PYTORCH_EXECUTION,
        cfg,
        (inputs, [output_declaration("next_parameters")]),
    )
    next_params = artifact_reference(
        "next_parameters", "outputs/next_parameters", output_payload, *TENSORPACK
    )
    report = success_report(
        request,
        [next_params],
        train_steps=[train_step_provenance(inputs_by_name(inputs))],
    )
    write_artifact(sample / "request.json", canonical_json_bytes(request))
    write_artifact(sample / "outputs/next_parameters", output_payload)
    write_artifact(sample / "outputs/report.json", canonical_json_bytes(report))
    session = SessionState(
        "0" * 32,
        sha256_bytes(canonical_json_bytes(request)),
        {},
        2,
        ready=True,
        finished=True,
        completed_work=1,
        attempted_work=1,
    )
    proof = TrainedWeightsProof.for_finished_session("python_pytorch", "train", session)
    assert proof is not None
    return request, next_params, proof


def test_should_keep_raw_weights_and_budget_accounting_when_retaining_comparison_training(
    tmp_path: Path,
) -> None:
    # Given: a >16 MiB network-1 PyTorch weights-only correctness training sample with valid pack.
    valid_pack = _valid_network1_masters()
    sample = tmp_path / "samples/correctness-0"
    _request, next_params, proof = _stage_pytorch_sample(sample, output_payload=valid_pack)

    # When: evidence-budget accounting measures the live sample, then retention & replay run.
    assert retained_bytes(sample / "inputs/parameters") == MAXIMUM_RECORD_BYTES
    assert retained_bytes(sample / "inputs/optimizer_state_tensorpack") == MAXIMUM_RECORD_BYTES
    assert retained_bytes(sample / "outputs/next_parameters") == len(valid_pack)
    pending = retained_usage(tmp_path, {})
    assert int(str(pending["byte_count"])) >= len(valid_pack)
    with closing(FileStore(tmp_path)) as store:
        retain_payload_records(store, store.root / "samples/correctness-0")

    # Then: large inputs become records, raw next_parameters stays intact, inventory & replay pass.
    assert (sample / "outputs/next_parameters").is_file()
    assert not record_path(sample / "outputs/next_parameters").exists()
    assert len(recorded_identities(tmp_path, sample)) == _DISPOSED_INPUT_RECORDS
    inventory = verify_bundle_inventory(tmp_path)
    assert inventory["samples/correctness-0/outputs/next_parameters"] == {
        "path": "samples/correctness-0/outputs/next_parameters",
        "byte_count": len(valid_pack),
        "sha256": next_params["sha256"],
    }
    consume_completion(sample, generic=True, accept_records=True, proof=proof)


@pytest.mark.parametrize(
    ("fault", "expected_code"),
    (
        pytest.param("missing", "BENCH_FILE_READ", id="missing-weight-pack"),
        pytest.param("malformed", "BENCH_TRAIN_ARTIFACT", id="malformed-tensorpack-valid-digest"),
        pytest.param("forged_record", "BENCH_TRAIN_ARTIFACT", id="record-replacing-weights"),
    ),
)
def test_should_refuse_missing_malformed_or_recorded_weights_when_replaying_comparison_training(
    tmp_path: Path, fault: str, expected_code: str
) -> None:
    # Given: a >16 MiB network-1 PyTorch weights-only sample with valid or malformed output bytes.
    valid_pack = _valid_network1_masters()
    payload = bytes(len(valid_pack)) if fault == "malformed" else valid_pack
    sample = tmp_path / "samples/correctness-0"
    request, next_params, proof = _stage_pytorch_sample(sample, output_payload=payload)
    with closing(FileStore(tmp_path)) as store:
        retain_payload_records(store, store.root / "samples/correctness-0")
    weights = sample / "outputs/next_parameters"
    if fault == "missing":
        weights.unlink()
    elif fault == "forged_record":
        weights.unlink()
        record_path(weights).write_bytes(
            canonical_json_bytes(
                {
                    "schema": RECORD_SCHEMA,
                    "name": "next_parameters",
                    "path": "outputs/next_parameters",
                    "byte_count": len(valid_pack),
                    "sha256": next_params["sha256"],
                    "request_sha256": sha256_bytes(canonical_json_bytes(request)),
                    "regeneration": None,
                }
            )
        )

    # When: replaying the comparison sample with its TrainedWeightsProof (and inventory if forged).
    with pytest.raises(BenchmarkError) as caught:
        consume_completion(sample, generic=True, accept_records=True, proof=proof)

    # Then: every fault fails closed and the reader never accepts a checksum in lieu of raw bytes.
    assert caught.value.code == expected_code
    if fault == "forged_record":
        with pytest.raises(BenchmarkError) as inv_err:
            verify_bundle_inventory(tmp_path)
        assert inv_err.value.code == "BENCH_PAYLOAD_RECORD"


@pytest.mark.parametrize(
    "fault",
    (
        pytest.param("digest_mismatch", id="tampered-raw-bytes-before-retention"),
        pytest.param("over_extent", id="over-extent-raw-file-on-inventory"),
    ),
)
def test_should_refuse_tampered_or_over_extent_weights_when_retaining_comparison_training(
    tmp_path: Path, fault: str
) -> None:
    # Given: a >16 MiB network-1 PyTorch weights-only sample with tampered or oversized raw output.
    valid_pack = _valid_network1_masters()
    sample = tmp_path / "samples/correctness-0"
    _stage_pytorch_sample(sample, output_payload=valid_pack)
    weights = sample / "outputs/next_parameters"

    # When: digest mismatch hits retain_payload_records, or size > extent hits file_record.
    if fault == "digest_mismatch":
        with weights.open("r+b") as handle:
            handle.write(bytes([valid_pack[0] ^ 0xFF]))
        with closing(FileStore(tmp_path)) as store, pytest.raises(BenchmarkError) as caught:
            retain_payload_records(store, store.root / "samples/correctness-0")
    else:
        with closing(FileStore(tmp_path)) as store:
            retain_payload_records(store, store.root / "samples/correctness-0")
        with weights.open("ab") as handle:
            handle.write(b"\x00")
        with pytest.raises(BenchmarkError) as caught:
            file_record(tmp_path, weights)

    # Then: both the retention digest guard and the file_record extent guard refuse fail-closed.
    assert caught.value.code == "BENCH_TRAIN_ARTIFACT"


@pytest.mark.parametrize(
    ("engine_id", "network_number", "report_kind", "records_only_mode", "expect_refusal"),
    (
        pytest.param("python_pytorch", 2, "correctness", False, True, id="pytorch-net2-refused"),
        pytest.param("python_pytorch", 1, "correctness", False, False, id="pytorch-net1-fits"),
        pytest.param(
            "python_pytorch", 2, "benchmark", True, False, id="pytorch-net2-records-only-benchmark"
        ),
        pytest.param("rust_burn", 2, "correctness", False, False, id="ranked-net2-correctness"),
    ),
)
def test_should_refuse_comparison_correctness_before_launch_when_weights_exceed_cap(
    engine_id: str,
    network_number: int,
    report_kind: str,
    records_only_mode: bool,
    expect_refusal: bool,
) -> None:
    # Given: a training session plan and canonical profile targeting network-1 or network-2.
    meas = load_json(REPO_ROOT / "spec/decisions/MEAS-001.json", "MEAS-001")
    policy = require_object(meas["normative_value"], "normative_value")
    parameters = train_session_parameters(policy, train_cycle_length=1)
    if not records_only_mode:
        parameters.pop("state_retention", None)
    execution = dict(_PYTORCH_EXECUTION)
    execution["engine_id"] = engine_id
    cell = BenchmarkCell(
        cell_id="cell-0",
        engine_id=engine_id,
        backend_id="pytorch",
        profile_id=f"network_{network_number}_batch1_adamw32",
        phase_id=TRAIN_SESSION_BASIS,
        operation="train",
        requested_execution=execution,
        estimated_memory_bytes=1 << 20,
        timeout_seconds=60,
        iteration_batch_size=1,
    )
    plan = BenchmarkPlan(
        plan_id="test_only_preflight_plan",
        run_mode="development",
        report_kind=report_kind,
        decision_digests={},
        cells=(cell,),
        source_path="plan.json",
        source_byte_count=2,
        source_sha256="0" * 64,
        measurement_parameters=parameters,
    )
    profile: JsonObject = {
        **training_profile(network_number),
        "steps": [
            {
                "input": {"byte_count": 64, "sha256": "0" * 64},
                "target": {"byte_count": 64, "sha256": "0" * 64},
            }
        ],
    }

    # When: preflight_train_session validates the plan before any engine launches.
    # Then: non-records-only PyTorch network-2 fails with BENCH_ARTIFACT_BUDGET; others pass.
    if expect_refusal:
        with pytest.raises(BenchmarkError) as caught:
            preflight_train_session((plan, cell), profile, [], None)
        assert caught.value.code == "BENCH_ARTIFACT_BUDGET"
    else:
        assert preflight_train_session((plan, cell), profile, [], None) == []
