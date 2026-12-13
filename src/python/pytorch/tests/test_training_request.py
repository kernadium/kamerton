import hashlib
import json
import math
import struct
from functools import partial
from pathlib import Path
from typing import Any

import pytest
import rfc8785
import torch
from kamerton_canonical.configuration import ModelConfiguration, plan_parameter_shapes
from kamerton_canonical.optimizer.state_persistence.state_records import optimizer_state_layout
from kamerton_canonical.runner.protocol.request_records import ParsedRequest, parse_request
from kamerton_canonical.tensorpack import TensorDType, TensorRecord, encode_tensorpack
from kamerton_python_shared.runner.artifact_formats import PROTOCOL_CONTRACT
from kamerton_python_shared.training.train_sequence import (
    FINAL_STATE_OUTPUTS,
    SHARED_TRAIN_INPUTS,
    comparison_train_sequence_roles,
    train_sequence_roles,
)
from public_request_support import (
    float_tensor,
    initialization_document,
    run_command,
    select_cpu_precision,
)
from training_fixture_support import write_initial_lineage

from kamerton_pytorch.artifacts import read_source
from kamerton_pytorch.training_request import prepare_fresh_training, read_training_workload


@pytest.fixture
def training_request(tmp_path: Path, forward_request: ParsedRequest) -> ParsedRequest:
    # Given: state-role declarations and one MSE pair. This reader admits only graph inputs.
    document = json.loads(forward_request.canonical_json)
    document["verb"] = "train"
    config = document["configuration"]
    config["workload_configuration"]["loss_identity"] = "mean_squared_error"
    config["optimizer_configuration"] = {
        "optimizer_variant": "adamw32",
        "learning_rate": 0.125,
        "beta_one": 0.5,
        "beta_two": 0.75,
        "optimizer_epsilon": 0.125,
        "weight_decay": 0.0,
        "variant_payload": {},
    }
    roles = {item["name"]: item for item in document["inputs"]}
    inputs = roles["step_00000000_input"]
    target_bytes = encode_tensorpack((float_tensor("target", (1, 2)),))
    target = {
        **inputs,
        "name": "step_00000000_target",
        "path": "target",
        "byte_count": str(len(target_bytes)),
        "sha256": hashlib.sha256(target_bytes).hexdigest(),
    }
    (tmp_path / "target").write_bytes(target_bytes)
    document["inputs"] = [
        *(
            {**roles["parameters"], "name": name, "path": name}
            for name in sorted(SHARED_TRAIN_INPUTS)
        ),
        inputs,
        target,
    ]
    _set_freeze_selection(tmp_path, document, [])
    _set_initial_adamw_storage(tmp_path, document)
    write_initial_lineage(tmp_path, document)
    output = document["expected_outputs"][0]
    document["expected_outputs"] = [
        {**output, "name": "next_parameters", "path": "out/next_parameters"}
    ]
    return parse_request(rfc8785.dumps(document))


def _set_initial_adamw_storage(
    directory: Path, document: dict[str, Any], *, mutation: str = ""
) -> None:
    model = ModelConfiguration(**document["configuration"]["model_configuration"])
    layout = optimizer_state_layout(plan_parameter_shapes(model), "adamw32")
    records = []
    for name, (dtype, shape) in layout.items():
        count = math.prod(shape)
        initial = 1 if name.endswith("_beta_product") else 0
        word = struct.pack("<Q" if dtype is TensorDType.UINT64 else "<f", initial)
        if name == "input_projection.weight.first_moment" and mutation == "dirty-moment":
            word = struct.pack("<f", -0.0)
        if name == "optimizer_state.update_count" and mutation == "used-count":
            word = struct.pack("<Q", 1)
        wrong_dtype = name == "optimizer_state.first_beta_product" and mutation == "wrong-dtype"
        records.append(
            TensorRecord(
                name=name,
                dtype=TensorDType.UINT32 if wrong_dtype else dtype,
                shape=shape,
                payload=word * count,
            )
        )
    data = encode_tensorpack(records)
    source = next(
        item for item in document["inputs"] if item["name"] == "optimizer_state_tensorpack"
    )
    source.update(byte_count=str(len(data)), sha256=hashlib.sha256(data).hexdigest())
    (directory / source["path"]).write_bytes(data)


def test_should_train_from_the_five_public_init_artifacts_when_init_succeeds(
    tmp_path: Path, training_request: ParsedRequest
) -> None:
    # Given: the public command initializes a real model and fresh native AdamW.
    assert run_command(tmp_path, initialization_document(tmp_path, training_request, 19)) == 0
    report = json.loads((tmp_path / "outputs/report.json").read_bytes())
    sources = {item["name"].removeprefix("initial_"): item for item in report["outputs"]}
    assert sources.keys() == {
        "parameters",
        "optimizer_state",
        "optimizer_state_tensorpack",
        "neuron_reset_ledger",
        "initialization_record",
    }
    request = json.loads(training_request.canonical_json)
    request["inputs"] = [
        {**sources[item["name"]], "name": item["name"]} if item["name"] in sources else item
        for item in request["inputs"]
    ]
    # When: actual training consumes those five initial artifacts and the original example batch.
    assert run_command(tmp_path, request) == 0
    # Then: it finished an optimizer step and published new weights, bound to their actual bytes.
    finished = json.loads((tmp_path / "out/report.json").read_bytes())
    assert len(finished["provenance"]["train_steps"]) == 1
    (updated,) = finished["outputs"]
    actual_digest = hashlib.sha256((tmp_path / updated["path"]).read_bytes()).hexdigest()
    assert updated["name"] == "next_parameters"
    assert updated["sha256"] == actual_digest != sources["parameters"]["sha256"]


@pytest.mark.parametrize(
    ("mutation", "reason"),
    (
        ("dirty-moment", "initial patterns"),
        ("used-count", "initial patterns"),
        ("wrong-dtype", "inventory"),
    ),
    ids=("negative-zero-moment", "used-update-count", "wrong-storage-type"),
)
def test_should_refuse_training_when_optimizer_storage_is_not_pristine(
    tmp_path: Path, training_request: ParsedRequest, mutation: str, reason: str
) -> None:
    document = json.loads(training_request.canonical_json)
    # Given: a correctly hashed pack with one invalid storage field.
    _set_initial_adamw_storage(tmp_path, document, mutation=mutation)
    request = parse_request(rfc8785.dumps(document))
    # When: the training workload is opened.
    # Then: its contents, not just its digest, must be rejected.
    with pytest.raises(ValueError, match=reason):
        read_training_workload(request, request.requested_execution, partial(read_source, tmp_path))


def _set_freeze_selection(directory: Path, document: dict[str, Any], ordinals: list[str]) -> None:
    data = rfc8785.dumps({"frozen_cohort_ordinals": ordinals})
    source = next(item for item in document["inputs"] if item["name"] == "freeze_selection")
    source.update(
        contract_id=PROTOCOL_CONTRACT,
        media_type="application/json",
        byte_count=str(len(data)),
        sha256=hashlib.sha256(data).hexdigest(),
    )
    (directory / source["path"]).write_bytes(data)


def test_should_refuse_native_training_when_a_cohort_is_frozen(
    tmp_path: Path, training_request: ParsedRequest
) -> None:
    document = json.loads(training_request.canonical_json)
    # Given: a request that freezes the first cohort.
    _set_freeze_selection(tmp_path, document, ["0"])
    request = parse_request(rfc8785.dumps(document))
    # When: selecting the native optimizer.
    # Then: an unsupported freeze must not silently become ordinary training.
    with pytest.raises(ValueError, match="does not support frozen cohorts"):
        read_training_workload(request, request.requested_execution, partial(read_source, tmp_path))


@pytest.mark.parametrize(
    "role", ("parameter_state_report", "last_reset_event"), ids=("state", "reset")
)
def test_should_refuse_before_reading_inputs_when_continuation_is_requested(
    training_request: ParsedRequest, role: str
) -> None:
    document = json.loads(training_request.canonical_json)
    # Given: a request with a continuation-only role.
    document["inputs"].append({**document["inputs"][0], "name": role, "path": role})
    request = parse_request(rfc8785.dumps(document))
    # When: admitting its inputs.
    # Then: reject the role before trying to open any artifact.
    with pytest.raises(ValueError, match="starts fresh"):
        read_training_workload(
            request, request.requested_execution, lambda *_: pytest.fail("unexpected read")
        )


def test_should_refuse_lineage_when_it_identifies_different_weights(
    tmp_path: Path, training_request: ParsedRequest
) -> None:
    document = json.loads(training_request.canonical_json)
    # Given: the artifacts agree with each other but name different weights.
    write_initial_lineage(tmp_path, document, generation_override="a" * 64)
    request = parse_request(rfc8785.dumps(document))
    # When: preparing those weights.
    # Then: the actual master fingerprint must disagree.
    with pytest.raises(ValueError, match="fingerprint"):
        read_training_workload(request, request.requested_execution, partial(read_source, tmp_path))


@pytest.mark.parametrize(
    "field", ("state_tensorpack", "neuron_reset_generation_ledger"), ids=("pack", "ledger")
)
def test_should_refuse_descriptor_when_it_points_to_a_different_member(
    tmp_path: Path, training_request: ParsedRequest, field: str
) -> None:
    document = json.loads(training_request.canonical_json)
    role = next(item for item in document["inputs"] if item["name"] == "optimizer_state")
    path = tmp_path / role["path"]
    descriptor = json.loads(path.read_bytes())
    # Given: change one member identity but authenticate the resulting descriptor.
    descriptor[field]["sha256"] = "b" * 64
    payload = rfc8785.dumps(descriptor)
    path.write_bytes(payload)
    role.update(byte_count=str(len(payload)), sha256=hashlib.sha256(payload).hexdigest())
    request = parse_request(rfc8785.dumps(document))
    # When: the optimizer joins the descriptor to the actual pack and ledger.
    # Then: it rejects the mismatched member.
    with pytest.raises(ValueError, match="does not bind"):
        read_training_workload(request, request.requested_execution, partial(read_source, tmp_path))


def test_should_authenticate_target_bytes_when_loading_training_workload(
    tmp_path: Path, training_request: ParsedRequest
) -> None:
    # Given: a request identifying one known input and target.
    request = training_request
    # When: the declared pair is read through the bounded regular-file reader.
    read = partial(read_source, tmp_path)
    admitted = read_training_workload(request, request.requested_execution, read)
    # Then: it is one finite linear batch; changing its target file invalidates the request.
    assert admitted.step_limit == 1 and not admitted.cyclic
    assert torch.equal(admitted.batches[0].tensors[1], torch.ones(1, 2))
    target_file = tmp_path / "target"
    target_file.write_bytes(bytes(target_file.stat().st_size))
    with pytest.raises(OSError, match="declared contents"):
        read_training_workload(request, request.requested_execution, read)


def test_should_keep_resident_batch_when_host_target_changes(
    tmp_path: Path, training_request: ParsedRequest
) -> None:
    # Given: the session prepared its own copy of the input pair.
    host = read_training_workload(
        training_request, training_request.requested_execution, partial(read_source, tmp_path)
    )
    session = prepare_fresh_training(
        host,
        torch.device("cpu"),
    )
    try:
        # When: poison the host batch; a borrowed tensor would yield a non-finite loss.
        host.batches[0].tensors[1].fill_(float("nan"))
        session.run(1)
        result = session.finish()
        # Then: the resident batch still produces a valid updated graph.
        (step,) = result.steps
        assert step["incoming_parameter_generation_id"] == host.generation
        assert step["outgoing_parameter_generation_id"] != host.generation
        assert {record.name for record in result.masters} == {
            record.name for record in host.parameters
        }
    finally:
        session.close()


@pytest.mark.parametrize("mode", ("fp32", "bf16"), ids=("fp32", "bf16"))
def test_should_publish_reusable_weights_and_loss_when_training_a_fresh_model(
    tmp_path: Path, training_request: ParsedRequest, forward_request: ParsedRequest, mode: str
) -> None:
    # Given: a fresh AdamW state bound to the requested CPU precision.
    document = json.loads(training_request.canonical_json)
    select_cpu_precision(document, mode)
    write_initial_lineage(tmp_path, document)
    # When: training publishes the updated FP32 masters.
    assert run_command(tmp_path, document) == 0
    report = json.loads((tmp_path / "out/report.json").read_bytes())
    assert report["resolved_execution"]["compute_dtype"] == mode
    (weights,) = report["outputs"]
    (step,) = report["provenance"]["train_steps"]
    assert weights["name"] == "next_parameters" and math.isfinite(step["loss"])
    payload = (tmp_path / weights["path"]).read_bytes()
    assert hashlib.sha256(payload).hexdigest() == weights["sha256"]
    assert payload != (tmp_path / "parameters").read_bytes()
    inference = json.loads(forward_request.canonical_json)
    select_cpu_precision(inference, mode)
    inference["output_directory"] = "prediction"
    inference["expected_outputs"][0]["path"] = "prediction/output.tpk"
    inference["inputs"] = [
        {**weights, "name": "parameters"} if source["name"] == "parameters" else source
        for source in inference["inputs"]
    ]
    # Then: ordinary inference can use those exact bytes, with no optimizer checkpoint.
    assert run_command(tmp_path, inference) == 0
    assert (tmp_path / "prediction/output.tpk").is_file()
    assert {path.name for path in (tmp_path / "out").iterdir()} == {
        "next_parameters",
        "report.json",
    }


def test_should_keep_output_roles_disjoint_when_admitting_comparison_and_checkpoint_training(
    training_request: ParsedRequest,
) -> None:
    # Given: a comparison request declares only updated parameters.
    comparison_train_sequence_roles(training_request, session_work_limit=None)
    with pytest.raises(ValueError, match="four final outputs"):
        train_sequence_roles(training_request, session_work_limit=None)
    document = json.loads(training_request.canonical_json)
    template = document["expected_outputs"][0]
    document["expected_outputs"] = [
        {**template, "name": name, "path": f"out/{name}"} for name in sorted(FINAL_STATE_OUTPUTS)
    ]
    # When: a caller instead declares the complete checkpoint outputs.
    checkpoint_request = parse_request(rfc8785.dumps(document))
    # Then: only the checkpoint-producing contract admits it.
    train_sequence_roles(checkpoint_request, session_work_limit=None)
    with pytest.raises(ValueError, match="no optimizer-state output"):
        comparison_train_sequence_roles(checkpoint_request, session_work_limit=None)
