"""Physical initial-state CLI composition; local references are not TOL-001 acceptance."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import torch
from kamerton_canonical.runner.protocol.report_records import (
    EngineReport,
    freeze_protocol_json_object,
    serialize_report,
)
from kamerton_canonical.runner.protocol.request_records import (
    ParsedRequest,
    RequestArtifactReference,
    parse_request,
)

from kamerton_triton import engine, optimizer
from kamerton_triton._internal import torch_backend
from kamerton_triton._internal.optimizer_device_adapter import (
    ParameterRegistrySource,
    TorchOptimizerDeviceOperations,
)
from kamerton_triton.configuration import (
    AdmittedConfiguration,
    LossIdentity,
    NumericDataType,
    OptimizerVariant,
)
from kamerton_triton.data_type import ElementDataType, TensorView
from kamerton_triton.runner._ordinary_artifacts import FORWARD_RESOURCE_BUDGET
from kamerton_triton.runner._ordinary_publication import ForwardPublication
from kamerton_triton.runner._producer_identity import producer_facts
from kamerton_triton.runner.training._train_admission import admit_train_step
from kamerton_triton.runner.training._train_inputs import (
    TrainingInputs,
    authenticate_training_inputs,
)
from kamerton_triton.runner.training.optimizer_state import compose_optimizer_state
from kamerton_triton.runner.training.training_step import (
    TrainingStepRequest,
    TrainingStepResult,
    compose_training_step,
)
from kamerton_triton.tensorpack import TensorRecord, encode, read_tensor_pack
from tests.engine.graph.graph_forward_test_support import (
    canonical_bfloat16_graph_backward_reference,
    canonical_bfloat16_graph_reference,
    graph_input,
    graph_target,
    torch_graph_backward_reference,
    torch_graph_reference,
)
from tests.optimizer.step import test_optimizer_step_triton as existing_optimizer
from tests.random_number_generation.initialization_authority_test_support import (
    initialization_configuration,
    initialization_input,
)
from tests.random_number_generation.parameter_initialization_test_support import (
    require_gpu_anchor,
    torch_engine_device,
)
from tests.runner.ordinary.forward.ordinary_forward_test_support import (
    backward_document,
    put_artifact,
)
from tests.runner.ordinary.train.ordinary_train_step_test_support import (
    configuration_for,
    put_payload,
    training_document,
)

pytestmark = pytest.mark.rocm


def _record(name: str, view: TensorView) -> TensorRecord:
    dtype = view.descriptor.element_dtype
    return TensorRecord(
        name,
        dtype,
        view.descriptor.shape_dimensions,
        b"".join(
            word.to_bytes(dtype.byte_count, "little")
            for word in torch_backend.iter_tensor_payload_bits(view)
        ),
    )


def _request(
    directory: Path,
    configuration: AdmittedConfiguration,
    parameters: engine.ParameterRegistry,
    sources: tuple[TensorView, TensorView],
    verb: str = "train-step",
) -> ParsedRequest:
    directory.mkdir(exist_ok=True)
    parameter_payload, _ = engine.capture_state(configuration, parameters)
    selected = configuration.optimizer_configuration
    assert selected is not None
    loss = configuration.require_workload(loss_required=True).loss_identity
    assert loss is not None
    dtype = configuration.execution_configuration.compute_data_type
    document = (
        backward_document(directory, loss=loss, dtype=dtype)
        if verb == "backward"
        else training_document(
            directory,
            dtype=dtype,
            loss=loss,
            variant=selected.optimizer_variant,
            parameter_payload=parameter_payload,
        )
    )
    replacements = {
        name: put_artifact(directory, name, (_record(name, view),))
        for name, view in zip(("input", "target"), sources, strict=True)
    }
    # Either verb consumes the same captured parameter bytes (train-step already wrote them).
    replacements["parameters"] = put_payload(directory, "parameters", parameter_payload)
    document["inputs"] = [
        replacements.get(reference["name"], reference)
        for reference in cast(list[dict[str, str]], document["inputs"])
    ]
    return parse_request(json.dumps(document).encode())


def _publish(request: ParsedRequest, directory: Path) -> dict[str, bytes]:
    """Run the real CLI without device doubles; return every published file by name."""

    path = directory / "request.json"
    path.write_bytes(request.canonical_json)
    report_path = directory / "outputs/report.json"
    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "kamerton_triton.runner",
            request.verb,
            "--request",
            str(path),
            "--report",
            str(report_path),
        ],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        capture_output=True,
        timeout=120,
        check=False,
    )
    assert process.returncode == 0, (
        process.stdout,
        process.stderr,
        report_path.read_bytes() if report_path.exists() else None,
    )
    assert process.stdout == b""
    return {entry.name: entry.read_bytes() for entry in (directory / "outputs").iterdir()}


def _decoded(published: dict[str, bytes]) -> dict[str, torch.Tensor]:
    """Decode the published backward records into host tensors of their stored types."""

    types = {ElementDataType.FP32: torch.float32, ElementDataType.BF16: torch.bfloat16}
    return {
        record.name: torch.frombuffer(
            bytearray(record.payload), dtype=types[record.element_data_type]
        ).reshape(record.shape)
        for name in ("backward_output.tpk", "gradient_snapshot.tpk")
        for record in read_tensor_pack(
            published[name], hashlib.sha256(published[name]).hexdigest(), FORWARD_RESOURCE_BUDGET
        ).records
    }


def _independent_graph(
    configuration: AdmittedConfiguration,
    parameters: engine.ParameterRegistry,
    sources: tuple[torch.Tensor, torch.Tensor],
    result: TrainingStepResult,
) -> None:
    bf16 = configuration.execution_configuration.compute_data_type is NumericDataType.BF16
    forward_reference = canonical_bfloat16_graph_reference if bf16 else torch_graph_reference
    backward_reference = (
        canonical_bfloat16_graph_backward_reference if bf16 else torch_graph_backward_reference
    )
    output = forward_reference(configuration, parameters, sources[0])
    backward = backward_reference(configuration, parameters, *sources)
    # The graph test's diagnostic tolerances, not TOL-001 limits.
    torch.testing.assert_close(
        torch_backend.logical_tensor(result.output), output, rtol=2.0e-5, atol=2.0e-6
    )
    for actual, expected in (
        (result.loss, backward.loss),
        (result.input_gradient, backward.input_gradient),
        *(
            (entry.tensor_view, backward.gradients[entry.name.canonical_name])
            for entry in result.gradient_registry
        ),
    ):
        torch.testing.assert_close(
            torch_backend.logical_tensor(actual), expected, rtol=2.0e-4, atol=2.0e-5
        )


def _independent_optimizer(
    configuration: AdmittedConfiguration,
    incoming: engine.ParameterRegistry,
    result: TrainingStepResult,
) -> None:
    # This independently checks optimizer arithmetic on actual native gradients,
    # not the separate whole-graph gradient-accuracy obligation above.
    parameters = {
        entry.name.canonical_name: existing_optimizer._array(entry.tensor_view)
        for entry in incoming
    }
    gradients = {
        entry.name.canonical_name: existing_optimizer._array(entry.tensor_view)
        for entry in result.gradient_registry
    }
    expected = existing_optimizer._canonical_step(configuration, parameters, gradients)
    for entry in result.parameters:
        np.testing.assert_array_equal(
            existing_optimizer._array(entry.tensor_view),
            expected.parameter_registry[entry.name.canonical_name],
        )
    existing_optimizer._assert_state_matches_canonical(
        result.optimizer_state, expected.optimizer_state
    )


def _native_payloads(
    configuration: AdmittedConfiguration, inputs: TrainingInputs, result: TrainingStepResult
) -> dict[str, bytes]:
    parameters, _ = engine.capture_state(configuration, result.parameters)
    state = optimizer.dump_state(
        configuration,
        ParameterRegistrySource(result.parameters),
        optimizer.OptimizerStateAndLedger(
            optimizer_state=result.optimizer_state,
            neuron_reset_generation_ledger=inputs.ledger,
        ),
        TorchOptimizerDeviceOperations(),
    )
    return {
        "output": encode((_record("output", result.output),), FORWARD_RESOURCE_BUDGET),
        "backward_output": encode(
            (_record("loss", result.loss), _record("input_gradient", result.input_gradient)),
            FORWARD_RESOURCE_BUDGET,
        ),
        "gradient_snapshot": encode(
            tuple(
                _record(entry.name.canonical_name, entry.tensor_view)
                for entry in result.gradient_registry
            ),
            FORWARD_RESOURCE_BUDGET,
        ),
        "next_parameters": parameters,
        "next_optimizer_state_tensorpack": state.payloads.state_tensorpack_bytes,
        "next_optimizer_state": state.payloads.descriptor_bytes,
        "next_neuron_reset_ledger": state.payloads.neuron_reset_generation_ledger_bytes,
    }


def _authenticate_publication(
    request: ParsedRequest, directory: Path, inputs: TrainingInputs, result: TrainingStepResult
) -> None:
    payload = (directory / "outputs/report.json").read_bytes()
    body = json.loads(payload)
    assert len(body["inputs"]) == 8
    references = tuple(RequestArtifactReference(**entry) for entry in body["outputs"])
    assert len(references) == 7
    assert tuple(entry.name for entry in references) == tuple(
        entry.name for entry in request.expected_outputs
    )
    provenance = body["provenance"]
    snapshot = provenance["snapshots"][0]
    source = {entry["name"]: entry for entry in body["inputs"]}
    assert snapshot["input_artifact_identities"] == [
        {key: value for key, value in source["input"].items() if key != "path"}
    ]
    assert snapshot["target_artifact_identity"] == {
        key: value for key, value in source["target"].items() if key != "path"
    }
    assert snapshot["producer_identity"] == producer_facts().producer
    assert snapshot["parameter_generation_id"] == inputs.parameters.parameter_generation_id
    assert snapshot["parameter_fingerprint_sha256"] == inputs.parameters.parameter_fingerprint
    assert provenance["source_state_configuration_sha256"] == inputs.descriptor.configuration_sha256
    transition = provenance["update_evidence"]
    assert transition["before"]["update_count"] == "0"
    assert transition["after"]["update_count"] == "1"
    assert (
        transition["after"]["parameter_generation_id"] == result.parameters.parameter_generation_id
    )
    assert (
        transition["before"]["parameter_generation_id"]
        != transition["after"]["parameter_generation_id"]
    )
    expected = EngineReport(
        contract_id=request.contract_id,
        request_id=request.request_id,
        request_sha256=request.request_sha256,
        verb="train-step",
        status="success",
        exit_code=0,
        requested_execution=request.requested_execution,
        resolved_execution=request.requested_execution,
        inputs=request.inputs,
        outputs=references,
        refusal=None,
        error=None,
        capabilities=None,
        provenance=freeze_protocol_json_object(provenance),
    )
    assert payload == serialize_report(expected)
    expected_payloads = _native_payloads(
        configuration_for(cast(dict[str, object], json.loads(request.canonical_json))),
        inputs,
        result,
    )
    for reference in (*request.inputs, *references):
        data = (directory / reference.path).read_bytes()
        assert reference.byte_count == str(len(data))
        assert reference.sha256 == hashlib.sha256(data).hexdigest()
        if reference.name in expected_payloads:
            assert data == expected_payloads[reference.name]
    assert {entry.name for entry in (directory / "outputs").iterdir()} == {
        "report.json",
        *(Path(reference.path).name for reference in references),
    }


@pytest.mark.parametrize(
    "dtype", [NumericDataType.FP32, NumericDataType.BF16], ids=["fp32", "bf16"]
)
@pytest.mark.parametrize("loss", list(LossIdentity), ids=["mse", "ce"])
@pytest.mark.parametrize("variant", list(OptimizerVariant), ids=["adamw32", "hybrid"])
class WhenTheOrdinaryInitialTrainStepExecutesOnGpu:
    def should_authenticate_seven_outputs_and_match_native_and_independent_results(
        self, tmp_path: Path, dtype: NumericDataType, loss: LossIdentity, variant: OptimizerVariant
    ) -> None:
        # Given: actual seed123 initialization, explicit initial state, and distinct real operands
        configuration = configuration_for(
            training_document(tmp_path, dtype=dtype, loss=loss, variant=variant)
        )
        anchor = require_gpu_anchor()
        parameters = engine.initialize(
            initialization_configuration(configuration),
            torch_engine_device(anchor),
            initialization_input=initialization_input(123),
        )
        device = torch_backend.logical_tensor(anchor).device
        input_tensor, input_view = graph_input(device)
        target_tensor, target_view = graph_target(loss, device)
        request = _request(tmp_path, configuration, parameters, (input_view, target_view))
        report_path = tmp_path / "outputs/report.json"
        publication = ForwardPublication(request.output_directory, tmp_path, report_path)
        admission = admit_train_step(request, tmp_path, publication)
        inputs = authenticate_training_inputs(request, admission, tmp_path)

        # When: the real CLI authenticates, loads, computes and publishes without device doubles
        _publish(request, tmp_path)

        # Then: exact process/native bytes and independently checked graph/optimizer results agree
        native = compose_training_step(
            TrainingStepRequest(
                configuration=configuration,
                parameters=parameters,
                optimizer_state=compose_optimizer_state(configuration, parameters),
                input_tensor=input_view,
                target=target_view,
                batch_identity=inputs.batch_identity,
                freeze_selection=inputs.freeze_selection,
            )
        )
        _independent_graph(configuration, parameters, (input_tensor, target_tensor), native)
        _independent_optimizer(configuration, parameters, native)
        _authenticate_publication(request, tmp_path, inputs, native)


@pytest.mark.parametrize(
    "dtype", [NumericDataType.FP32, NumericDataType.BF16], ids=["fp32", "bf16"]
)
@pytest.mark.parametrize("loss", list(LossIdentity), ids=["mse", "ce"])
class WhenTheOrdinaryBackwardExecutesOnGpu:
    def should_publish_train_steps_backward_records_and_match_independent_references(
        self, tmp_path: Path, dtype: NumericDataType, loss: LossIdentity
    ) -> None:
        # Given: the initial train-step test's seed123 parameters and distinct real operands
        configuration = configuration_for(training_document(tmp_path, dtype=dtype, loss=loss))
        anchor = require_gpu_anchor()
        parameters = engine.initialize(
            initialization_configuration(configuration),
            torch_engine_device(anchor),
            initialization_input=initialization_input(123),
        )
        device = torch_backend.logical_tensor(anchor).device
        input_tensor, input_view = graph_input(device)
        target_tensor, target_view = graph_target(loss, device)
        sources = (input_view, target_view)

        # When: both real CLIs authenticate, load, compute and publish over the same bytes
        published = {
            verb: _publish(
                _request(tmp_path / verb, configuration, parameters, sources, verb), tmp_path / verb
            )
            for verb in ("train-step", "backward")
        }

        # Then: backward publishes train-step's exact records, which match independent references
        for name in ("backward_output.tpk", "gradient_snapshot.tpk"):
            assert published["backward"][name] == published["train-step"][name], name
        snapshot = json.loads(published["backward"]["report.json"])["provenance"]["snapshots"][0]
        assert snapshot["producer_identity"] == producer_facts().producer
        assert snapshot["parameter_generation_id"] == snapshot["parameter_fingerprint_sha256"]
        reference = (
            canonical_bfloat16_graph_backward_reference
            if dtype is NumericDataType.BF16
            else torch_graph_backward_reference
        )(configuration, parameters, input_tensor, target_tensor)
        expected = {
            "loss": reference.loss,
            "input_gradient": reference.input_gradient,
            **reference.gradients,
        }
        actual = _decoded(published["backward"])
        assert set(actual) == set(expected)
        for name, value in expected.items():
            # The train-step test's graph diagnostic tolerances, not TOL-001 limits.
            torch.testing.assert_close(
                actual[name].to(value.device), value, rtol=2.0e-4, atol=2.0e-5
            )
