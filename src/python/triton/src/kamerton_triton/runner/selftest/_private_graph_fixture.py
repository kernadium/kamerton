"""Retained graph case 1a on the actual python_triton-owned Triton forward/backward composition."""

import hashlib

from kamerton_canonical.runner.protocol.request_records import RequestedExecution

from kamerton_triton import engine
from kamerton_triton._internal import forward_runtime
from kamerton_triton.configuration import AdmittedConfiguration, LossIdentity
from kamerton_triton.data_type import ElementDataType
from kamerton_triton.engine import backward
from kamerton_triton.tensorpack import TensorRecord, encode, read_tensor_pack

from .._ordinary_artifacts import FORWARD_RESOURCE_BUDGET, source_record
from .._ordinary_execution import _bind_record, backward_payloads, output_record
from ._private_fixture_comparisons import graph_tolerance, observations
from ._private_fixture_inputs import (
    PrivateFixtureInputs,
    request_reference,
    require_fixture_execution,
)
from ._private_fixture_records import NumericalFixtureRun


def _forward_records(
    configuration: AdmittedConfiguration, forward: engine.ForwardResult
) -> tuple[TensorRecord, ...]:
    dtype = ElementDataType(configuration.execution_configuration.storage_data_type.value)
    name = (
        "prediction"
        if configuration.require_workload(loss_required=True).loss_identity
        is LossIdentity.MEAN_SQUARED_ERROR
        else "logits"
    )
    views = (
        *(
            (f"blocks.{index:08d}.next_residual_stream", block.next_residual_stream)
            for index, block in enumerate(forward.activation_cache.blocks)
        ),
        (name, forward.output),
    )
    return tuple(
        output_record(name, view, (view.descriptor.shape_dimensions, dtype)) for name, view in views
    )


def execute_graph_fixture(
    inputs: PrivateFixtureInputs, execution: RequestedExecution
) -> NumericalFixtureRun:
    require_fixture_execution(execution)
    references = inputs.case_references("1a", execution.compute_dtype)
    configuration = inputs.configuration(references["configuration"], execution)
    parameter_payload = inputs.read(references["initial_parameters"])
    artifact = engine.authenticate_graph_parameters(
        configuration, parameter_payload, references["initial_parameters"].sha256
    )
    source = source_record(
        configuration,
        request_reference(references["logical_input"], "input"),
        inputs.read(references["logical_input"]),
    )
    target = source_record(
        configuration,
        request_reference(references["logical_target"], "target"),
        inputs.read(references["logical_target"]),
    )
    batch = hashlib.sha256(
        (references["logical_input"].sha256 + references["logical_target"].sha256).encode()
    ).hexdigest()
    anchor = forward_runtime.create_device_anchor()
    parameters = engine.load_state(
        configuration,
        parameter_payload,
        artifact,
        engine.EngineDevice(anchor, forward_runtime.TorchEngineDeviceOperations()),
    ).parameters
    forward = engine.forward(
        configuration, parameters, _bind_record(anchor, source), batch_identity=batch
    )
    actual_forward = _forward_records(configuration, forward)
    backward_result = backward(configuration, parameters, forward, _bind_record(anchor, target))
    payloads = backward_payloads(
        configuration, backward_result, parameters.parameter_generation_id, batch
    )
    actual_backward = tuple(
        record
        for payload in payloads.values()
        for record in read_tensor_pack(
            payload, hashlib.sha256(payload).hexdigest(), FORWARD_RESOURCE_BUDGET
        ).records
    )
    expected_payloads = tuple(
        inputs.read(references[f"phase01_expected_{phase}"]) for phase in ("forward", "backward")
    )
    expected = tuple(
        read_tensor_pack(
            payload,
            references[f"phase01_expected_{phase}"].sha256,
            FORWARD_RESOURCE_BUDGET,
        ).records
        for phase, payload in zip(("forward", "backward"), expected_payloads, strict=True)
    )
    template = inputs.template("graph_case1a_forward_backward", execution.compute_dtype)
    tolerances = tuple(
        references[f"phase01_{phase}_tolerance"] for phase in ("forward", "backward")
    )
    return NumericalFixtureRun(
        "graph_case1a_forward_backward",
        execution,
        template["input_sha256"],
        tuple(
            references[role].sha256
            for role in ("configuration", "initial_parameters", "logical_input", "logical_target")
        ),
        tuple(reference.sha256 for reference in tolerances),
        (*observations(actual_forward, expected[0]), *observations(actual_backward, expected[1])),
        tuple(graph_tolerance(inputs, reference) for reference in tolerances),
        actual_graph_payloads=(
            encode(actual_forward, FORWARD_RESOURCE_BUDGET),
            encode(actual_backward, FORWARD_RESOURCE_BUDGET),
        ),
        expected_graph_payloads=expected_payloads,
    )
