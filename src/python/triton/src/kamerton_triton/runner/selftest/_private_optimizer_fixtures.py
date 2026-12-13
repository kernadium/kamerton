"""Declared independent apply KAT vectors through Triton's actual owned optimizer device programs.

Every vector supplies its own retained starting state, gradient input and freeze
selection. Expected next state never drives another apply. This is not a newly
qualified continuous lifecycle or calibrated numerical comparison.
"""

from dataclasses import replace

from kamerton_canonical.optimizer.state_persistence.state_artifact import (
    decode_optimizer_state_artifact,
    payload_identity,
)
from kamerton_canonical.runner.protocol.artifact_identity import ArtifactReference
from kamerton_canonical.runner.protocol.protocol_records import decode_freeze_selection_json
from kamerton_canonical.runner.protocol.request_records import RequestedExecution

from kamerton_triton import engine, optimizer
from kamerton_triton._internal import forward_runtime
from kamerton_triton._internal.optimizer_device_adapter import (
    ParameterRegistrySource,
    TorchOptimizerDeviceOperations,
)
from kamerton_triton.configuration import AdmittedConfiguration
from kamerton_triton.data_type import TensorView
from kamerton_triton.kernels import KernelExecutionScope
from kamerton_triton.optimizer.persistence_codec import OptimizerStateArtifactPayloads
from kamerton_triton.tensorpack import TensorRecord, read_tensor_pack

from .._ordinary_artifacts import FORWARD_RESOURCE_BUDGET
from .._ordinary_execution import _bind_record
from .._state_configuration import target_configuration
from ..training._apply_gradient import _gradient_records
from ..training.optimizer_step import compose_optimizer_step
from ._private_fixture_comparisons import observations, optimizer_tolerance
from ._private_fixture_inputs import (
    PrivateFixtureInputs,
    request_reference,
    require_fixture_execution,
)
from ._private_fixture_records import NumericalFixtureRun

_STATE_ROLES = (
    "parameters",
    "optimizer_state_tensorpack",
    "optimizer_state",
    "neuron_reset_ledger",
)


def _load_optimizer_state(
    configuration: AdmittedConfiguration,
    parameters: engine.ParameterRegistry,
    source: dict[str, bytes],
    operations: TorchOptimizerDeviceOperations,
) -> optimizer.OptimizerStateAndLedger:
    return optimizer.load_state(
        configuration,
        ParameterRegistrySource(parameters),
        OptimizerStateArtifactPayloads(
            descriptor_bytes=source["optimizer_state"],
            state_tensorpack_bytes=source["optimizer_state_tensorpack"],
            neuron_reset_generation_ledger_bytes=source["neuron_reset_ledger"],
        ),
        payload_identity(source["optimizer_state"]),
        operations,
    )


def _restore_gradients(
    configuration: AdmittedConfiguration,
    parameters: engine.ParameterRegistry,
    anchor: TensorView,
    records: tuple[TensorRecord, ...],
    batch_identity: str,
) -> engine.GradientRegistry:
    by_name = {record.name: record for record in records}
    return engine.GradientRegistry.restore(
        parameters,
        tuple(
            (item.name.canonical_name, _bind_record(anchor, by_name[item.name.canonical_name]))
            for item in parameters
        ),
        configuration.configuration_sha256,
        KernelExecutionScope(batch_identity, parameters.parameter_generation_id),
    )


def _apply_vector(
    inputs: PrivateFixtureInputs,
    configuration: AdmittedConfiguration,
    references: dict[str, ArtifactReference],
    prefix: str,
) -> tuple[dict[str, bytes], tuple[str, str]]:
    source = {role: inputs.read(references[f"{prefix}_starting_{role}"]) for role in _STATE_ROLES}
    descriptor_reference = references[f"{prefix}_starting_optimizer_state"]
    descriptor = decode_optimizer_state_artifact(
        source["optimizer_state"],
        expected_byte_count=int(descriptor_reference.byte_count),
        expected_sha256=descriptor_reference.sha256,
    )
    artifact = engine.authenticate_graph_parameters(
        configuration, source["parameters"], references[f"{prefix}_starting_parameters"].sha256
    )
    # A declared starting checkpoint authenticates its transaction generation; no
    # fabricated ordinary producer report or expected next generation is adopted.
    artifact = replace(artifact, parameter_generation_id=descriptor.parameter_generation_id)
    gradient_reference = references[f"{prefix}_expected_gradient_snapshot"]
    records = _gradient_records(
        configuration,
        request_reference(gradient_reference, "gradient_snapshot"),
        inputs.read(gradient_reference),
    )
    freeze_reference = references[f"{prefix}_freeze_selection"]
    freeze = decode_freeze_selection_json(
        target_configuration(configuration).model_configuration,
        inputs.read(freeze_reference),
        expected_byte_count=int(freeze_reference.byte_count),
        expected_sha256=freeze_reference.sha256,
    )
    anchor = forward_runtime.create_device_anchor()
    parameters = engine.load_state(
        configuration,
        source["parameters"],
        artifact,
        engine.EngineDevice(anchor, forward_runtime.TorchEngineDeviceOperations()),
    ).parameters
    operations = TorchOptimizerDeviceOperations()
    loaded = _load_optimizer_state(configuration, parameters, source, operations)
    gradients = _restore_gradients(
        configuration, parameters, anchor, records, gradient_reference.sha256
    )
    next_parameters, next_state = compose_optimizer_step(
        configuration, parameters, gradients, loaded.optimizer_state, freeze_selection=freeze
    )
    if next_state.cohort_ages.update_count != int(prefix.removeprefix("apply")):
        raise RuntimeError("private python_triton apply did not advance its declared update count")
    parameter_payload, next_artifact = engine.capture_state(configuration, next_parameters)
    state = optimizer.dump_state(
        configuration,
        ParameterRegistrySource(next_parameters),
        optimizer.OptimizerStateAndLedger(
            optimizer_state=next_state,
            neuron_reset_generation_ledger=loaded.neuron_reset_generation_ledger,
        ),
        operations,
    ).payloads
    if (
        next_artifact.parameter_generation_id != next_state.parameter_generation_id
        or next_artifact.parameter_generation_id == parameters.parameter_generation_id
        or state.neuron_reset_generation_ledger_bytes != source["neuron_reset_ledger"]
    ):
        raise RuntimeError(
            "private python_triton apply did not capture one complete matching transaction"
        )
    return (
        {
            "parameters": parameter_payload,
            "optimizer_state_tensorpack": state.state_tensorpack_bytes,
            "optimizer_state": state.descriptor_bytes,
            "neuron_reset_ledger": state.neuron_reset_generation_ledger_bytes,
        },
        (parameters.parameter_generation_id, next_parameters.parameter_generation_id),
    )


def execute_optimizer_fixtures(
    inputs: PrivateFixtureInputs, execution: RequestedExecution, roster_id: str
) -> tuple[NumericalFixtureRun, ...]:
    require_fixture_execution(execution)
    if roster_id not in ("2a", "3"):
        raise ValueError("private python_triton fixture does not invent an optimizer variant")
    references = inputs.case_references(roster_id, execution.compute_dtype)
    configuration = inputs.configuration(references["configuration"], execution)
    template = inputs.template("optimizer_apply_kat", execution.compute_dtype)
    output = []
    for index in range(1, 5):
        prefix = f"apply{index:02d}"
        actual, generations = _apply_vector(inputs, configuration, references, prefix)
        expected = {role: inputs.read(references[f"{prefix}_next_{role}"]) for role in _STATE_ROLES}
        observed = tuple(
            observation
            for role in ("parameters", "optimizer_state_tensorpack")
            for observation in observations(
                read_tensor_pack(
                    actual[role], payload_identity(actual[role]).sha256, FORWARD_RESOURCE_BUDGET
                ).records,
                read_tensor_pack(
                    expected[role],
                    references[f"{prefix}_next_{role}"].sha256,
                    FORWARD_RESOURCE_BUDGET,
                ).records,
            )
        )
        tolerance = references[f"{prefix}_optimizer_tolerance"]
        output.append(
            NumericalFixtureRun(
                f"optimizer_apply_kat.{roster_id}.{prefix}",
                execution,
                template["input_sha256"],
                (
                    *(references[f"{prefix}_starting_{role}"].sha256 for role in _STATE_ROLES),
                    references[f"{prefix}_expected_gradient_snapshot"].sha256,
                    references[f"{prefix}_freeze_selection"].sha256,
                    references["configuration"].sha256,
                ),
                (tolerance.sha256,),
                observed,
                (optimizer_tolerance(inputs, tolerance),),
                tuple(actual.items()),
                tuple(expected.items()),
                generations,
            )
        )
    return tuple(output)
