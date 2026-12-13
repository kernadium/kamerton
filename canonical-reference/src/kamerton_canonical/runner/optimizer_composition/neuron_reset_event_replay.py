"""Strict neuron-reset-event admission and deterministic transaction replay."""

from collections.abc import Mapping
from dataclasses import dataclass, replace

from ...configuration import ModelConfiguration, OptimizerConfiguration, plan_parameter_shapes
from ...data_type import FloatTensor
from ...errors import CanonicalReferenceError
from ...optimizer.neuron_reset.neuron_reset import (
    NeuronResetRequest,
    NeuronResetResult,
    OptimizerNeuronResetPorts,
    reset_neurons,
)
from ...optimizer.neuron_reset.neuron_reset_event import decode_neuron_reset_event
from ...optimizer.ports import OptimizerParameterRegistryPort, OptimizerResetMaterialProviderPort
from ...optimizer.update.core import OptimizerState
from ..artifacts.artifact_records import optimizer_state_records, parameter_records

type _ReplayPorts = tuple[OptimizerParameterRegistryPort, OptimizerResetMaterialProviderPort]


@dataclass(frozen=True, slots=True)
class _ReplayContext:
    parameter_registry: Mapping[str, FloatTensor]
    optimizer_state: OptimizerState
    ports: _ReplayPorts


def _require_equal(actual: object, expected: object, role: str) -> None:
    if actual != expected:
        raise CanonicalReferenceError(f"neuron reset replay {role} mismatch")


def verify_neuron_reset_event_replay(
    *,
    graph_configuration: ModelConfiguration,
    optimizer_configuration: OptimizerConfiguration,
    context: _ReplayContext,
    pre_state_request: NeuronResetRequest,
    expected_result: NeuronResetResult,
) -> None:
    """Replay an exact pre-state request and require byte-identical event and post artifacts."""

    if type(pre_state_request) is not NeuronResetRequest:
        raise CanonicalReferenceError("pre_state_request must be an exact NeuronResetRequest")
    if type(expected_result) is not NeuronResetResult:
        raise CanonicalReferenceError("expected_result must be an exact NeuronResetResult")
    try:
        pre_state_request = replace(pre_state_request)
        expected_result = replace(expected_result)
    except AttributeError as error:
        raise CanonicalReferenceError(
            "neuron reset replay inputs must be complete exact records"
        ) from error
    parameter_registry_port, reset_material_provider = context.ports
    decoded_event = decode_neuron_reset_event(
        graph_configuration,
        expected_result.event_payload,
        parameter_seed_identity=pre_state_request.parameter_seed_identity,
        expected_byte_count=len(expected_result.event_payload),
        expected_sha256=expected_result.event_sha256,
    )
    _require_equal(decoded_event, expected_result.event, "typed event")
    replayed = reset_neurons(
        parameter_plan=plan_parameter_shapes(graph_configuration),
        optimizer_configuration=optimizer_configuration,
        current=(context.parameter_registry, context.optimizer_state),
        request=pre_state_request,
        ports=OptimizerNeuronResetPorts(
            parameter_registry_port=parameter_registry_port,
            reset_material_provider=reset_material_provider,
        ),
    )
    _require_equal(replayed.event_payload, expected_result.event_payload, "event bytes")
    _require_equal(replayed.event_sha256, expected_result.event_sha256, "event digest")
    _require_equal(
        parameter_records(graph_configuration, replayed.parameter_registry),
        parameter_records(graph_configuration, expected_result.parameter_registry),
        "parameter bytes",
    )
    _require_equal(
        replayed.optimizer_state.optimizer_variant,
        expected_result.optimizer_state.optimizer_variant,
        "optimizer variant",
    )
    _require_equal(
        replayed.optimizer_state.parameter_generation_id,
        expected_result.optimizer_state.parameter_generation_id,
        "parameter generation",
    )
    _require_equal(
        optimizer_state_records(graph_configuration, replayed.optimizer_state),
        optimizer_state_records(graph_configuration, expected_result.optimizer_state),
        "optimizer-state bytes",
    )
    _require_equal(
        replayed.neuron_reset_generation_ledger_payload,
        expected_result.neuron_reset_generation_ledger_payload,
        "ledger bytes",
    )
    _require_equal(
        replayed.neuron_reset_generation_ledger_sha256,
        expected_result.neuron_reset_generation_ledger_sha256,
        "ledger digest",
    )
    _require_equal(
        replayed.neuron_reset_generation_ledger,
        expected_result.neuron_reset_generation_ledger,
        "typed ledger",
    )
