"""Canonical runner composition for optimizer transactions and operation candidates."""

import hashlib
from collections.abc import Mapping
from dataclasses import replace
from typing import NotRequired, TypedDict, Unpack

from ...configuration import (
    ModelConfiguration,
    OptimizerConfiguration,
    ParameterShapePlan,
    derive_optimizer_state_compatibility,
    plan_parameter_shapes,
)
from ...data_type import FloatTensor, ParameterMap
from ...diagnostics.elementary_envelope import ElementaryEnvelopeCatalog
from ...diagnostics.tolerance_calibration import CalibratedToleranceScope
from ...diagnostics.tolerance_comparison import ToleranceComparisonResult
from ...diagnostics.tolerance_resolution import ElementaryRouteBinding
from ...optimizer.neuron_reset import neuron_reset as optimizer_neuron_reset_core
from ...optimizer.neuron_reset.neuron_reset import (
    NeuronResetRequest,
    NeuronResetResult,
    OptimizerNeuronResetPorts,
)
from ...optimizer.ports import OptimizerResetMaterialError
from ...optimizer.state_persistence import state_codec as optimizer_state_codec_core
from ...optimizer.state_persistence.state_artifact import (
    PayloadIdentity,
    decode_optimizer_state_artifact,
)
from ...optimizer.state_persistence.state_codec import (
    OptimizerStateAndLedger,
    OptimizerStateArtifactPayloads,
    OptimizerStateBindings,
)
from ...optimizer.tolerance import tolerance as optimizer_tolerance_core
from ...optimizer.tolerance import tolerance_comparison as optimizer_tolerance_comparison_core
from ...optimizer.tolerance.tolerance_types import (
    OptimizerApplyToleranceAsset,
    OptimizerToleranceInputs,
)
from ...optimizer.update import core as optimizer_core
from ...optimizer.update.core import OptimizerState, OptimizerStepRequest, OptimizerStepResult
from ...optimizer.update.transaction_generation import OptimizerPhaseContext
from . import neuron_reset_event_replay as neuron_reset_event_replay_core
from . import optimizer_reset_material as optimizer_reset_material_runner
from .neuron_reset_adoption import (
    NeuronResetAdoptionPorts,
    _validate_neuron_reset_adoption_ports,
    validate_and_adopt_neuron_reset_candidate,
)
from .optimizer_registry_adapter import canonical_optimizer_parameter_registry_port
from .optimizer_reset_material import OptimizerResetAuthority


class _RunnerComparisonArguments(TypedDict):
    graph: ModelConfiguration
    optimizer: OptimizerConfiguration
    golden: OptimizerStepResult
    candidate: OptimizerStepResult
    asset: OptimizerApplyToleranceAsset
    route_bindings: tuple[ElementaryRouteBinding, ...]
    envelope_catalog: ElementaryEnvelopeCatalog
    calibrated_scope: NotRequired[CalibratedToleranceScope | None]


class _LoadOptimizerStateArguments(TypedDict):
    configuration_payload: bytes
    configuration_byte_count: int
    configuration_digest: str
    parameter_registry: Mapping[str, FloatTensor]
    payloads: OptimizerStateArtifactPayloads
    descriptor_identity: PayloadIdentity


def optimizer_phase_context(
    configuration_digest: str, logical_input_payload: bytes, logical_target_payload: bytes
) -> OptimizerPhaseContext:
    """Capture original logical content before execution rounding, independent of role spelling.

    The runner supplies already-admitted logical artifacts. Only outer transport role/path are
    excluded. Every original TensorPack byte, including its inner tensor name, remains bound.
    """

    for payload in (logical_input_payload, logical_target_payload):
        if type(payload) is not bytes or not payload:
            raise OptimizerResetMaterialError("phase artifacts must be nonempty exact bytes")
    return OptimizerPhaseContext(
        configuration_sha256=configuration_digest,
        input_sha256=hashlib.sha256(logical_input_payload).hexdigest(),
        target_sha256=hashlib.sha256(logical_target_payload).hexdigest(),
    )


def _parameter_plan(
    graph_configuration: ModelConfiguration,
) -> ParameterShapePlan:
    return plan_parameter_shapes(graph_configuration)


def _snapshot_neuron_reset_request(value: object) -> NeuronResetRequest:
    if type(value) is not NeuronResetRequest:
        raise OptimizerResetMaterialError("request must be an exact NeuronResetRequest")
    try:
        return replace(value)
    except AttributeError as error:
        raise OptimizerResetMaterialError(
            "request must be a complete NeuronResetRequest"
        ) from error


def validate_optimizer_state(
    *,
    graph_configuration: ModelConfiguration,
    optimizer_configuration: OptimizerConfiguration,
    parameter_registry: Mapping[str, FloatTensor],
    optimizer_state: OptimizerState,
) -> tuple[ParameterMap, ParameterMap]:
    """Validate optimizer state through the runner-selected canonical registry adapter."""

    return optimizer_core.validate_optimizer_state(
        parameter_plan=_parameter_plan(graph_configuration),
        optimizer_configuration=optimizer_configuration,
        parameter_registry=parameter_registry,
        optimizer_state=optimizer_state,
        parameter_registry_port=canonical_optimizer_parameter_registry_port(),
    )


def create_state(
    *,
    graph_configuration: ModelConfiguration,
    optimizer_configuration: OptimizerConfiguration,
    parameter_registry: Mapping[str, FloatTensor],
) -> OptimizerState:
    """Create optimizer state through the runner-selected canonical registry adapter."""

    return optimizer_core.create_state(
        parameter_plan=_parameter_plan(graph_configuration),
        optimizer_configuration=optimizer_configuration,
        parameter_registry=parameter_registry,
        parameter_registry_port=canonical_optimizer_parameter_registry_port(),
    )


def apply_step(
    *,
    graph_configuration: ModelConfiguration,
    optimizer_configuration: OptimizerConfiguration,
    request: OptimizerStepRequest,
    high_precision_between_stores: bool = False,
) -> OptimizerStepResult:
    """Apply one step through the runner-selected canonical registry adapter."""

    return optimizer_core.apply_step(
        parameter_plan=_parameter_plan(graph_configuration),
        optimizer_configuration=optimizer_configuration,
        request=request,
        parameter_registry_port=canonical_optimizer_parameter_registry_port(),
        high_precision_between_stores=high_precision_between_stores,
    )


def _optimizer_state_bindings(
    configuration_payload: bytes,
    configuration_byte_count: int,
    configuration_digest: str,
    parameter_registry: Mapping[str, FloatTensor],
) -> OptimizerStateBindings:
    configuration_record = optimizer_reset_material_runner._training_configuration(
        configuration_payload, configuration_byte_count, configuration_digest
    )
    graph_configuration = configuration_record.model_configuration
    optimizer_configuration = configuration_record.optimizer_configuration
    if optimizer_configuration is None:
        raise AssertionError("training configuration authentication lost optimizer state")
    return OptimizerStateBindings(
        parameter_plan=_parameter_plan(graph_configuration),
        optimizer_configuration=optimizer_configuration,
        optimizer_state_compatibility=derive_optimizer_state_compatibility(configuration_record),
        configuration_digest=configuration_digest,
        parameter_registry=parameter_registry,
        parameter_registry_port=canonical_optimizer_parameter_registry_port(),
    )


def load_optimizer_state(
    **arguments: Unpack[_LoadOptimizerStateArguments],
) -> OptimizerStateAndLedger:
    """Compose complete configuration and live storage authority for optimizer load."""

    if frozenset(arguments) != frozenset(_LoadOptimizerStateArguments.__required_keys__):
        raise OptimizerResetMaterialError("optimizer load arguments are incomplete or unknown")
    configuration_payload = arguments["configuration_payload"]
    configuration_byte_count = arguments["configuration_byte_count"]
    configuration_digest = arguments["configuration_digest"]
    parameter_registry = arguments["parameter_registry"]
    payloads = arguments["payloads"]
    descriptor_identity = arguments["descriptor_identity"]
    if type(descriptor_identity) is not PayloadIdentity:
        raise OptimizerResetMaterialError("descriptor_identity must be an exact PayloadIdentity")
    try:
        descriptor_identity = replace(descriptor_identity)
    except AttributeError as error:
        raise OptimizerResetMaterialError(
            "descriptor_identity must be a complete PayloadIdentity"
        ) from error
    if type(payloads) is not OptimizerStateArtifactPayloads:
        raise OptimizerResetMaterialError(
            "payloads must be an exact OptimizerStateArtifactPayloads"
        )
    try:
        payloads = replace(payloads)
    except AttributeError as error:
        raise OptimizerResetMaterialError(
            "payloads must be a complete OptimizerStateArtifactPayloads"
        ) from error
    decode_optimizer_state_artifact(
        payloads.descriptor_bytes,
        expected_byte_count=descriptor_identity.byte_count,
        expected_sha256=descriptor_identity.sha256,
    )
    return optimizer_state_codec_core.load_state(
        bindings=_optimizer_state_bindings(
            configuration_payload,
            configuration_byte_count,
            configuration_digest,
            parameter_registry,
        ),
        payloads=payloads,
        descriptor_byte_count=descriptor_identity.byte_count,
        descriptor_sha256=descriptor_identity.sha256,
    )


def dump_optimizer_state(
    *,
    configuration_payload: bytes,
    configuration_byte_count: int,
    configuration_digest: str,
    parameter_registry: Mapping[str, FloatTensor],
    candidate: OptimizerStateAndLedger,
) -> OptimizerStateArtifactPayloads:
    """Compose complete configuration and live storage authority for optimizer dump."""

    return optimizer_state_codec_core.dump_state(
        bindings=_optimizer_state_bindings(
            configuration_payload,
            configuration_byte_count,
            configuration_digest,
            parameter_registry,
        ),
        candidate=candidate,
    )


def reset_neurons(
    *,
    authority: OptimizerResetAuthority,
    current: tuple[Mapping[str, FloatTensor], OptimizerState],
    request: NeuronResetRequest,
) -> NeuronResetResult:
    """Compose both canonical providers for one atomic neuron reset transaction."""

    request = _snapshot_neuron_reset_request(request)
    authority = optimizer_reset_material_runner._snapshot_authority(authority)
    configuration_record = optimizer_reset_material_runner._training_configuration(
        authority.configuration_payload,
        authority.configuration_byte_count,
        request.configuration_digest,
    )
    graph_configuration = configuration_record.model_configuration
    optimizer_configuration = configuration_record.optimizer_configuration
    if optimizer_configuration is None:
        raise AssertionError("training configuration authentication lost optimizer state")
    parameter_registry_port = canonical_optimizer_parameter_registry_port()
    return optimizer_neuron_reset_core.reset_neurons(
        parameter_plan=_parameter_plan(graph_configuration),
        optimizer_configuration=optimizer_configuration,
        current=current,
        request=request,
        ports=OptimizerNeuronResetPorts(
            parameter_registry_port=parameter_registry_port,
            reset_material_provider=optimizer_reset_material_runner.canonical_optimizer_reset_material_provider(
                authority=authority,
            ),
        ),
    )


def reset_neurons_and_adopt(
    *,
    authority: OptimizerResetAuthority,
    current: tuple[Mapping[str, FloatTensor], OptimizerState],
    request: NeuronResetRequest,
    adoption_ports: NeuronResetAdoptionPorts,
) -> NeuronResetResult:
    """Build, validate, and atomically adopt one complete reset candidate."""

    adoption_ports = _validate_neuron_reset_adoption_ports(adoption_ports)
    candidate = reset_neurons(
        authority=authority,
        current=current,
        request=request,
    )
    return validate_and_adopt_neuron_reset_candidate(candidate, adoption_ports)


def zero_optimizer_tolerance_inputs(
    graph: ModelConfiguration,
) -> OptimizerToleranceInputs:
    """Compose canonical optimizer metadata for exact-zero tolerance inputs."""

    return optimizer_tolerance_core.zero_optimizer_tolerance_inputs(_parameter_plan(graph))


def derive_optimizer_apply_tolerance_asset(
    graph: ModelConfiguration,
    optimizer: OptimizerConfiguration,
    request: OptimizerStepRequest,
    inputs: OptimizerToleranceInputs,
) -> OptimizerApplyToleranceAsset:
    """Compose canonical optimizer metadata for one tolerance derivation."""

    return optimizer_tolerance_core.derive_optimizer_apply_tolerance_asset(
        _parameter_plan(graph),
        optimizer,
        request,
        inputs,
        parameter_registry_port=canonical_optimizer_parameter_registry_port(),
    )


def compare_optimizer_apply(
    **arguments: Unpack[_RunnerComparisonArguments],
) -> ToleranceComparisonResult:
    """Compose canonical optimizer metadata for one complete tolerance comparison."""

    return optimizer_tolerance_comparison_core.compare_optimizer_apply(
        **_optimizer_comparison_arguments(arguments)
    )


def compare_optimizer_apply_roles(
    **arguments: Unpack[_RunnerComparisonArguments],
) -> optimizer_tolerance_comparison_core.OptimizerApplyRoleComparison:
    """Compose the same metadata for explicitly non-acceptance partial diagnostics."""
    return optimizer_tolerance_comparison_core.compare_optimizer_apply_roles(
        **_optimizer_comparison_arguments(arguments)
    )


def _optimizer_comparison_arguments(
    arguments: _RunnerComparisonArguments,
) -> optimizer_tolerance_comparison_core.OptimizerApplyComparisonArguments:
    return {
        "parameter_plan": _parameter_plan(arguments["graph"]),
        "calibrated_scope": arguments.get("calibrated_scope"),
        "optimizer": arguments["optimizer"],
        "golden": arguments["golden"],
        "candidate": arguments["candidate"],
        "asset": arguments["asset"],
        "route_bindings": arguments["route_bindings"],
        "envelope_catalog": arguments["envelope_catalog"],
        "parameter_registry_port": canonical_optimizer_parameter_registry_port(),
    }


def verify_neuron_reset_event_replay(
    *,
    authority: OptimizerResetAuthority,
    current: tuple[Mapping[str, FloatTensor], OptimizerState],
    pre_state_request: NeuronResetRequest,
    expected_result: NeuronResetResult,
) -> None:
    """Replay neuron reset through the same explicit runner-selected providers."""

    pre_state_request = _snapshot_neuron_reset_request(pre_state_request)
    authority = optimizer_reset_material_runner._snapshot_authority(authority)
    configuration_record = optimizer_reset_material_runner._training_configuration(
        authority.configuration_payload,
        authority.configuration_byte_count,
        pre_state_request.configuration_digest,
    )
    graph_configuration = configuration_record.model_configuration
    optimizer_configuration = configuration_record.optimizer_configuration
    if optimizer_configuration is None:
        raise AssertionError("training configuration authentication lost optimizer state")
    neuron_reset_event_replay_core.verify_neuron_reset_event_replay(
        graph_configuration=graph_configuration,
        optimizer_configuration=optimizer_configuration,
        context=neuron_reset_event_replay_core._ReplayContext(
            *current,
            (
                canonical_optimizer_parameter_registry_port(),
                optimizer_reset_material_runner.canonical_optimizer_reset_material_provider(
                    authority=authority,
                ),
            ),
        ),
        pre_state_request=pre_state_request,
        expected_result=expected_result,
    )


__all__ = [
    "apply_step",
    "canonical_optimizer_parameter_registry_port",
    "compare_optimizer_apply",
    "compare_optimizer_apply_roles",
    "create_state",
    "derive_optimizer_apply_tolerance_asset",
    "dump_optimizer_state",
    "load_optimizer_state",
    "reset_neurons",
    "reset_neurons_and_adopt",
    "validate_optimizer_state",
    "verify_neuron_reset_event_replay",
    "zero_optimizer_tolerance_inputs",
]
