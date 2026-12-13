"""Shared-representation authentication for python_triton optimizer persistence."""

from dataclasses import dataclass
from typing import Never, final

from kamerton_canonical.configuration import (
    ParameterShapePlan as CanonicalParameterShapePlan,
)
from kamerton_canonical.configuration import (
    model_sha256,
)
from kamerton_canonical.configuration import (
    parse_configuration as parse_canonical_configuration,
)
from kamerton_canonical.configuration import (
    plan_parameter_shapes as plan_canonical_parameter_shapes,
)
from kamerton_canonical.configuration import (
    validate_configuration as validate_canonical_configuration,
)
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    NeuronResetGenerationLedger,
    decode_neuron_reset_generation_ledger,
)
from kamerton_canonical.optimizer.state_persistence.state_artifact import PayloadIdentity
from kamerton_python_shared.optimizer.checkpoint.records import (
    OptimizerStateArtifactPayloads,
    decode_persisted_descriptor,
    require_persisted_ledger_identity,
    require_persisted_state_owner,
    snapshot_artifact_payloads,
    snapshot_payload_identity,
)

from kamerton_triton.configuration import (
    AdmittedConfiguration,
    OptimizerConfiguration,
    ParameterShapePlan,
    plan_parameter_shapes,
)
from kamerton_triton.tensorpack import (
    ResourceBudget,
    TensorPackFormatError,
    TensorRecord,
    read_tensor_pack,
)

from .errors import OptimizerStateError, OptimizerStateErrorCode
from .inventory import OptimizerStateInventory, build_state_inventory
from .ports import OptimizerParameterSnapshot, OptimizerParameterSource
from .state_factory import _parameter_source_reader, _reauthenticate_configuration
from .state_identity import OptimizerStateIdentity, require_compatible_identity, state_identity
from .state_record_validation import optimizer_state_resource_budget, validate_state_records


@final
@dataclass(frozen=True, slots=True)
class PersistenceContext:
    """Bind one authenticated local state inventory to shared wire representation."""

    configuration: AdmittedConfiguration
    optimizer: OptimizerConfiguration
    parameter_plan: ParameterShapePlan
    inventory: OptimizerStateInventory
    parameters: OptimizerParameterSnapshot
    canonical_parameter_plan: CanonicalParameterShapePlan
    resource_budget: ResourceBudget
    model_sha256: str
    identity: OptimizerStateIdentity


def _refuse(code: OptimizerStateErrorCode, message: str) -> Never:
    raise OptimizerStateError(code, message)


def persistence_context(
    configuration: AdmittedConfiguration,
    parameter_source: OptimizerParameterSource,
) -> PersistenceContext:
    """Reauthenticate local and shared views of one exact persistence inventory."""

    admitted, optimizer = _reauthenticate_configuration(configuration)
    parameter_plan = plan_parameter_shapes(admitted.model_configuration)
    inventory = build_state_inventory(
        admitted.model_configuration,
        parameter_plan,
        optimizer.optimizer_variant,
    )
    parameters = _parameter_source_reader.read_source(parameter_source, parameter_plan)
    try:
        payload = admitted.serialize()
        parsed = parse_canonical_configuration(
            payload,
            expected_byte_count=len(payload),
            expected_sha256=admitted.configuration_sha256,
        )
        canonical_configuration = validate_canonical_configuration(parsed)
        canonical_optimizer = canonical_configuration.optimizer_configuration
        if (
            canonical_optimizer is None
            or canonical_optimizer.optimizer_variant != optimizer.optimizer_variant.wire_value
        ):
            _refuse(
                OptimizerStateErrorCode.INVALID_CONFIGURATION,
                "optimizer persistence configuration differs from the shared representation",
            )
        canonical_plan = plan_canonical_parameter_shapes(
            canonical_configuration.model_configuration
        )
        budget = optimizer_state_resource_budget(inventory)
    except OptimizerStateError:
        raise
    except (CanonicalReferenceError, MemoryError, TensorPackFormatError) as error:
        raise OptimizerStateError(
            OptimizerStateErrorCode.EXTENT_UNREPRESENTABLE,
            "optimizer persistence inventory is not representable",
        ) from error
    return PersistenceContext(
        admitted,
        optimizer,
        parameter_plan,
        inventory,
        parameters,
        canonical_plan,
        budget,
        model_sha256(canonical_configuration.model_configuration),
        state_identity(admitted),
    )


def validate_records(
    context: PersistenceContext,
    records: tuple[TensorRecord, ...],
) -> None:
    """Validate local TensorPack records against the engine-owned OPT-STATE-001 rules."""

    validate_state_records(context.inventory, records)


def snapshot_payloads(
    value: object,
    *,
    resource_budget: ResourceBudget | None = None,
) -> OptimizerStateArtifactPayloads:
    """Use the family's exact payload snapshot while retaining this engine's typed refusal."""

    return snapshot_artifact_payloads(
        value,
        OptimizerStateError,
        OptimizerStateErrorCode.INVALID_ARTIFACT,
        state_resource_budget=resource_budget,
    )


def state_tensorpack_budget(configuration: AdmittedConfiguration) -> ResourceBudget:
    """Derive the existing native inventory bound before constructing/snapshotting payloads."""
    admitted, optimizer = _reauthenticate_configuration(configuration)
    return optimizer_state_resource_budget(
        build_state_inventory(
            admitted.model_configuration,
            plan_parameter_shapes(admitted.model_configuration),
            optimizer.optimizer_variant,
        )
    )


def snapshot_identity(value: object) -> PayloadIdentity:
    """Use the family's exact descriptor snapshot while retaining this engine's typed refusal."""

    return snapshot_payload_identity(
        value, OptimizerStateError, OptimizerStateErrorCode.INVALID_ARTIFACT
    )


def decode_payloads(
    context: PersistenceContext,
    payloads: OptimizerStateArtifactPayloads,
    descriptor_identity: PayloadIdentity,
) -> tuple[tuple[TensorRecord, ...], NeuronResetGenerationLedger, OptimizerStateIdentity]:
    """Authenticate all three artifact members before any device upload."""

    try:
        descriptor, identity = decode_persisted_descriptor(
            payloads.descriptor_bytes, descriptor_identity, OptimizerStateIdentity
        )
        require_compatible_identity(identity, context.identity)
        require_persisted_state_owner(
            descriptor,
            context.optimizer.optimizer_variant.wire_value,
            context.parameters.parameter_generation_id,
            lambda message: OptimizerStateError(OptimizerStateErrorCode.INVALID_ARTIFACT, message),
        )
        if len(payloads.state_tensorpack_bytes) != descriptor.state_tensorpack.byte_count:
            _refuse(
                OptimizerStateErrorCode.INVALID_ARTIFACT,
                "optimizer artifact member identity mismatch",
            )
        require_persisted_ledger_identity(
            payloads.neuron_reset_generation_ledger_bytes,
            descriptor.neuron_reset_generation_ledger,
            lambda message: OptimizerStateError(OptimizerStateErrorCode.INVALID_ARTIFACT, message),
        )
        tensorpack = read_tensor_pack(
            payloads.state_tensorpack_bytes,
            descriptor.state_tensorpack.sha256,
            context.resource_budget,
        )
        validate_records(context, tensorpack.records)
        ledger = decode_neuron_reset_generation_ledger(
            context.canonical_parameter_plan,
            payloads.neuron_reset_generation_ledger_bytes,
        )
        return tensorpack.records, ledger, identity
    except OptimizerStateError:
        raise
    except (CanonicalReferenceError, MemoryError, TensorPackFormatError) as error:
        raise OptimizerStateError(
            OptimizerStateErrorCode.INVALID_ARTIFACT,
            "optimizer artifact authentication failed",
        ) from error


__all__ = [
    "OptimizerStateArtifactPayloads",
    "PersistenceContext",
    "decode_payloads",
    "persistence_context",
    "snapshot_identity",
    "snapshot_payloads",
    "validate_records",
]
