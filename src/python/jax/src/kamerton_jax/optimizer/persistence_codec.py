"""Shared-representation authentication for python_jax optimizer persistence."""

from collections.abc import Mapping
from dataclasses import dataclass
from io import BytesIO
from typing import Literal, Never, final

from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    NeuronResetGenerationLedger,
    decode_neuron_reset_generation_ledger,
)
from kamerton_canonical.optimizer.state_persistence.state_artifact import PayloadIdentity
from kamerton_python_shared.data_type.artifact_budgets import record_budget
from kamerton_python_shared.optimizer.checkpoint.records import (
    OptimizerStateArtifactPayloads,
    decode_persisted_descriptor,
    require_persisted_ledger_identity,
    require_persisted_state_owner,
    require_persisted_tensor_inventory,
    snapshot_artifact_payloads,
    snapshot_payload_identity,
)
from kamerton_python_shared.optimizer.state.persisted_values import (
    validate_beta_product,
    validate_binary32_moment,
    validate_blockwise_moment,
)

from kamerton_jax.configuration import (
    ConfigurationError,
    ConfigurationRecord,
    OptimizerConfiguration,
    ParameterShapePlan,
    plan_parameter_shapes,
)
from kamerton_jax.tensorpack import (
    TensorDType,
    TensorPackFormatError,
    TensorPackResourceBudget,
    TensorRecord,
    read_tensor_pack,
)

from .errors import OptimizerStateError, OptimizerStateErrorCode
from .inventory import MomentInventory, OptimizerStateInventory, build_state_inventory
from .ports import OptimizerParameterSnapshot, OptimizerParameterSource
from .state_factory import _parameter_source_reader, _reauthenticate_configuration
from .state_identity import OptimizerStateIdentity, require_compatible_identity, state_identity

type _MomentRole = Literal["first_moment", "second_moment"]
_UPDATE_COUNT_RECORD_NAME = "optimizer_state.update_count"
_UINT64_BYTE_COUNT = 8


def optimizer_state_resource_budget(
    inventory: OptimizerStateInventory,
) -> TensorPackResourceBudget:
    """Derive the exact TensorPack wire budget from the authenticated local inventory.

    JAX's shared ``StateTensorSpecFields`` carries ``element_dtype.byte_count`` rather than
    ``element_byte_count`` and ``optimizer_record_budget`` is designated only for
    ``python_iree``, so this adapter projects directly into ``record_budget``.
    """

    return record_budget(
        (
            *(
                (spec.canonical_name, spec.element_dtype.byte_count, spec.shape.dimensions)
                for spec in inventory.tensor_specs()
            ),
            (_UPDATE_COUNT_RECORD_NAME, _UINT64_BYTE_COUNT, ()),
        )
    )


@final
@dataclass(frozen=True, slots=True)
class PersistenceContext:
    """Bind one authenticated local state inventory to the shared wire representation."""

    configuration: ConfigurationRecord
    configuration_sha256: str
    optimizer: OptimizerConfiguration
    parameter_plan: ParameterShapePlan
    inventory: OptimizerStateInventory
    parameters: OptimizerParameterSnapshot
    resource_budget: TensorPackResourceBudget


def _refuse(code: OptimizerStateErrorCode, message: str) -> Never:
    raise OptimizerStateError(code, message)


def persistence_context(
    configuration: ConfigurationRecord,
    parameter_source: OptimizerParameterSource,
) -> PersistenceContext:
    """Reauthenticate one exact configuration, inventory, and parameter generation."""

    admitted, optimizer, configuration_sha256 = _reauthenticate_configuration(configuration)
    try:
        parameter_plan = plan_parameter_shapes(admitted.model_configuration)
        inventory = build_state_inventory(
            admitted.model_configuration,
            parameter_plan,
            optimizer.optimizer_variant,
        )
        resource_budget = optimizer_state_resource_budget(inventory)
    except OptimizerStateError:
        raise
    except (
        CanonicalReferenceError,
        ConfigurationError,
        MemoryError,
        TypeError,
        ValueError,
    ) as error:
        raise OptimizerStateError(
            OptimizerStateErrorCode.EXTENT_UNREPRESENTABLE,
            "optimizer persistence inventory is not representable",
        ) from error
    parameters = _parameter_source_reader.read_source(parameter_source, parameter_plan)
    return PersistenceContext(
        admitted,
        configuration_sha256,
        optimizer,
        parameter_plan,
        inventory,
        parameters,
        resource_budget,
    )


def snapshot_payloads(
    value: object,
    *,
    resource_budget: TensorPackResourceBudget | None = None,
) -> OptimizerStateArtifactPayloads:
    """Reconstruct the same shared carrier with this engine's refusal identity."""
    return snapshot_artifact_payloads(
        value,
        OptimizerStateError,
        OptimizerStateErrorCode.INVALID_ARTIFACT,
        state_resource_budget=resource_budget,
    )


def state_tensorpack_budget(configuration: ConfigurationRecord) -> TensorPackResourceBudget:
    """Derive the existing native inventory bound before constructing/snapshotting payloads."""
    admitted, optimizer, _configuration_sha256 = _reauthenticate_configuration(configuration)
    try:
        inventory = build_state_inventory(
            admitted.model_configuration,
            plan_parameter_shapes(admitted.model_configuration),
            optimizer.optimizer_variant,
        )
        return optimizer_state_resource_budget(inventory)
    except OptimizerStateError:
        raise
    except (
        CanonicalReferenceError,
        ConfigurationError,
        MemoryError,
        TypeError,
        ValueError,
    ) as error:
        raise OptimizerStateError(
            OptimizerStateErrorCode.EXTENT_UNREPRESENTABLE,
            "optimizer persistence inventory is not representable",
        ) from error


def snapshot_identity(value: object) -> PayloadIdentity:
    """Reconstruct the codec-owned identity with this engine's refusal identity."""
    return snapshot_payload_identity(
        value, OptimizerStateError, OptimizerStateErrorCode.INVALID_ARTIFACT
    )


def validate_records(
    context: PersistenceContext,
    records: tuple[TensorRecord, ...],
) -> None:
    """Validate the shared semantic records against python_jax's exact local inventory."""

    validate_state_records(context.configuration, records)


def _validate_persisted_moment(
    moment: MomentInventory,
    role: _MomentRole,
    by_name: Mapping[str, TensorRecord],
) -> None:
    if moment.storage_kind == "binary32":
        record = by_name[moment.tensors[0].canonical_name]
        validate_binary32_moment(record.name, record.payload, role)
        return
    codes = by_name[moment.tensors[0].canonical_name]
    scales = by_name[moment.tensors[1].canonical_name]
    validate_blockwise_moment(codes.name, codes.payload, scales.name, scales.payload, role)


def _validate_persisted_values(
    inventory: OptimizerStateInventory,
    by_name: Mapping[str, TensorRecord],
) -> None:
    try:
        for parameter in inventory.parameter_moments:
            _validate_persisted_moment(parameter.first_moment, "first_moment", by_name)
            _validate_persisted_moment(parameter.second_moment, "second_moment", by_name)
        for product in (inventory.first_beta_product, inventory.second_beta_product):
            record = by_name[product.canonical_name]
            validate_beta_product(record.name, record.payload)
    except ValueError as error:
        raise OptimizerStateError(OptimizerStateErrorCode.INVALID_ARTIFACT, str(error)) from error


def validate_state_records(
    configuration: ConfigurationRecord, records: tuple[TensorRecord, ...]
) -> None:
    """Validate complete native persistence inventory before any device allocation."""

    optimizer = configuration.optimizer_configuration
    if optimizer is None:
        _refuse(OptimizerStateErrorCode.OPTIMIZER_NOT_CONFIGURED, "state requires an optimizer")
    if type(records) is not tuple or not all(type(record) is TensorRecord for record in records):
        _refuse(
            OptimizerStateErrorCode.INVALID_ARTIFACT,
            "persisted optimizer inventory differs from the local state layout",
        )
    plan = plan_parameter_shapes(configuration.model_configuration)
    inventory = build_state_inventory(
        configuration.model_configuration, plan, optimizer.optimizer_variant
    )
    by_name = require_persisted_tensor_inventory(
        inventory.tensor_specs(),
        records,
        (lambda spec: TensorDType[spec.element_dtype.name], TensorDType.UINT64),
        (
            "persisted optimizer inventory differs from the local state layout",
            lambda message: OptimizerStateError(OptimizerStateErrorCode.INVALID_ARTIFACT, message),
        ),
    )
    _validate_persisted_values(inventory, by_name)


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
        require_compatible_identity(identity, state_identity(context.configuration))
        require_persisted_state_owner(
            descriptor,
            context.optimizer.optimizer_variant,
            context.parameters.parameter_generation_id,
            lambda message: OptimizerStateError(OptimizerStateErrorCode.INVALID_ARTIFACT, message),
        )
        ledger_bytes = payloads.neuron_reset_generation_ledger_bytes
        require_persisted_ledger_identity(
            ledger_bytes,
            descriptor.neuron_reset_generation_ledger,
            lambda message: OptimizerStateError(OptimizerStateErrorCode.INVALID_ARTIFACT, message),
        )
        records = read_tensor_pack(
            BytesIO(payloads.state_tensorpack_bytes),
            expected_file_byte_count=descriptor.state_tensorpack.byte_count,
            expected_sha256=descriptor.state_tensorpack.sha256,
            resource_budget=context.resource_budget,
        )
        validate_records(context, records)
        ledger = decode_neuron_reset_generation_ledger(
            context.parameter_plan,
            ledger_bytes,
        )
        return records, ledger, identity
    except OptimizerStateError:
        raise
    except (
        AttributeError,
        CanonicalReferenceError,
        MemoryError,
        OSError,
        RuntimeError,
        TensorPackFormatError,
        TypeError,
        ValueError,
    ) as error:
        raise OptimizerStateError(
            OptimizerStateErrorCode.INVALID_ARTIFACT,
            "optimizer artifact authentication failed",
        ) from error


__all__ = [
    "OptimizerStateArtifactPayloads",
    "PersistenceContext",
    "decode_payloads",
    "optimizer_state_resource_budget",
    "persistence_context",
    "snapshot_identity",
    "snapshot_payloads",
    "state_tensorpack_budget",
    "validate_records",
    "validate_state_records",
]
