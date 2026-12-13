"""Failure-atomic construction of complete device-resident optimizer state."""

from dataclasses import replace
from functools import partial

from kamerton_python_shared.data_type.storage import SourceSnapshotFailure
from kamerton_python_shared.optimizer.checkpoint.storage_ports import (
    AllocationReceiptReader,
    materialize_and_publish_state,
)
from kamerton_python_shared.optimizer.state.publication import (
    StatePublicationFactory,
    optimizer_parameter_source_reader,
)
from kamerton_python_shared.optimizer.state.registry_capture import OptimizerConfigurationReader

from kamerton_jax.configuration import (
    ConfigurationError,
    ConfigurationRecord,
    OptimizerConfiguration,
    parse_configuration,
    plan_parameter_shapes,
    serialize_configuration,
    validate_configuration,
)
from kamerton_jax.data_type import ElementDataType, TensorView, TensorViewDescriptor

from .errors import (
    _ALLOCATION_TRANSFER_FAILURE,
    OptimizerParameterSourceError,
    OptimizerStateError,
    OptimizerStateErrorCode,
)
from .inventory import OptimizerStateInventory, build_state_inventory
from .ports import (
    MaterializedUniformViewReceipt,
    MaterializeUniformViewRequest,
    OptimizerDeviceOperations,
    OptimizerParameterBinding,
    OptimizerParameterSnapshot,
    OptimizerParameterSource,
)
from .state import (
    Binary32MomentState,
    BlockwiseQ8MomentState,
    OptimizerParameterMomentState,
    OptimizerState,
    OptimizerStateTensor,
    UpdateCohortAgeState,
)
from .state_identity import OptimizerStateIdentity, state_identity


def _reparse_configuration(
    _configuration: ConfigurationRecord, payload: bytes, digest: str
) -> ConfigurationRecord:
    return validate_configuration(
        parse_configuration(payload, expected_byte_count=len(payload), expected_sha256=digest)
    )


_configuration_reader = OptimizerConfigurationReader[ConfigurationRecord, OptimizerConfiguration](
    ConfigurationRecord,
    serialize_configuration,
    _reparse_configuration,
    replace,
    OptimizerStateError,
    SourceSnapshotFailure(
        (AttributeError, ConfigurationError, TypeError, ValueError),
        partial(OptimizerStateError, OptimizerStateErrorCode.INVALID_CONFIGURATION),
        "optim.create_state could not reauthenticate its configuration",
    ),
    partial(OptimizerStateError, OptimizerStateErrorCode.OPTIMIZER_NOT_CONFIGURED),
    "optim.create_state requires an exact configuration",
    lambda configuration: configuration.optimizer_configuration,
)


def _reauthenticate_configuration(
    configuration: ConfigurationRecord,
) -> tuple[ConfigurationRecord, OptimizerConfiguration, str]:
    return _configuration_reader.require(configuration)


def _read_view_descriptor(view: TensorView) -> TensorViewDescriptor:
    if type(view) is not TensorView:
        raise TypeError("receipt view must remain an exact TensorView")
    return view.descriptor


_parameter_source_reader = optimizer_parameter_source_reader(
    (OptimizerParameterBinding, ElementDataType.FP32),
    OptimizerParameterSnapshot,
    (
        AttributeError,
        MemoryError,
        OptimizerParameterSourceError,
        RuntimeError,
        TypeError,
        ValueError,
    ),
    OptimizerStateError,
)
_allocation_receipt_reader = AllocationReceiptReader(
    MaterializedUniformViewReceipt,
    _read_view_descriptor,
    OptimizerStateError,
    OptimizerStateTensor,
)
_state_publication = StatePublicationFactory(
    (Binary32MomentState, BlockwiseQ8MomentState),
    OptimizerParameterMomentState,
    UpdateCohortAgeState,
    OptimizerState,
    OptimizerStateError,
)


def _publish_state(
    inventory: OptimizerStateInventory,
    tensors: dict[str, OptimizerStateTensor],
    parameters: OptimizerParameterSnapshot,
    update_count: int,
    identity: OptimizerStateIdentity,
) -> OptimizerState:
    return _state_publication.publish(inventory, tensors, parameters, update_count, identity)


def create_state(
    configuration: ConfigurationRecord,
    parameter_source: OptimizerParameterSource,
    device_operations: OptimizerDeviceOperations,
) -> OptimizerState:
    """Create one complete fresh optimizer state through python_jax-owned ports."""

    admitted, optimizer, _configuration_sha256 = _reauthenticate_configuration(configuration)
    try:
        plan = plan_parameter_shapes(admitted.model_configuration)
        inventory = build_state_inventory(
            admitted.model_configuration, plan, optimizer.optimizer_variant
        )
    except OptimizerStateError:
        raise
    except (AttributeError, ConfigurationError, MemoryError, TypeError, ValueError) as error:
        raise OptimizerStateError(
            OptimizerStateErrorCode.EXTENT_UNREPRESENTABLE,
            "optimizer-state inventory could not be represented",
        ) from error
    parameters = _parameter_source_reader.read_source(parameter_source, plan)
    return materialize_and_publish_state(
        inventory,
        parameters,
        (
            MaterializeUniformViewRequest,
            _allocation_receipt_reader.authenticate,
            lambda: device_operations.materialize_fresh_uniform_view,
            _ALLOCATION_TRANSFER_FAILURE,
        ),
        lambda tensors: _publish_state(inventory, tensors, parameters, 0, state_identity(admitted)),
        OptimizerStateError,
    )


__all__ = ["create_state"]
