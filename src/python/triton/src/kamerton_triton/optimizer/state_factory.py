"""Failure-atomic construction of one complete device-resident optimizer state."""

import hmac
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

from kamerton_triton.configuration import (
    AdmittedConfiguration,
    ConfigurationError,
    OptimizerConfiguration,
    parse_configuration,
    plan_parameter_shapes,
)
from kamerton_triton.data_type import ElementDataType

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
    configuration: AdmittedConfiguration, payload: bytes, digest: str
) -> AdmittedConfiguration:
    if not hmac.compare_digest(digest, configuration.configuration_sha256):
        raise ConfigurationError("configuration SHA-256 no longer matches its bytes")
    return parse_configuration(
        payload,
        expected_byte_count=configuration.byte_count,
        expected_sha256=configuration.configuration_sha256,
    )


_configuration_reader = OptimizerConfigurationReader[AdmittedConfiguration, OptimizerConfiguration](
    AdmittedConfiguration,
    AdmittedConfiguration.serialize,
    _reparse_configuration,
    replace,
    OptimizerStateError,
    SourceSnapshotFailure(
        (AttributeError, ConfigurationError, TypeError, ValueError),
        partial(OptimizerStateError, OptimizerStateErrorCode.INVALID_CONFIGURATION),
        "optim.create_state could not reauthenticate its configuration",
    ),
    partial(OptimizerStateError, OptimizerStateErrorCode.OPTIMIZER_NOT_CONFIGURED),
    "optim.create_state requires an exact admitted configuration",
    lambda configuration: configuration.optimizer_configuration,
)


def _reauthenticate_configuration(
    configuration: AdmittedConfiguration,
) -> tuple[AdmittedConfiguration, OptimizerConfiguration]:
    admitted, optimizer, _digest = _configuration_reader.require(configuration)
    return admitted, optimizer


_parameter_source_reader = optimizer_parameter_source_reader(
    (OptimizerParameterBinding, ElementDataType.FP32),
    OptimizerParameterSnapshot,
    (
        AttributeError,
        OptimizerParameterSourceError,
        RuntimeError,
        TypeError,
        ValueError,
    ),
    OptimizerStateError,
)
_allocation_receipt_reader = AllocationReceiptReader(
    MaterializedUniformViewReceipt,
    lambda view: view.descriptor,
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
    identity: OptimizerStateIdentity,
    parameters: OptimizerParameterSnapshot,
    update_count: int = 0,
) -> OptimizerState:
    return _state_publication.publish(inventory, tensors, parameters, update_count, identity)


def create_state(
    configuration: AdmittedConfiguration,
    parameter_source: OptimizerParameterSource,
    device_operations: OptimizerDeviceOperations,
) -> OptimizerState:
    """Create one complete fresh optimizer state through engine-scoped ports."""

    admitted, optimizer = _reauthenticate_configuration(configuration)
    plan = plan_parameter_shapes(admitted.model_configuration)
    inventory = build_state_inventory(
        admitted.model_configuration, plan, optimizer.optimizer_variant
    )
    parameters = _parameter_source_reader.read_source(parameter_source, plan)
    identity = state_identity(admitted)
    return materialize_and_publish_state(
        inventory,
        parameters,
        (
            MaterializeUniformViewRequest,
            _allocation_receipt_reader.authenticate,
            lambda: device_operations.materialize_fresh_uniform_view,
            _ALLOCATION_TRANSFER_FAILURE,
        ),
        lambda tensors: _publish_state(inventory, tensors, identity, parameters),
        OptimizerStateError,
    )


__all__ = ["create_state"]
