"""Authenticated optimizer-state TensorPack persistence with private device adoption."""

import struct
from dataclasses import dataclass
from functools import partial
from typing import Never, final

from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    NeuronResetGenerationLedger,
    encode_neuron_reset_generation_ledger,
)
from kamerton_canonical.optimizer.state_persistence.state_artifact import PayloadIdentity
from kamerton_python_shared.optimizer.checkpoint.records import (
    checkpoint_records,
    form_checkpoint_payloads,
)
from kamerton_python_shared.optimizer.checkpoint.storage_ports import CheckpointDownloader
from kamerton_python_shared.optimizer.checkpoint.upload import (
    CheckpointInventoryReader,
    CheckpointTensorUploader,
)
from kamerton_python_shared.optimizer.program.receipts import (
    OptimizerArtifactDumpFields,
)
from kamerton_python_shared.optimizer.state.publication import StateAndLedgerFields

from kamerton_triton.configuration import AdmittedConfiguration
from kamerton_triton.data_type import ElementDataType
from kamerton_triton.tensorpack import (
    TensorPackFormatError,
    TensorRecord,
    encode,
)

from .errors import (
    _CHECKPOINT_TRANSFER_FAILURE,
    OptimizerStateError,
    OptimizerStateErrorCode,
)
from .inventory import OptimizerStateInventory, StateTensorSpec
from .persistence_codec import (
    OptimizerStateArtifactPayloads,
    PersistenceContext,
    decode_payloads,
    persistence_context,
    snapshot_identity,
    snapshot_payloads,
    state_tensorpack_budget,
    validate_records,
)
from .ports import (
    DownloadedStateViewReceipt,
    DownloadStateViewRequest,
    OptimizerParameterSource,
    OptimizerPersistenceDeviceOperations,
    UploadedStateViewReceipt,
    UploadStateViewRequest,
)
from .state import OptimizerState, OptimizerStateTensor
from .state_factory import _publish_state
from .state_identity import require_compatible_identity
from .step_validation import _moment_reader, _validate_persistable_state

_checkpoint_downloader = CheckpointDownloader(
    DownloadStateViewRequest,
    DownloadedStateViewReceipt,
    (
        _CHECKPOINT_TRANSFER_FAILURE,
        partial(OptimizerStateError, OptimizerStateErrorCode.DEVICE_RECEIPT_MISMATCH),
    ),
)


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerStateAndLedger(StateAndLedgerFields[OptimizerState, NeuronResetGenerationLedger]):
    """Carry one complete device state and its reset-continuity ledger."""

    _state_type = OptimizerState
    _ledger_type = NeuronResetGenerationLedger


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerStateDump(
    OptimizerArtifactDumpFields[OptimizerStateArtifactPayloads, PayloadIdentity]
):
    """Carry all three exact artifact members plus the descriptor identity."""

    _payload_type = OptimizerStateArtifactPayloads
    _identity_type = PayloadIdentity
    _field_refusal_messages = (
        "optimizer artifact payloads must use their exact shared type",
        "optimizer descriptor identity must use its exact shared type",
    )


def _refuse(code: OptimizerStateErrorCode, message: str) -> Never:
    raise OptimizerStateError(code, message)


def _state_tensor_mapping(
    state: OptimizerState,
    inventory: OptimizerStateInventory,
) -> dict[str, OptimizerStateTensor]:
    tensors: dict[str, OptimizerStateTensor] = {}
    for actual, expected in zip(
        state.parameter_states,
        inventory.parameter_moments,
        strict=True,
    ):
        for actual_moment, expected_moment in (
            (actual.first_moment, expected.first_moment),
            (actual.second_moment, expected.second_moment),
        ):
            for tensor, spec in zip(
                _moment_reader.tensors(actual_moment, expected_moment),
                expected_moment.tensors,
                strict=True,
            ):
                tensors[spec.canonical_name] = tensor
    tensors[inventory.first_beta_product.canonical_name] = state.cohort_ages.first_beta_product
    tensors[inventory.second_beta_product.canonical_name] = state.cohort_ages.second_beta_product
    return tensors


def _download_payload(
    tensor: OptimizerStateTensor,
    spec: StateTensorSpec,
    device_operations: OptimizerPersistenceDeviceOperations,
) -> bytes:
    return _checkpoint_downloader.download(
        tensor.tensor_view, spec, lambda: device_operations.download_explicit_state_view
    )


def _records_from_state(
    context: PersistenceContext,
    state: OptimizerState,
    device_operations: OptimizerPersistenceDeviceOperations,
) -> tuple[TensorRecord, ...]:
    occupied: set[object] = {
        binding.tensor_view.descriptor.storage_identity for binding in context.parameters.bindings
    }
    _validate_persistable_state(
        state,
        context.inventory,
        context.optimizer,
        context.parameters,
        occupied,
    )
    tensors = _state_tensor_mapping(state, context.inventory)
    result = checkpoint_records(
        context.inventory.tensor_specs(),
        lambda spec: TensorRecord(
            spec.canonical_name,
            spec.element_dtype,
            spec.shape.dimensions,
            _download_payload(tensors[spec.canonical_name], spec, device_operations),
        ),
        lambda: TensorRecord(
            "optimizer_state.update_count",
            ElementDataType.UINT64,
            (),
            struct.pack("<Q", state.cohort_ages.update_count),
        ),
    )
    try:
        validate_records(context, result)
    except (
        CanonicalReferenceError,
        KeyError,
        MemoryError,
        OptimizerStateError,
        TensorPackFormatError,
    ) as error:
        raise OptimizerStateError(
            OptimizerStateErrorCode.OPTIMIZER_STATE_MISMATCH,
            "optimizer state cannot form the exact persisted inventory",
        ) from error
    return result


_checkpoint_uploader = CheckpointTensorUploader.bind(
    request_type=UploadStateViewRequest,
    receipt_type=UploadedStateViewReceipt,
    read_descriptor=lambda view: view.descriptor,
    tensor_type=OptimizerStateTensor,
    transfer_failure=_CHECKPOINT_TRANSFER_FAILURE,
)


def capture_state_tensorpack(
    configuration: AdmittedConfiguration,
    parameter_source: OptimizerParameterSource,
    state: OptimizerState,
    device_operations: OptimizerPersistenceDeviceOperations,
) -> bytes:
    """Capture state before its ordinary-init lineage and ledger exist (PROTOCOL-001)."""

    context = persistence_context(configuration, parameter_source)
    require_compatible_identity(state.identity, context.identity)
    return encode(_records_from_state(context, state, device_operations), context.resource_budget)


def dump_state(
    configuration: AdmittedConfiguration,
    parameter_source: OptimizerParameterSource,
    candidate: OptimizerStateAndLedger,
    device_operations: OptimizerPersistenceDeviceOperations,
) -> OptimizerStateDump:
    """Materialize, authenticate, and return one complete private optimizer artifact."""

    if type(candidate) is not OptimizerStateAndLedger:
        _refuse(
            OptimizerStateErrorCode.OPTIMIZER_STATE_MISMATCH,
            "optim.dump_state requires an exact state-and-ledger candidate",
        )
    context = persistence_context(configuration, parameter_source)
    require_compatible_identity(candidate.optimizer_state.identity, context.identity)
    records = _records_from_state(context, candidate.optimizer_state, device_operations)
    try:
        ledger_bytes = encode_neuron_reset_generation_ledger(
            context.canonical_parameter_plan,
            candidate.neuron_reset_generation_ledger,
        )
        state_bytes = encode(records, context.resource_budget)
        payloads, identity = form_checkpoint_payloads(
            lambda: candidate.optimizer_state.identity,
            lambda: context.optimizer.optimizer_variant.wire_value,
            lambda: context.parameters.parameter_generation_id,
            (state_bytes, ledger_bytes),
            partial(OptimizerStateArtifactPayloads, state_resource_budget=context.resource_budget),
        )
        decode_payloads(context, payloads, identity)
        return OptimizerStateDump(payloads=payloads, descriptor_identity=identity)
    except OptimizerStateError:
        raise
    except (CanonicalReferenceError, MemoryError, TensorPackFormatError, ValueError) as error:
        raise OptimizerStateError(
            OptimizerStateErrorCode.RESULT_PUBLICATION_FAILED,
            "optim.dump_state could not form the complete authenticated artifact",
        ) from error


_checkpoint_reader = CheckpointInventoryReader(
    (snapshot_payloads, snapshot_identity, state_tensorpack_budget),
    persistence_context,
    decode_payloads,
    _checkpoint_uploader.upload,
)


def load_state(
    configuration: AdmittedConfiguration,
    parameter_source: OptimizerParameterSource,
    payloads: OptimizerStateArtifactPayloads,
    descriptor_identity: PayloadIdentity,
    device_operations: OptimizerPersistenceDeviceOperations,
) -> OptimizerStateAndLedger:
    """Authenticate every artifact member before uploading one private complete state."""

    context, tensors, update_count, ledger, identity = _checkpoint_reader.read(
        configuration, parameter_source, payloads, descriptor_identity, device_operations
    )
    state = _publish_state(
        context.inventory,
        tensors,
        identity,
        context.parameters,
        update_count,
    )
    _validate_persistable_state(
        state,
        context.inventory,
        context.optimizer,
        context.parameters,
        {
            binding.tensor_view.descriptor.storage_identity
            for binding in context.parameters.bindings
        },
    )
    return OptimizerStateAndLedger(
        optimizer_state=state,
        neuron_reset_generation_ledger=ledger,
    )


__all__ = [
    "OptimizerStateAndLedger",
    "OptimizerStateArtifactPayloads",
    "OptimizerStateDump",
    "capture_state_tensorpack",
    "dump_state",
    "load_state",
]
