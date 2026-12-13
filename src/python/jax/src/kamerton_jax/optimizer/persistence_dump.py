"""Authenticated optimizer-state export through the explicit checkpoint port."""

import struct
from dataclasses import dataclass
from functools import partial
from typing import Never, final

from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    encode_neuron_reset_generation_ledger,
)
from kamerton_canonical.optimizer.state_persistence.state_artifact import PayloadIdentity
from kamerton_canonical.tensorpack import (
    WHOLE_BYTES_ADAPTER_MAXIMUM_FILE_BYTE_COUNT,
    TensorDType,
    TensorRecord,
    encode_tensor_records,
)
from kamerton_python_shared.data_type.storage import parameter_storage_matches
from kamerton_python_shared.optimizer.checkpoint.records import (
    OptimizerStateArtifactPayloads,
    checkpoint_records,
    form_checkpoint_payloads,
)
from kamerton_python_shared.optimizer.checkpoint.storage_ports import CheckpointDownloader
from kamerton_python_shared.optimizer.program.receipts import OptimizerArtifactDumpFields
from kamerton_python_shared.optimizer.state.persisted_values import moment_tensor_values

from kamerton_jax.configuration import ConfigurationRecord, OptimizerVariant
from kamerton_jax.data_type import TensorView, TensorViewClass

from .errors import (
    _CHECKPOINT_TRANSFER_FAILURE,
    OptimizerStateError,
    OptimizerStateErrorCode,
)
from .inventory import MomentInventory, OptimizerStateInventory, StateTensorSpec
from .persistence import OptimizerStateAndLedger
from .persistence_codec import (
    PersistenceContext,
    decode_payloads,
    persistence_context,
    validate_records,
)
from .ports import (
    DownloadedStateViewReceipt,
    DownloadStateViewRequest,
    OptimizerParameterSource,
    OptimizerPersistenceDeviceOperations,
)
from .state import (
    Binary32MomentState,
    BlockwiseQ8MomentState,
    OptimizerMomentState,
    OptimizerParameterMomentState,
    OptimizerState,
    OptimizerStateTensor,
    UpdateCohortAgeState,
    _retained_parameter_views,
)
from .state_identity import require_compatible_identity, state_identity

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


def _moment_tensors(
    actual: OptimizerMomentState,
    expected: MomentInventory,
) -> tuple[OptimizerStateTensor, ...]:
    return moment_tensor_values(
        actual,
        expected.storage_kind,
        (Binary32MomentState, BlockwiseQ8MomentState),
        partial(OptimizerStateError, OptimizerStateErrorCode.OPTIMIZER_STATE_MISMATCH),
        (
            "optimizer moment storage kind differs from its variant inventory",
            "optimizer moment storage kind differs from its q8 inventory",
        ),
    )


def _validate_state_tensor(
    actual: OptimizerStateTensor,
    expected: StateTensorSpec,
    occupied: set[object],
) -> OptimizerStateTensor:
    try:
        view = actual.tensor_view
        descriptor = view.descriptor
        if (
            type(actual) is not OptimizerStateTensor
            or actual.canonical_name != expected.canonical_name
            or actual.shape != expected.shape
            or actual.element_dtype is not expected.element_dtype
            or type(view) is not TensorView
            or not parameter_storage_matches(
                descriptor,
                expected.shape,
                expected.element_dtype,
                TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR,
            )
            or descriptor.storage_identity in occupied
        ):
            _refuse(
                OptimizerStateErrorCode.OPTIMIZER_STATE_MISMATCH,
                f"optimizer state tensor {expected.canonical_name} differs from its inventory",
            )
        occupied.add(descriptor.storage_identity)
        return actual
    except OptimizerStateError:
        raise
    except (AttributeError, TypeError, ValueError) as error:
        raise OptimizerStateError(
            OptimizerStateErrorCode.OPTIMIZER_STATE_MISMATCH,
            f"optimizer state tensor {expected.canonical_name} is incomplete",
        ) from error


def _require_parameter_owners(context: PersistenceContext, state: OptimizerState) -> None:
    retained = _retained_parameter_views(state)
    observed = tuple(binding.tensor_view for binding in context.parameters.bindings)
    if len(retained) != len(observed) or any(
        retained_view is not observed_view
        for retained_view, observed_view in zip(retained, observed, strict=True)
    ):
        _refuse(
            OptimizerStateErrorCode.OPTIMIZER_STATE_MISMATCH,
            "optimizer state belongs to another parameter owner",
        )


def _state_tensor_mapping(
    context: PersistenceContext,
    state: OptimizerState,
) -> dict[str, OptimizerStateTensor]:
    """Authenticate the complete resident state before the first explicit download."""

    inventory: OptimizerStateInventory = context.inventory
    try:
        require_compatible_identity(state.identity, state_identity(context.configuration))
        _require_parameter_owners(context, state)
        if (
            type(state) is not OptimizerState
            or state.optimizer_variant != context.optimizer.optimizer_variant
            or state.parameter_generation_id != context.parameters.parameter_generation_id
            or type(state.parameter_states) is not tuple
            or len(state.parameter_states) != len(inventory.parameter_moments)
            or type(state.cohort_ages) is not UpdateCohortAgeState
            or type(state.cohort_ages.update_count) is not int
            or not 0 <= state.cohort_ages.update_count <= (1 << 64) - 1
        ):
            _refuse(
                OptimizerStateErrorCode.OPTIMIZER_STATE_MISMATCH,
                "optimizer state variant, generation, or inventory is invalid",
            )
        occupied: set[object] = {
            binding.tensor_view.descriptor.storage_identity
            for binding in context.parameters.bindings
        }
        tensors: dict[str, OptimizerStateTensor] = {}
        for actual, expected in zip(
            state.parameter_states,
            inventory.parameter_moments,
            strict=True,
        ):
            if (
                type(actual) is not OptimizerParameterMomentState
                or actual.descriptor != expected.descriptor
            ):
                _refuse(
                    OptimizerStateErrorCode.OPTIMIZER_STATE_MISMATCH,
                    "optimizer parameter moment order differs from the graph plan",
                )
            for actual_moment, expected_moment in (
                (actual.first_moment, expected.first_moment),
                (actual.second_moment, expected.second_moment),
            ):
                moment_tensors = _moment_tensors(actual_moment, expected_moment)
                if len(moment_tensors) != len(expected_moment.tensors):
                    _refuse(
                        OptimizerStateErrorCode.OPTIMIZER_STATE_MISMATCH,
                        "optimizer moment tensor count differs from its inventory",
                    )
                for tensor, spec in zip(
                    moment_tensors,
                    expected_moment.tensors,
                    strict=True,
                ):
                    tensors[spec.canonical_name] = _validate_state_tensor(
                        tensor,
                        spec,
                        occupied,
                    )
        for age_tensor, spec in (
            (state.cohort_ages.first_beta_product, inventory.first_beta_product),
            (state.cohort_ages.second_beta_product, inventory.second_beta_product),
        ):
            tensors[spec.canonical_name] = _validate_state_tensor(age_tensor, spec, occupied)
        return tensors
    except OptimizerStateError:
        raise
    except (AttributeError, MemoryError, TypeError, ValueError) as error:
        raise OptimizerStateError(
            OptimizerStateErrorCode.OPTIMIZER_STATE_MISMATCH,
            "optimizer state is incomplete",
        ) from error


def _download_tensor(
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
    tensors = _state_tensor_mapping(context, state)
    result = checkpoint_records(
        context.inventory.tensor_specs(),
        lambda spec: TensorRecord(
            name=spec.canonical_name,
            dtype=TensorDType[spec.element_dtype.name],
            shape=spec.shape.dimensions,
            payload=_download_tensor(tensors[spec.canonical_name], spec, device_operations),
        ),
        lambda: TensorRecord(
            name="optimizer_state.update_count",
            dtype=TensorDType.UINT64,
            shape=(),
            payload=struct.pack("<Q", state.cohort_ages.update_count),
        ),
    )
    try:
        validate_records(context, result)
    except (
        CanonicalReferenceError,
        KeyError,
        MemoryError,
        OptimizerStateError,
        TypeError,
        ValueError,
    ) as error:
        raise OptimizerStateError(
            OptimizerStateErrorCode.OPTIMIZER_STATE_MISMATCH,
            "optimizer state cannot form the exact persisted inventory",
        ) from error
    return result


def capture_state_tensorpack(
    configuration: ConfigurationRecord,
    parameter_source: OptimizerParameterSource,
    state: OptimizerState,
    device_operations: OptimizerPersistenceDeviceOperations,
) -> bytes:
    """Capture an exact initialized state before constructing its acyclic ordinary lineage."""
    context = persistence_context(configuration, parameter_source)
    records = _records_from_state(context, state, device_operations)
    return encode_tensor_records(records, context.resource_budget)


def dump_state(
    configuration: ConfigurationRecord,
    parameter_source: OptimizerParameterSource,
    candidate: OptimizerStateAndLedger,
    device_operations: OptimizerPersistenceDeviceOperations,
) -> OptimizerStateDump:
    """Authenticate and export one complete optimizer checkpoint privately."""

    if type(candidate) is not OptimizerStateAndLedger:
        _refuse(
            OptimizerStateErrorCode.OPTIMIZER_STATE_MISMATCH,
            "optim.dump_state requires an exact state-and-ledger candidate",
        )
    context = persistence_context(configuration, parameter_source)
    try:
        ledger_bytes = encode_neuron_reset_generation_ledger(
            context.parameter_plan,
            candidate.neuron_reset_generation_ledger,
        )
    except (AttributeError, CanonicalReferenceError, MemoryError, TypeError, ValueError) as error:
        raise OptimizerStateError(
            OptimizerStateErrorCode.OPTIMIZER_STATE_MISMATCH,
            "optimizer neuron reset ledger differs from the authenticated graph",
        ) from error
    if len(ledger_bytes) > WHOLE_BYTES_ADAPTER_MAXIMUM_FILE_BYTE_COUNT:
        _refuse(
            OptimizerStateErrorCode.EXTENT_UNREPRESENTABLE,
            "optimizer neuron reset ledger exceeds the shared whole-bytes adapter limit",
        )
    records = _records_from_state(context, candidate.optimizer_state, device_operations)
    try:
        state_bytes = encode_tensor_records(records, context.resource_budget)
        payloads, identity = form_checkpoint_payloads(
            lambda: candidate.optimizer_state.identity,
            lambda: OptimizerVariant(context.optimizer.optimizer_variant).wire_value,
            lambda: context.parameters.parameter_generation_id,
            (state_bytes, ledger_bytes),
            partial(OptimizerStateArtifactPayloads, state_resource_budget=context.resource_budget),
        )
        decode_payloads(context, payloads, identity)
        return OptimizerStateDump(payloads=payloads, descriptor_identity=identity)
    except (
        CanonicalReferenceError,
        MemoryError,
        OptimizerStateError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        raise OptimizerStateError(
            OptimizerStateErrorCode.RESULT_PUBLICATION_FAILED,
            "optim.dump_state could not form the complete authenticated artifact",
        ) from error


__all__ = ["OptimizerStateDump", "dump_state"]
