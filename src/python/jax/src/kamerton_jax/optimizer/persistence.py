"""Authenticated optimizer-state loading with private device adoption."""

from dataclasses import dataclass
from typing import final

from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    NeuronResetGenerationLedger,
)
from kamerton_canonical.optimizer.state_persistence.state_artifact import PayloadIdentity
from kamerton_python_shared.optimizer.checkpoint.records import OptimizerStateArtifactPayloads
from kamerton_python_shared.optimizer.checkpoint.upload import (
    CheckpointInventoryReader,
    CheckpointTensorUploader,
)
from kamerton_python_shared.optimizer.state.publication import StateAndLedgerFields

from kamerton_jax.configuration import ConfigurationRecord
from kamerton_jax.data_type import TensorView, TensorViewDescriptor

from .errors import _CHECKPOINT_TRANSFER_FAILURE
from .persistence_codec import (
    decode_payloads,
    persistence_context,
    snapshot_identity,
    snapshot_payloads,
    state_tensorpack_budget,
)
from .ports import (
    OptimizerParameterSource,
    OptimizerPersistenceDeviceOperations,
    UploadedStateViewReceipt,
    UploadStateViewRequest,
)
from .state import OptimizerState, OptimizerStateTensor
from .state_factory import _publish_state


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerStateAndLedger(StateAndLedgerFields[OptimizerState, NeuronResetGenerationLedger]):
    """Carry one complete device state and its reset-continuity ledger."""

    _state_type = OptimizerState
    _ledger_type = NeuronResetGenerationLedger


def _read_exact_view_descriptor(view: TensorView) -> TensorViewDescriptor:
    """Keep exact python_jax nominal TensorView admission before descriptor inspection."""

    if type(view) is not TensorView:
        raise TypeError("receipt view must remain an exact TensorView")
    return view.descriptor


_checkpoint_uploader = CheckpointTensorUploader.bind(
    request_type=UploadStateViewRequest,
    receipt_type=UploadedStateViewReceipt,
    read_descriptor=_read_exact_view_descriptor,
    tensor_type=OptimizerStateTensor,
    transfer_failure=_CHECKPOINT_TRANSFER_FAILURE,
)
_checkpoint_reader = CheckpointInventoryReader(
    (snapshot_payloads, snapshot_identity, state_tensorpack_budget),
    persistence_context,
    decode_payloads,
    _checkpoint_uploader.upload,
)


def load_state(
    configuration: ConfigurationRecord,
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
        context.parameters,
        update_count,
        identity,
    )
    return OptimizerStateAndLedger(
        optimizer_state=state,
        neuron_reset_generation_ledger=ledger,
    )


__all__ = ["OptimizerStateAndLedger", "load_state"]
