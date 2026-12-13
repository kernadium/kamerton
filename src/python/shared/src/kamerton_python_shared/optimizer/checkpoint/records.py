"""Checkpoint record, member identity and wire-codec joins; native consumers own live admission."""

import hmac
import struct
import sys
from collections.abc import Callable, Iterable
from dataclasses import InitVar, dataclass
from functools import partial
from typing import Literal, Protocol

from kamerton_canonical.configuration import (
    OptimizerStateCompatibility,
    optimizer_state_compatibility_sha256,
)
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    neuron_reset_generation_ledger_sha256,
)
from kamerton_canonical.optimizer.state_persistence.state_artifact import (
    MAXIMUM_OPTIMIZER_STATE_DESCRIPTOR_BYTE_COUNT,
    OptimizerStateArtifact,
    PayloadIdentity,
    decode_optimizer_state_artifact,
    encode_optimizer_state_artifact,
    optimizer_state_artifact_sha256,
    payload_identity,
)
from kamerton_canonical.tensorpack import WHOLE_BYTES_ADAPTER_MAXIMUM_FILE_BYTE_COUNT
from kamerton_python_shared.configuration.metadata import ParameterShape

_UINT64_BYTE_COUNT = 8  # Contract: OPT-STATE-001 successful-apply counter width.


class PersistedTensorRecord(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def dtype(self) -> object: ...

    @property
    def shape(self) -> tuple[int, ...]: ...

    @property
    def payload(self) -> bytes: ...


class _NamedCheckpointRecord(Protocol):
    @property
    def name(self) -> str: ...


class _CheckpointPayloadRecord(_NamedCheckpointRecord, Protocol):
    """Already-authenticated member bytes; native dtype names are not part of this join."""

    @property
    def payload(self) -> bytes: ...


def checkpoint_records[Spec, Record: _NamedCheckpointRecord](
    specs: Iterable[Spec],
    project_tensor: Callable[[Spec], Record],
    project_counter: Callable[[], Record],
) -> tuple[Record, ...]:
    """Capture in inventory order, then append and byte-sort the actual native count record."""

    records = [project_tensor(spec) for spec in specs]
    records.append(project_counter())
    return tuple(sorted(records, key=lambda record: record.name.encode("utf-8")))


class PersistedTensorSpec(Protocol):
    @property
    def canonical_name(self) -> str: ...

    @property
    def shape(self) -> ParameterShape: ...

    @property
    def byte_extent(self) -> int: ...


def restore_checkpoint_tensors[
    Record: _CheckpointPayloadRecord,
    Spec: PersistedTensorSpec,
    Tensor,
](
    records: tuple[Record, ...],
    borrowed_storage: Iterable[object],
    read_specs: Callable[[], tuple[Spec, ...]],
    upload: Callable[[Spec, bytes, set[object]], Tensor],
) -> tuple[dict[str, Tensor], int]:
    """Join already authenticated records to native uploads, preserving original custody order."""

    by_name = {record.name: record for record in records}
    occupied = set(borrowed_storage)
    tensors = {
        spec.canonical_name: upload(spec, by_name[spec.canonical_name].payload, occupied)
        for spec in read_specs()
    }
    update_count = struct.unpack("<Q", by_name["optimizer_state.update_count"].payload)[0]
    return tensors, update_count


def restore_checkpoint_inventory[
    Record: _CheckpointPayloadRecord,
    Spec: PersistedTensorSpec,
    Tensor,
](
    records: tuple[Record, ...],
    parameters: _CheckpointParameters,
    inventory: _TensorInventory[Spec],
    upload: Callable[[Spec, bytes, set[object]], Tensor],
) -> tuple[dict[str, Tensor], int]:
    """Bind actual native storage and inventory readers to the existing checkpoint join."""

    return restore_checkpoint_tensors(
        records,
        (binding.tensor_view.descriptor.storage_identity for binding in parameters.bindings),
        inventory.tensor_specs,
        upload,
    )


class _CheckpointContext[Spec](Protocol):
    @property
    def parameters(self) -> _CheckpointParameters: ...

    @property
    def inventory(self) -> _TensorInventory[Spec]: ...


class _CheckpointStorage(Protocol):
    @property
    def storage_identity(self) -> object: ...


class _CheckpointView(Protocol):
    @property
    def descriptor(self) -> _CheckpointStorage: ...


class _CheckpointBinding(Protocol):
    @property
    def tensor_view(self) -> _CheckpointView: ...


class _CheckpointParameters(Protocol):
    @property
    def bindings(self) -> tuple[_CheckpointBinding, ...]: ...


class _TensorInventory[Spec](Protocol):
    def tensor_specs(self) -> tuple[Spec, ...]: ...


def materialize_inventory_tensors[Spec: PersistedTensorSpec, Request, Receipt, Tensor](
    inventory: _TensorInventory[Spec],
    borrowed_storage: Iterable[object],
    allocate: Callable[[Spec], tuple[Request, Receipt]],
    authenticate: Callable[[Receipt, Request, Spec, set[object]], Tensor],
) -> dict[str, Tensor]:
    """Track ordered fresh allocations; native callbacks alone execute ports and seal tensors."""

    storage_identities = set(borrowed_storage)
    tensors: dict[str, Tensor] = {}
    for spec in inventory.tensor_specs():
        request, receipt = allocate(spec)
        tensors[spec.canonical_name] = authenticate(receipt, request, spec, storage_identities)
    return tensors


def require_persisted_tensor_inventory[
    Spec: PersistedTensorSpec,
    DType,
    Record: PersistedTensorRecord,
](
    specs: tuple[Spec, ...],
    records: tuple[Record, ...],
    dtype_rules: tuple[Callable[[Spec], DType], DType],
    refusals: tuple[str, Callable[[str], Exception]],
) -> dict[str, Record]:
    """Check retained record metadata only; native callers retain semantic state validation."""

    record_dtype, uint64_dtype = dtype_rules
    inventory_message, refusal = refusals
    expected_names = [spec.canonical_name for spec in specs]
    expected_names.append("optimizer_state.update_count")
    expected_order = tuple(sorted(expected_names, key=lambda name: name.encode("utf-8")))
    if tuple(record.name for record in records) != expected_order:
        raise refusal(inventory_message)
    by_name = {record.name: record for record in records}
    for spec in specs:
        record = by_name[spec.canonical_name]
        if (
            record.dtype is not record_dtype(spec)
            or record.shape != spec.shape.dimensions
            or len(record.payload) != spec.byte_extent
        ):
            raise refusal(f"persisted optimizer tensor differs for {spec.canonical_name}")
    update_count = by_name["optimizer_state.update_count"]
    if (
        update_count.dtype is not uint64_dtype
        or update_count.shape != ()
        or len(update_count.payload) != _UINT64_BYTE_COUNT
    ):
        # Contract: OPT-STATE-001 successful-apply counter is one unsigned-64 word.
        raise refusal("persisted optimizer update_count differs from its exact uint64 record")
    return by_name


def require_persisted_state_owner(
    descriptor: OptimizerStateArtifact,
    optimizer_variant: str,
    parameter_generation_id: str,
    refusal: Callable[[str], Exception],
) -> None:
    """Join the decoded wire owner only after native state-identity admission."""

    if (
        descriptor.optimizer_variant != optimizer_variant
        or descriptor.parameter_generation_id != parameter_generation_id
    ):
        raise refusal("persisted optimizer state differs from the live configuration or generation")


def decode_persisted_descriptor[Identity](
    descriptor_bytes: bytes,
    expected: PayloadIdentity,
    construct_identity: Callable[[str, OptimizerStateCompatibility], Identity],
) -> tuple[OptimizerStateArtifact, Identity]:
    """Decode authenticated descriptor bytes and project only the native identity carrier."""

    descriptor = decode_optimizer_state_artifact(
        descriptor_bytes,
        expected_byte_count=expected.byte_count,
        expected_sha256=expected.sha256,
    )
    identity = construct_identity(
        descriptor.configuration_sha256, descriptor.optimizer_state_compatibility
    )
    return descriptor, identity


def require_persisted_ledger_identity(
    payload: bytes, identity: PayloadIdentity, refusal: Callable[[str], Exception]
) -> None:
    """Authenticate actual ledger bytes, not native state or reconstructed ledger contents."""

    if len(payload) != identity.byte_count or not hmac.compare_digest(
        neuron_reset_generation_ledger_sha256(payload), identity.sha256
    ):
        raise refusal("optimizer artifact member identity mismatch")


class _StateResourceBudget(Protocol):
    @property
    def maximum_file_bytes(self) -> int: ...


class _CanonicalStateResourceBudget(Protocol):
    @property
    def maximum_file_byte_count(self) -> int: ...


type StateResourceBudget = _StateResourceBudget | _CanonicalStateResourceBudget


def _state_budget_maximum_bytes(budget: StateResourceBudget) -> object:
    if hasattr(budget, "maximum_file_bytes"):
        return budget.maximum_file_bytes
    return budget.maximum_file_byte_count


@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerStateArtifactPayloads:
    """Carry three exact members, with an optional engine-derived state extent.

    The budget is construction-only, not a fourth persisted member or authority
    recovered from untrusted bytes. Large-state consumers must derive it again
    for snapshots. Existing callers keep the small whole-bytes adapter limit;
    descriptor and ledger limits never depend on this TensorPack budget.
    """

    descriptor_bytes: bytes
    state_tensorpack_bytes: bytes
    neuron_reset_generation_ledger_bytes: bytes
    state_resource_budget: InitVar[StateResourceBudget | None] = None

    def __post_init__(self, state_resource_budget: StateResourceBudget | None) -> None:
        state_maximum = WHOLE_BYTES_ADAPTER_MAXIMUM_FILE_BYTE_COUNT
        if state_resource_budget is not None:
            raw_maximum = _state_budget_maximum_bytes(state_resource_budget)
            if type(raw_maximum) is not int or not 0 < raw_maximum <= sys.maxsize:
                raise ValueError("state TensorPack budget exceeds its native byte extent")
            state_maximum = raw_maximum
        for role, payload, maximum in (
            (
                "descriptor_bytes",
                self.descriptor_bytes,
                MAXIMUM_OPTIMIZER_STATE_DESCRIPTOR_BYTE_COUNT,
            ),
            (
                "state_tensorpack_bytes",
                self.state_tensorpack_bytes,
                state_maximum,
            ),
            (
                "neuron_reset_generation_ledger_bytes",
                self.neuron_reset_generation_ledger_bytes,
                WHOLE_BYTES_ADAPTER_MAXIMUM_FILE_BYTE_COUNT,
            ),
        ):
            if type(payload) is not bytes or not payload:
                raise ValueError(f"{role} must be nonempty exact bytes")
            if len(payload) > maximum:
                if role == "state_tensorpack_bytes" and state_resource_budget is not None:
                    raise ValueError(f"{role} exceeds its model-derived resource budget")
                raise ValueError(f"{role} exceeds its whole-bytes adapter limit")


def snapshot_artifact_payloads[Code](
    value: object,
    error_type: Callable[[Code, str], Exception],
    invalid_artifact: Code,
    *,
    state_resource_budget: StateResourceBudget | None = None,
) -> OptimizerStateArtifactPayloads:
    """Snapshot the saved exact shared carrier; engines retain their error identities."""

    return snapshot_owned_artifact_payloads(
        value,
        OptimizerStateArtifactPayloads,
        error_type,
        invalid_artifact,
        construct=partial(
            OptimizerStateArtifactPayloads, state_resource_budget=state_resource_budget
        ),
    )


class _ArtifactPayloads(Protocol):
    def __init__(
        self,
        *,
        descriptor_bytes: bytes,
        state_tensorpack_bytes: bytes,
        neuron_reset_generation_ledger_bytes: bytes,
    ) -> None: ...

    @property
    def descriptor_bytes(self) -> bytes: ...

    @property
    def state_tensorpack_bytes(self) -> bytes: ...

    @property
    def neuron_reset_generation_ledger_bytes(self) -> bytes: ...


class _ArtifactPayloadConstructor[Payload](Protocol):
    def __call__(
        self,
        *,
        descriptor_bytes: bytes,
        state_tensorpack_bytes: bytes,
        neuron_reset_generation_ledger_bytes: bytes,
    ) -> Payload: ...


class _CheckpointCompatibility(Protocol):
    @property
    def configuration_sha256(self) -> str: ...

    @property
    def compatibility(self) -> OptimizerStateCompatibility: ...


def form_checkpoint_payloads[Payload: _ArtifactPayloads](
    read_identity: Callable[[], _CheckpointCompatibility],
    read_variant: Callable[[], Literal["adamw32", "hybrid_blockwise_adamw8bit"]],
    read_generation: Callable[[], str],
    members: tuple[bytes, bytes],
    payload_type: _ArtifactPayloadConstructor[Payload],
) -> tuple[Payload, PayloadIdentity]:
    """Frame actual native checkpoint bytes through the codec; no numeric execution."""

    state_bytes, ledger_bytes = members
    descriptor = OptimizerStateArtifact(
        configuration_sha256=read_identity().configuration_sha256,
        optimizer_state_compatibility=read_identity().compatibility,
        optimizer_state_compatibility_sha256=optimizer_state_compatibility_sha256(
            read_identity().compatibility
        ),
        optimizer_variant=read_variant(),
        parameter_generation_id=read_generation(),
        state_tensorpack=payload_identity(state_bytes),
        neuron_reset_generation_ledger=payload_identity(ledger_bytes),
    )
    descriptor_bytes = encode_optimizer_state_artifact(descriptor)
    payloads = payload_type(
        descriptor_bytes=descriptor_bytes,
        state_tensorpack_bytes=state_bytes,
        neuron_reset_generation_ledger_bytes=ledger_bytes,
    )
    identity = PayloadIdentity(
        byte_count=len(descriptor_bytes),
        sha256=optimizer_state_artifact_sha256(descriptor_bytes),
    )
    return payloads, identity


def snapshot_owned_artifact_payloads[Payload: _ArtifactPayloads, Code](
    value: object,
    payload_type: type[Payload],
    error_type: Callable[[Code, str], Exception],
    invalid_artifact: Code,
    *,
    construct: _ArtifactPayloadConstructor[Payload] | None = None,
) -> Payload:
    """Preserve each consumer's exact carrier; never admit a structural substitute."""
    if type(value) is not payload_type:
        raise error_type(
            invalid_artifact, "optim.load_state requires exact optimizer artifact payloads"
        )
    try:
        return (construct or payload_type)(
            descriptor_bytes=value.descriptor_bytes,
            state_tensorpack_bytes=value.state_tensorpack_bytes,
            neuron_reset_generation_ledger_bytes=value.neuron_reset_generation_ledger_bytes,
        )
    except (AttributeError, TypeError, ValueError) as error:
        raise error_type(invalid_artifact, "optimizer artifact payloads are incomplete") from error


def snapshot_payload_identity[Code](
    value: object, error_type: Callable[[Code, str], Exception], invalid_artifact: Code
) -> PayloadIdentity:
    """Reconstruct the same exact codec-owned identity, without accepting foreign carriers."""

    if type(value) is not PayloadIdentity:
        raise error_type(invalid_artifact, "optim.load_state requires an exact descriptor identity")
    try:
        return PayloadIdentity(byte_count=value.byte_count, sha256=value.sha256)
    except (AttributeError, TypeError, ValueError) as error:
        raise error_type(invalid_artifact, "optimizer descriptor identity is incomplete") from error
