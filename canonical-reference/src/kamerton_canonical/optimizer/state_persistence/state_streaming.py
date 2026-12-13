"""Bounded load and atomic three-member staging for optimizer state artifacts."""

import hmac
from collections.abc import Callable
from copy import replace
from dataclasses import dataclass
from typing import BinaryIO, Final, cast, final

from ...configuration import optimizer_state_compatibility_sha256
from ...tensorpack import (
    TensorPackStagedSink,
    TensorPackWriteReceipt,
    read_tensorpack_to_staged_sink,
    stage_tensorpack_stream,
)
from ..artifact_ports import (
    OptimizerArtifactStageSet,
    OptimizerBoundedByteSink,
    OptimizerBoundedByteSource,
    _cleanup_all,
    _cleanup_scope,
    _suppress_cleanup_failures,
)
from ..neuron_reset.neuron_reset_ledger import NeuronResetGenerationLedger
from ..neuron_reset.neuron_reset_ledger_stream import (
    neuron_reset_generation_ledger_stream_identity,
    read_neuron_reset_generation_ledger_stream,
    write_neuron_reset_generation_ledger_stream,
)
from ..ports import OptimizerError, OptimizerParameterPlan
from ..update.core import _authenticate_optimizer_state
from .state_artifact import (
    MAXIMUM_REGISTERED_OPTIMIZER_STATE_DESCRIPTOR_BYTE_COUNT,
    OptimizerStateArtifact,
    PayloadIdentity,
    decode_optimizer_state_artifact,
    encode_optimizer_state_artifact,
    optimizer_state_artifact_sha256,
)
from .state_codec import (
    OptimizerStateAndLedger,
    OptimizerStateBindings,
    _context,
    _require_live_compatibility,
    _snapshot_bindings,
    _snapshot_candidate,
)
from .state_record_stream import OptimizerStateStagedRecordSink, optimizer_state_record_sources
from .state_resource_budget import optimizer_state_resource_budget

_MAXIMUM_U64: Final = (1 << 64) - 1


def _source(value: object, role: str) -> OptimizerBoundedByteSource:
    if not isinstance(value, OptimizerBoundedByteSource):
        raise OptimizerError(f"{role} must implement OptimizerBoundedByteSource")
    if type(value.byte_count) is not int or not 1 <= value.byte_count <= _MAXIMUM_U64:
        raise OptimizerError(f"{role} byte count must be positive unsigned u64")
    return value


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerStateArtifactSources:
    """Carry the exact descriptor plus two bounded sources, without large resident bytes."""

    descriptor_bytes: bytes
    state_tensorpack_source: OptimizerBoundedByteSource
    neuron_reset_generation_ledger_source: OptimizerBoundedByteSource

    def __post_init__(self) -> None:
        if (
            type(self.descriptor_bytes) is not bytes
            or not 1
            <= len(self.descriptor_bytes)
            <= MAXIMUM_REGISTERED_OPTIMIZER_STATE_DESCRIPTOR_BYTE_COUNT
        ):
            raise OptimizerError(
                "descriptor must be nonempty exact bytes within the registered metadata cap"
            )
        _source(self.state_tensorpack_source, "state TensorPack source")
        _source(
            self.neuron_reset_generation_ledger_source,
            "neuron reset generation ledger source",
        )

    def close(self) -> None:
        """Release both operation-lifetime sources after publication or load."""

        _cleanup_all(*_artifact_source_cleanups(self))


def _artifact_source_cleanups(value: object) -> tuple[Callable[[], None], ...]:
    """Acquire every discoverable source cleanup without reading untrusted extents."""

    if type(value) is not OptimizerStateArtifactSources:
        return ()
    cleanups: list[Callable[[], None]] = []
    identities: set[int] = set()
    for field_name in (
        "state_tensorpack_source",
        "neuron_reset_generation_ledger_source",
    ):
        try:
            source = object.__getattribute__(value, field_name)
            close = object.__getattribute__(source, "close")
        except BaseException:
            continue
        identity = id(source)
        if callable(close) and identity not in identities:
            cleanups.append(cast(Callable[[], None], close))
            identities.add(identity)
    return tuple(cleanups)


def _snapshot_sources(value: object) -> OptimizerStateArtifactSources:
    if type(value) is not OptimizerStateArtifactSources:
        raise OptimizerError("sources must be an exact OptimizerStateArtifactSources")
    try:
        return replace(value)
    except AttributeError as error:
        raise OptimizerError("sources must be a complete OptimizerStateArtifactSources") from error


def _write_all(sink: OptimizerBoundedByteSink, payload: bytes) -> None:
    view = memoryview(payload)
    offset = 0
    while offset < len(view):
        written = sink.write(view[offset:])
        if type(written) is not int or not 0 < written <= len(view) - offset:
            raise OptimizerError("optimizer artifact sink made no forward progress")
        offset += written


def _read_descriptor(source: OptimizerBoundedByteSource) -> bytes:
    byte_count = source.byte_count
    if (
        type(byte_count) is not int
        or not 1 <= byte_count <= MAXIMUM_REGISTERED_OPTIMIZER_STATE_DESCRIPTOR_BYTE_COUNT
    ):
        raise OptimizerError("descriptor exceeds the authenticated registered metadata cap")
    payload = bytearray()
    remaining = byte_count
    stream = source.open_source()
    with _cleanup_scope(stream.close):
        while remaining:
            chunk = stream.read(remaining)
            if type(chunk) is not bytes or not chunk or len(chunk) > remaining:
                raise OptimizerError("descriptor source violates its exact byte count")
            payload.extend(chunk)
            remaining -= len(chunk)
        trailing = stream.read(1)
        if type(trailing) is not bytes or trailing:
            raise OptimizerError("descriptor source has bytes beyond its authenticated extent")
    return bytes(payload)


class _TensorPackStageAdapter(TensorPackStagedSink):
    def __init__(self, stage_set: OptimizerArtifactStageSet, maximum_byte_count: int) -> None:
        self._stage_set = stage_set
        self._maximum_byte_count = maximum_byte_count
        self._verification_source: OptimizerBoundedByteSource | None = None
        self._sealed_sha256: str | None = None
        self._published = False

    def open_staging(self) -> BinaryIO:
        return cast(
            BinaryIO,
            self._stage_set.open_member("state_tensorpack", self._maximum_byte_count),
        )

    def open_staged_source(self) -> BinaryIO:
        self._sealed_sha256 = self._stage_set.seal("state_tensorpack")
        self._verification_source = self._stage_set.reopen("state_tensorpack")
        return self._verification_source.open_source()

    def publish_create_once(self, receipt: TensorPackWriteReceipt) -> None:
        if self._published or self._verification_source is None or self._sealed_sha256 is None:
            raise OptimizerError("state TensorPack stage is not ready for set publication")
        if (
            self._verification_source.byte_count != receipt.file_byte_count
            or not hmac.compare_digest(self._sealed_sha256, receipt.sha256)
        ):
            raise OptimizerError("state TensorPack stage identity changed before publication")
        self._published = True
        self._verification_source.close()
        self._verification_source = None

    def abort(self) -> None:
        cleanups = []
        if self._verification_source is not None:
            cleanups.append(self._verification_source.close)
            self._verification_source = None
        cleanups.append(self._stage_set.abort)
        _cleanup_all(*cleanups)


def _stage_ledger(
    stage_set: OptimizerArtifactStageSet,
    parameter_plan: OptimizerParameterPlan,
    ledger: NeuronResetGenerationLedger,
) -> PayloadIdentity:
    identity = neuron_reset_generation_ledger_stream_identity(parameter_plan, ledger)
    sink = stage_set.open_member("neuron_reset_generation_ledger", identity.byte_count)
    with _cleanup_scope(sink.close):
        observed = write_neuron_reset_generation_ledger_stream(
            cast(BinaryIO, sink), parameter_plan, ledger
        )
    sealed_sha256 = stage_set.seal("neuron_reset_generation_ledger")
    if observed != identity or not hmac.compare_digest(sealed_sha256, identity.sha256):
        raise OptimizerError("neuron reset ledger changed between staging passes")
    verification = stage_set.reopen("neuron_reset_generation_ledger")
    try:
        stream = verification.open_source()
    except BaseException:
        _suppress_cleanup_failures(verification.close)
        raise
    with _cleanup_scope(stream.close, verification.close):
        decoded = read_neuron_reset_generation_ledger_stream(
            parameter_plan,
            stream,
            expected_byte_count=verification.byte_count,
            expected_sha256=identity.sha256,
        )
    if decoded != ledger:
        raise OptimizerError("neuron reset ledger semantic reread mismatch")
    return identity


def _stage_descriptor(
    stage_set: OptimizerArtifactStageSet,
    descriptor: OptimizerStateArtifact,
) -> bytes:
    descriptor_bytes = encode_optimizer_state_artifact(descriptor)
    sink = stage_set.open_member(
        "descriptor", MAXIMUM_REGISTERED_OPTIMIZER_STATE_DESCRIPTOR_BYTE_COUNT
    )
    with _cleanup_scope(sink.close):
        _write_all(sink, descriptor_bytes)
    descriptor_sha256 = stage_set.seal("descriptor")
    descriptor_source = stage_set.reopen("descriptor")
    with _cleanup_scope(descriptor_source.close):
        reread_bytes = _read_descriptor(descriptor_source)
    reread = decode_optimizer_state_artifact(
        reread_bytes,
        expected_byte_count=len(descriptor_bytes),
        expected_sha256=descriptor_sha256,
    )
    if reread != descriptor or not hmac.compare_digest(
        descriptor_sha256, optimizer_state_artifact_sha256(descriptor_bytes)
    ):
        raise OptimizerError("optimizer state descriptor reread mismatch")
    return descriptor_bytes


def dump_state_to_stage_set(
    *,
    bindings: OptimizerStateBindings,
    candidate: OptimizerStateAndLedger,
    stage_set: OptimizerArtifactStageSet,
) -> OptimizerStateArtifactSources:
    """Stage, authenticate, and expose exactly descriptor + TensorPack + ledger as one set."""

    if not isinstance(stage_set, OptimizerArtifactStageSet):
        raise OptimizerError("stage_set must implement OptimizerArtifactStageSet")
    tensorpack_adapter: _TensorPackStageAdapter | None = None
    state_source: OptimizerBoundedByteSource | None = None
    ledger_source: OptimizerBoundedByteSource | None = None
    try:
        bindings = _snapshot_bindings(bindings)
        candidate = _snapshot_candidate(candidate)
        _, parameter_generation_id, optimizer_configuration, live_compatibility = _context(bindings)
        authenticated = _authenticate_optimizer_state(
            parameter_plan=bindings.parameter_plan,
            optimizer_configuration=optimizer_configuration,
            parameter_generation_id=parameter_generation_id,
            optimizer_state=candidate.optimizer_state,
        )
        budget = optimizer_state_resource_budget(
            bindings.parameter_plan, authenticated.optimizer_state.optimizer_variant
        )
        tensorpack_adapter = _TensorPackStageAdapter(stage_set, budget.maximum_file_byte_count)
        state_receipt = stage_tensorpack_stream(
            tensorpack_adapter,
            optimizer_state_record_sources(bindings.parameter_plan, authenticated.optimizer_state),
            resource_budget=budget,
        )

        ledger_identity = _stage_ledger(
            stage_set,
            bindings.parameter_plan,
            candidate.neuron_reset_generation_ledger,
        )
        descriptor = OptimizerStateArtifact(
            configuration_sha256=candidate.source_configuration_sha256,
            optimizer_state_compatibility=live_compatibility,
            optimizer_state_compatibility_sha256=optimizer_state_compatibility_sha256(
                live_compatibility
            ),
            optimizer_variant=authenticated.optimizer_state.optimizer_variant,
            parameter_generation_id=parameter_generation_id,
            state_tensorpack=PayloadIdentity(
                byte_count=state_receipt.file_byte_count,
                sha256=state_receipt.sha256,
            ),
            neuron_reset_generation_ledger=ledger_identity,
        )
        descriptor_bytes = _stage_descriptor(stage_set, descriptor)

        tensorpack_adapter.publish_create_once(state_receipt)
        state_source = stage_set.reopen("state_tensorpack")
        ledger_source = stage_set.reopen("neuron_reset_generation_ledger")
        result = OptimizerStateArtifactSources(
            descriptor_bytes=descriptor_bytes,
            state_tensorpack_source=state_source,
            neuron_reset_generation_ledger_source=ledger_source,
        )
        stage_set.complete()
        return result
    except BaseException:
        cleanups = []
        if state_source is not None:
            cleanups.append(state_source.close)
        if ledger_source is not None:
            cleanups.append(ledger_source.close)
        cleanups.append(
            tensorpack_adapter.abort if tensorpack_adapter is not None else stage_set.abort
        )
        _suppress_cleanup_failures(*cleanups)
        raise


def load_state_from_sources(
    *,
    bindings: OptimizerStateBindings,
    sources: OptimizerStateArtifactSources,
    descriptor_byte_count: int,
    descriptor_sha256: str,
) -> OptimizerStateAndLedger:
    """Authenticate both bounded contained sources before exposing one state candidate."""

    source_cleanups = _artifact_source_cleanups(sources)
    with _cleanup_scope(*source_cleanups):
        sources = _snapshot_sources(sources)
        bindings = _snapshot_bindings(bindings)
        descriptor = decode_optimizer_state_artifact(
            sources.descriptor_bytes,
            expected_byte_count=descriptor_byte_count,
            expected_sha256=descriptor_sha256,
        )
        _, parameter_generation_id, optimizer_configuration, live_compatibility = _context(bindings)
        _require_live_compatibility(descriptor, live_compatibility)
        if descriptor.parameter_generation_id != parameter_generation_id:
            raise OptimizerError("persisted optimizer state parameter generation mismatch")
        if sources.state_tensorpack_source.byte_count != descriptor.state_tensorpack.byte_count:
            raise OptimizerError("state TensorPack byte count mismatch")
        if (
            sources.neuron_reset_generation_ledger_source.byte_count
            != descriptor.neuron_reset_generation_ledger.byte_count
        ):
            raise OptimizerError("neuron reset generation ledger byte count mismatch")

        sink = OptimizerStateStagedRecordSink(bindings.parameter_plan, descriptor.optimizer_variant)
        with _cleanup_scope(sink.abort):
            state_stream = sources.state_tensorpack_source.open_source()
            with _cleanup_scope(state_stream.close):
                read_tensorpack_to_staged_sink(
                    state_stream,
                    sink,
                    expected_file_byte_count=descriptor.state_tensorpack.byte_count,
                    expected_sha256=descriptor.state_tensorpack.sha256,
                    resource_budget=optimizer_state_resource_budget(
                        bindings.parameter_plan, descriptor.optimizer_variant
                    ),
                )
            ledger_stream = sources.neuron_reset_generation_ledger_source.open_source()
            with _cleanup_scope(ledger_stream.close):
                ledger = read_neuron_reset_generation_ledger_stream(
                    bindings.parameter_plan,
                    ledger_stream,
                    expected_byte_count=(descriptor.neuron_reset_generation_ledger.byte_count),
                    expected_sha256=descriptor.neuron_reset_generation_ledger.sha256,
                )
            state = sink.optimizer_state(parameter_generation_id)
            authenticated = _authenticate_optimizer_state(
                parameter_plan=bindings.parameter_plan,
                optimizer_configuration=optimizer_configuration,
                parameter_generation_id=parameter_generation_id,
                optimizer_state=state,
            )
            return OptimizerStateAndLedger(
                optimizer_state=authenticated.optimizer_state,
                neuron_reset_generation_ledger=ledger,
                source_configuration_sha256=descriptor.configuration_sha256,
            )


__all__ = [
    "OptimizerStateArtifactSources",
    "dump_state_to_stage_set",
    "load_state_from_sources",
]
