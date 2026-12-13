"""Adversarial cleanup precedence for bounded optimizer artifact operations."""

import hashlib
import struct
from io import BytesIO
from typing import BinaryIO, cast

import pytest

from kamerton_canonical.optimizer.artifact_ports import (
    OptimizerArtifactMember,
    OptimizerBoundedByteSink,
)
from kamerton_canonical.optimizer.neuron_reset.reset_material_stream import decode_reset_fp32_source
from kamerton_canonical.optimizer.state_persistence.state_codec import (
    OptimizerStateBindings,
    dump_state,
)
from kamerton_canonical.optimizer.state_persistence.state_streaming import (
    OptimizerStateArtifactSources,
    dump_state_to_stage_set,
    load_state_from_sources,
)
from kamerton_canonical.runner.optimizer_composition.optimizer_artifact_stage import (
    runner_optimizer_artifact_stage_set,
)
from tests.optimizer_state.optimizer_state_codec_support import (
    ForwardingStageSet,
    bindings,
    candidate,
    graph,
    optimizer,
    parameters,
)


class _FailingSink:
    def __init__(self) -> None:
        self.close_count = 0

    def write(self, payload: bytes | bytearray | memoryview, /) -> int:
        del payload
        raise LookupError("primary descriptor write refusal")

    def close(self) -> None:
        self.close_count += 1
        raise RuntimeError("descriptor close failure")


class _FailingCleanupStage(ForwardingStageSet):
    def __init__(self) -> None:
        self.inner = runner_optimizer_artifact_stage_set()
        self.descriptor_sink = _FailingSink()
        self.abort_count = 0

    def open_member(
        self, member: OptimizerArtifactMember, maximum_byte_count: int
    ) -> OptimizerBoundedByteSink:
        if member == "descriptor":
            return self.descriptor_sink
        return super().open_member(member, maximum_byte_count)

    def abort(self) -> None:
        self.abort_count += 1
        try:
            self.inner.abort()
        finally:
            raise KeyboardInterrupt("stage abort cancellation")


class _ThrowingCloseSource:
    def __init__(self, payload: bytes, close_failure: BaseException) -> None:
        self._payload = payload
        self._close_failure = close_failure
        self.close_count = 0

    @property
    def byte_count(self) -> int:
        return len(self._payload)

    def open_source(self) -> BinaryIO:
        return BytesIO(self._payload)

    def close(self) -> None:
        self.close_count += 1
        raise self._close_failure


class _MutableExtentSource:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload
        self.fail_extent = False
        self.close_count = 0

    @property
    def byte_count(self) -> int:
        if self.fail_extent:
            raise LookupError("extent failure")
        return len(self._payload)

    def open_source(self) -> BinaryIO:
        return BytesIO(self._payload)

    def close(self) -> None:
        self.close_count += 1


class _ReadFailureStream(BytesIO):
    def __init__(self, payload: bytes) -> None:
        super().__init__(payload)
        self.close_count = 0

    def read(self, size: int | None = -1) -> bytes:
        del size
        raise LookupError("primary reset read refusal")

    def close(self) -> None:
        self.close_count += 1
        super().close()
        raise KeyboardInterrupt("reset stream close cancellation")


class _ReadFailureSource:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload
        self.stream: _ReadFailureStream | None = None

    @property
    def byte_count(self) -> int:
        return len(self._payload)

    def open_source(self) -> BinaryIO:
        self.stream = _ReadFailureStream(self._payload)
        return self.stream

    def close(self) -> None:
        pass


class _CloseFailureStream(BytesIO):
    def __init__(self, payload: bytes) -> None:
        super().__init__(payload)
        self.close_count = 0

    def close(self) -> None:
        if self.closed:
            return
        self.close_count += 1
        super().close()
        raise RuntimeError("reset stream close failure")


class _CloseFailureSource:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload
        self.stream: _CloseFailureStream | None = None

    @property
    def byte_count(self) -> int:
        return len(self._payload)

    def open_source(self) -> BinaryIO:
        self.stream = _CloseFailureStream(self._payload)
        return self.stream

    def close(self) -> None:
        pass


class WhenCleanupAlsoFails:
    def should_preserve_dump_refusal_and_attempt_close_and_abort(self) -> None:
        # Given: a staged dump whose primary write, close, and abort all fail
        model = graph("adamw32")
        optimizer_configuration = optimizer("adamw32")
        registry = parameters(model)
        stage = _FailingCleanupStage()

        # When: the dump transaction encounters the primary write refusal
        with pytest.raises(LookupError, match="primary descriptor write refusal"):
            dump_state_to_stage_set(
                bindings=bindings(model, optimizer_configuration, registry),
                candidate=candidate(model, optimizer_configuration, registry),
                stage_set=stage,
            )

        # Then: it preserves that refusal after attempting both cleanup actions
        assert stage.descriptor_sink.close_count == 1
        assert stage.abort_count == 1

    def should_preserve_load_refusal_and_attempt_every_source_close(self) -> None:
        # Given: authenticated sources whose close operations also fail
        model = graph("adamw32")
        optimizer_configuration = optimizer("adamw32")
        registry = parameters(model)
        buffered = dump_state(
            bindings=bindings(model, optimizer_configuration, registry),
            candidate=candidate(model, optimizer_configuration, registry),
        )
        state_source = _ThrowingCloseSource(
            buffered.state_tensorpack_bytes, RuntimeError("first close failure")
        )
        ledger_source = _ThrowingCloseSource(
            buffered.neuron_reset_generation_ledger_bytes,
            KeyboardInterrupt("second close cancellation"),
        )

        # When: loading refuses the descriptor digest before reading either source
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            load_state_from_sources(
                bindings=bindings(model, optimizer_configuration, registry),
                sources=OptimizerStateArtifactSources(
                    descriptor_bytes=buffered.descriptor_bytes,
                    state_tensorpack_source=state_source,
                    neuron_reset_generation_ledger_source=ledger_source,
                ),
                descriptor_byte_count=len(buffered.descriptor_bytes),
                descriptor_sha256="f" * 64,
            )

        # Then: the primary refusal survives after both closes are attempted
        assert state_source.close_count == 1
        assert ledger_source.close_count == 1

    def should_surface_first_cleanup_failure_after_attempting_every_close(self) -> None:
        # Given: two artifact sources that fail differently during close
        first = _ThrowingCloseSource(b"state", RuntimeError("first close failure"))
        second = _ThrowingCloseSource(b"ledger", KeyboardInterrupt("second close cancellation"))
        sources = OptimizerStateArtifactSources(
            descriptor_bytes=b"descriptor",
            state_tensorpack_source=first,
            neuron_reset_generation_ledger_source=second,
        )

        # When: their aggregate owner closes them
        with pytest.raises(RuntimeError, match="first close failure"):
            sources.close()

        # Then: the first failure is surfaced after both close attempts
        assert first.close_count == 1
        assert second.close_count == 1

    def should_preserve_reset_read_refusal_when_stream_close_cancels(self) -> None:
        # Given: a reset source whose read and stream close both fail
        payload = struct.pack("<f", 1.0)
        source = _ReadFailureSource(payload)

        # When: reset decoding reaches the primary read refusal
        with pytest.raises(LookupError, match="primary reset read refusal"):
            decode_reset_fp32_source(
                source,
                expected_element_count=1,
                expected_sha256=hashlib.sha256(payload).hexdigest(),
            )

        # Then: the read refusal survives and stream cleanup was attempted
        assert source.stream is not None
        assert source.stream.close_count == 1


class WhenArtifactSourceAdmissionFails:
    def should_own_cleanup_before_snapshotting_a_hostile_extent(self) -> None:
        # Given: admitted sources whose state extent becomes hostile
        model = graph("adamw32")
        optimizer_configuration = optimizer("adamw32")
        registry = parameters(model)
        buffered = dump_state(
            bindings=bindings(model, optimizer_configuration, registry),
            candidate=candidate(model, optimizer_configuration, registry),
        )
        state_source = _MutableExtentSource(buffered.state_tensorpack_bytes)
        ledger_source = _MutableExtentSource(buffered.neuron_reset_generation_ledger_bytes)
        sources = OptimizerStateArtifactSources(
            descriptor_bytes=buffered.descriptor_bytes,
            state_tensorpack_source=state_source,
            neuron_reset_generation_ledger_source=ledger_source,
        )
        state_source.fail_extent = True

        # When: loading snapshots the source extents
        with pytest.raises(LookupError, match="extent failure"):
            load_state_from_sources(
                bindings=bindings(model, optimizer_configuration, registry),
                sources=sources,
                descriptor_byte_count=len(buffered.descriptor_bytes),
                descriptor_sha256="f" * 64,
            )

        # Then: ownership guarantees both sources are closed
        assert state_source.close_count == 1
        assert ledger_source.close_count == 1

    def should_close_discoverable_peers_when_the_exact_dto_is_incomplete(self) -> None:
        # Given: a malformed source DTO whose two peers remain discoverable
        state_source = _MutableExtentSource(b"state")
        ledger_source = _MutableExtentSource(b"ledger")
        sources = object.__new__(OptimizerStateArtifactSources)
        object.__setattr__(sources, "state_tensorpack_source", state_source)
        object.__setattr__(sources, "neuron_reset_generation_ledger_source", ledger_source)

        # When: loading refuses the incomplete DTO
        with pytest.raises(ValueError, match="complete OptimizerStateArtifactSources"):
            load_state_from_sources(
                bindings=cast(OptimizerStateBindings, object()),
                sources=sources,
                descriptor_byte_count=1,
                descriptor_sha256="f" * 64,
            )

        # Then: both discoverable sources are still closed
        assert state_source.close_count == 1
        assert ledger_source.close_count == 1

    def should_preserve_reset_digest_refusal_when_stream_close_fails(self) -> None:
        # Given: a reset source with the wrong digest and a failing close
        payload = struct.pack("<f", 1.0)
        source = _CloseFailureSource(payload)

        # When: reset decoding authenticates the payload
        with pytest.raises(ValueError, match="payload SHA-256 mismatch"):
            decode_reset_fp32_source(
                source,
                expected_element_count=1,
                expected_sha256="f" * 64,
            )

        # Then: the digest refusal survives and stream cleanup was attempted
        assert source.stream is not None
        assert source.stream.close_count == 1
