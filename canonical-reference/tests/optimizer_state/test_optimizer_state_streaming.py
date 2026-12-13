"""Bounded optimizer artifact staging, authentication, and cleanup proofs."""

from __future__ import annotations

from dataclasses import replace
from io import BytesIO
from typing import cast

import pytest

from kamerton_canonical.configuration import (
    ModelConfiguration,
    OptimizerConfiguration,
    OptimizerVariant,
)
from kamerton_canonical.data_type import FloatTensor
from kamerton_canonical.engine.registry import ParameterRegistry, parameter_fingerprint
from kamerton_canonical.optimizer.artifact_ports import (
    OptimizerArtifactMember,
    OptimizerBoundedByteSink,
    OptimizerBoundedByteSource,
)
from kamerton_canonical.optimizer.state_persistence import state_streaming as state_streaming_core
from kamerton_canonical.optimizer.state_persistence.state_artifact import (
    MAXIMUM_REGISTERED_OPTIMIZER_STATE_DESCRIPTOR_BYTE_COUNT,
    decode_optimizer_state_artifact,
    encode_optimizer_state_artifact,
    optimizer_state_artifact_sha256,
)
from kamerton_canonical.optimizer.state_persistence.state_codec import (
    OptimizerStateAndLedger,
    OptimizerStateBindings,
    dump_state,
)
from kamerton_canonical.optimizer.state_persistence.state_streaming import (
    OptimizerStateArtifactSources,
    dump_state_to_stage_set,
    load_state_from_sources,
)
from kamerton_canonical.optimizer.update.core import OptimizerStepResult
from kamerton_canonical.runner.optimizer_composition.optimizer_artifact_stage import (
    runner_optimizer_artifact_stage_set,
)
from kamerton_canonical.runner.optimizer_composition.optimizer_composition import apply_step
from tests.optimizer_state.optimizer_state_codec_support import (
    ForwardingStageSet,
    bindings,
    candidate,
    graph,
    optimizer,
    parameters,
)
from tests.optimizer_state.test_optimizer_registry_generation_refusals import (
    _continuation,
    _frozen_request,
)

_SHA256_HEX_LENGTH = 64


def test_should_preserve_later_generation_when_streamed_state_is_restored_and_continued() -> None:
    # Given: a committed all-frozen generation with independently authenticated parameter content
    model, optimizer_configuration, request = _frozen_request()
    first = apply_step(
        graph_configuration=model, optimizer_configuration=optimizer_configuration, request=request
    )
    expected_fingerprint = parameter_fingerprint(first.parameter_registry)
    state_candidate = replace(
        candidate(model, optimizer_configuration, request.parameter_registry),
        optimizer_state=first.optimizer_state,
    )
    sources = dump_state_to_stage_set(
        bindings=bindings(model, optimizer_configuration, first.parameter_registry),
        candidate=state_candidate,
        stage_set=runner_optimizer_artifact_stage_set(),
    )
    descriptor_sha = optimizer_state_artifact_sha256(sources.descriptor_bytes)
    descriptor = decode_optimizer_state_artifact(
        sources.descriptor_bytes,
        expected_byte_count=len(sources.descriptor_bytes),
        expected_sha256=descriptor_sha,
    )
    restored_parameters = ParameterRegistry(
        entries=first.parameter_registry,
        parameter_generation_id=descriptor.parameter_generation_id,
        parameter_fingerprint_sha256=expected_fingerprint,
    )
    # When: bounded load authenticates the same generation/content pair and continuation applies
    restored_state = load_state_from_sources(
        bindings=bindings(model, optimizer_configuration, restored_parameters),
        sources=sources,
        descriptor_byte_count=len(sources.descriptor_bytes),
        descriptor_sha256=descriptor_sha,
    )
    restored = OptimizerStepResult(
        parameter_registry=restored_parameters, optimizer_state=restored_state.optimizer_state
    )
    next_live = apply_step(
        graph_configuration=model,
        optimizer_configuration=optimizer_configuration,
        request=_continuation(request, first),
    )
    next_restored = apply_step(
        graph_configuration=model,
        optimizer_configuration=optimizer_configuration,
        request=_continuation(request, restored),
    )
    # Then: load preserves rather than recomputes generation, and both routes continue identically
    assert (
        restored_state.optimizer_state.parameter_generation_id
        == first.optimizer_state.parameter_generation_id
    )
    assert restored_state.optimizer_state.parameter_generation_id != expected_fingerprint
    assert (
        next_live.optimizer_state.parameter_generation_id
        == next_restored.optimizer_state.parameter_generation_id
    )
    assert parameter_fingerprint(next_live.parameter_registry) == parameter_fingerprint(
        next_restored.parameter_registry
    )


def _read(source: OptimizerBoundedByteSource, chunk_byte_count: int = 37) -> bytes:
    chunks: list[bytes] = []
    with source.open_source() as stream:
        remaining = source.byte_count
        while remaining:
            chunk = stream.read(min(remaining, chunk_byte_count))
            assert type(chunk) is bytes and 0 < len(chunk) <= chunk_byte_count
            chunks.append(chunk)
            remaining -= len(chunk)
        assert stream.read(1) == b""
    return b"".join(chunks)


def _dump(
    variant: OptimizerVariant,
) -> tuple[
    ModelConfiguration,
    OptimizerConfiguration,
    dict[str, FloatTensor],
    tuple[OptimizerStateAndLedger, OptimizerStateArtifactSources],
]:
    model = graph(variant)
    optimizer_configuration = optimizer(variant)
    registry = parameters(model)
    state_candidate = candidate(model, optimizer_configuration, registry)
    sources = dump_state_to_stage_set(
        bindings=bindings(model, optimizer_configuration, registry),
        candidate=state_candidate,
        stage_set=runner_optimizer_artifact_stage_set(),
    )
    return model, optimizer_configuration, registry, (state_candidate, sources)


class WhenOptimizerArtifactsUseBoundedSources:
    @pytest.mark.parametrize(
        "variant",
        ("adamw32", "hybrid_blockwise_adamw8bit"),
        ids=("adamw32", "hybrid_blockwise_adamw8bit"),
    )
    def should_match_the_tiny_adapter_and_round_trip_without_resident_contained_bytes(
        self, variant: OptimizerVariant
    ) -> None:
        model, optimizer_configuration, registry, pair = _dump(variant)
        state_candidate, sources = pair  # Given: bounded and in-memory equivalent artifacts
        buffered = dump_state(
            bindings=bindings(model, optimizer_configuration, registry),
            candidate=state_candidate,
        )

        assert sources.descriptor_bytes == buffered.descriptor_bytes
        assert _read(sources.state_tensorpack_source) == buffered.state_tensorpack_bytes
        assert (
            _read(sources.neuron_reset_generation_ledger_source)
            == buffered.neuron_reset_generation_ledger_bytes
        )
        descriptor = decode_optimizer_state_artifact(
            sources.descriptor_bytes,
            expected_byte_count=len(sources.descriptor_bytes),
            expected_sha256=optimizer_state_artifact_sha256(sources.descriptor_bytes),
        )
        assert descriptor.state_tensorpack.byte_count == sources.state_tensorpack_source.byte_count
        loaded = load_state_from_sources(  # When: bounded sources are authenticated and loaded
            bindings=bindings(model, optimizer_configuration, registry),
            sources=sources,
            descriptor_byte_count=len(sources.descriptor_bytes),
            descriptor_sha256=optimizer_state_artifact_sha256(sources.descriptor_bytes),
        )
        assert (  # Then: every artifact identity and reconstructed state matches exactly
            descriptor.neuron_reset_generation_ledger.byte_count
            == sources.neuron_reset_generation_ledger_source.byte_count
        )
        assert (
            dump_state(
                bindings=bindings(model, optimizer_configuration, registry),
                candidate=loaded,
            )
            == buffered
        )

    def should_refuse_a_descriptor_above_its_fixed_cap_before_opening_sources(self) -> None:
        source = _MemorySource(b"x")  # Given: an unopened source and an oversized descriptor
        oversized = b"x" * (MAXIMUM_REGISTERED_OPTIMIZER_STATE_DESCRIPTOR_BYTE_COUNT + 1)
        with pytest.raises(ValueError, match="registered metadata cap"):  # When: admitted
            OptimizerStateArtifactSources(
                descriptor_bytes=oversized,
                state_tensorpack_source=source,
                neuron_reset_generation_ledger_source=source,
            )
        assert source.open_count == 0  # Then: refusal happens before source opening

    def should_accept_fragmented_descriptor_reads_within_the_fixed_cap(self) -> None:
        source = _MemorySource(b"descriptor", fragment_byte_count=1)  # Given: one-byte fragments
        descriptor = state_streaming_core._read_descriptor(source)  # When: bounded read runs
        assert descriptor == b"descriptor"  # Then: it reconstructs the exact bytes


class _FailingDescriptorStage(ForwardingStageSet):
    def __init__(self, failure: BaseException | None = None) -> None:
        self.inner = runner_optimizer_artifact_stage_set()
        self.aborted = False
        self.failure = failure or OSError("injected descriptor staging failure")

    def open_member(
        self, member: OptimizerArtifactMember, maximum_byte_count: int
    ) -> OptimizerBoundedByteSink:
        if member == "descriptor":
            raise self.failure
        return super().open_member(member, maximum_byte_count)

    def abort(self) -> None:
        self.aborted = True
        self.inner.abort()


class WhenTheExactStageSetCannotComplete:
    def should_abort_every_private_member_when_the_last_member_fails(self) -> None:
        model = graph("adamw32")  # Given: a stage whose final descriptor member refuses
        optimizer_configuration = optimizer("adamw32")
        registry = parameters(model)
        stage = _FailingDescriptorStage()

        with pytest.raises(OSError, match="injected descriptor"):  # When: dump reaches it
            dump_state_to_stage_set(
                bindings=bindings(model, optimizer_configuration, registry),
                candidate=candidate(model, optimizer_configuration, registry),
                stage_set=stage,
            )
        assert stage.aborted  # Then: private members are aborted and cannot be reopened
        with pytest.raises(ValueError, match="not sealed"):
            stage.reopen("state_tensorpack")

    def should_abort_on_cancellation_before_the_set_completes(self) -> None:
        model = graph("adamw32")  # Given: descriptor-member opening is cancelled
        optimizer_configuration = optimizer("adamw32")
        registry = parameters(model)
        stage = _FailingDescriptorStage(KeyboardInterrupt())

        with pytest.raises(KeyboardInterrupt):  # When: cancellation crosses the dump boundary
            dump_state_to_stage_set(
                bindings=bindings(model, optimizer_configuration, registry),
                candidate=candidate(model, optimizer_configuration, registry),
                stage_set=stage,
            )
        assert stage.aborted  # Then: the incomplete transaction is aborted

    def should_abort_when_candidate_admission_refuses_before_any_member_opens(self) -> None:
        model = graph("adamw32")  # Given: an invalid state candidate and fresh stage
        optimizer_configuration = optimizer("adamw32")
        registry = parameters(model)
        stage = _FailingDescriptorStage()

        with pytest.raises(ValueError, match="exact OptimizerStateAndLedger"):
            dump_state_to_stage_set(  # When: admission refuses before member staging
                bindings=bindings(model, optimizer_configuration, registry),
                candidate=cast(OptimizerStateAndLedger, object()),
                stage_set=stage,
            )
        assert stage.aborted  # Then: the stage set is still aborted

    def should_refuse_completion_until_all_three_named_members_are_sealed(self) -> None:
        stage = runner_optimizer_artifact_stage_set()  # Given: only descriptor will be sealed
        sink = stage.open_member("descriptor", 1)
        assert sink.write(b"x") == 1
        sink.close()
        assert len(stage.seal("descriptor")) == _SHA256_HEX_LENGTH
        with pytest.raises(ValueError, match="incomplete"):  # When: completion is requested
            stage.complete()
        stage.abort()  # Then: refusal leaves the incomplete set abortable

    def should_close_its_lifecycle_after_successful_completion(self) -> None:
        model = graph("adamw32")  # Given: a stage completed by a successful dump
        optimizer_configuration = optimizer("adamw32")
        registry = parameters(model)
        stage = runner_optimizer_artifact_stage_set()
        sources = dump_state_to_stage_set(
            bindings=bindings(model, optimizer_configuration, registry),
            candidate=candidate(model, optimizer_configuration, registry),
            stage_set=stage,
        )

        with pytest.raises(ValueError, match="cannot be aborted"):  # When: callers reuse it
            stage.abort()
        with pytest.raises(ValueError, match="not sealed"):
            stage.reopen("state_tensorpack")
        assert _read(  # Then: reuse refuses while published sources remain readable
            sources.state_tensorpack_source
        )
        sources.close()


class _NonSeekableStream(BytesIO):
    def __init__(self, payload: bytes, owner: _MemorySource) -> None:
        super().__init__(payload)
        self._owner = owner

    def read(self, size: int | None = -1) -> bytes:
        requested = -1 if size is None else size
        if self._owner.fragment_byte_count is not None and (
            requested < 0 or requested > self._owner.fragment_byte_count
        ):
            requested = self._owner.fragment_byte_count
        self._owner.maximum_read = max(self._owner.maximum_read, requested)
        return super().read(requested)

    def seekable(self) -> bool:
        return False

    def seek(self, offset: int, whence: int = 0) -> int:
        del offset, whence
        raise OSError("non-seekable")


class _MemorySource:
    def __init__(self, payload: bytes, fragment_byte_count: int | None = None) -> None:
        self.payload = payload
        self.byte_count = len(payload)
        self.fragment_byte_count = fragment_byte_count
        self.open_count = 0
        self.maximum_read = 0
        self.closed = False

    def open_source(self) -> _NonSeekableStream:
        self.open_count += 1
        return _NonSeekableStream(self.payload, self)

    def close(self) -> None:
        self.closed = True


class WhenLoadConsumesNonSeekableSources:
    def should_close_sources_when_binding_admission_refuses(self) -> None:
        state_source = _MemorySource(b"state")  # Given: unopened sources and invalid bindings
        ledger_source = _MemorySource(b"ledger")
        sources = OptimizerStateArtifactSources(
            descriptor_bytes=b"descriptor",
            state_tensorpack_source=state_source,
            neuron_reset_generation_ledger_source=ledger_source,
        )

        with pytest.raises(ValueError, match="exact OptimizerStateBindings"):  # When: load refuses
            load_state_from_sources(
                bindings=cast(OptimizerStateBindings, object()),
                sources=sources,
                descriptor_byte_count=len(sources.descriptor_bytes),
                descriptor_sha256="0" * 64,
            )
        assert state_source.closed and ledger_source.closed  # Then: ownership closes both

    def should_authenticate_complete_sources_in_chunks_and_close_them(self) -> None:
        model = graph("adamw32")  # Given: complete non-seekable state and ledger sources
        optimizer_configuration = optimizer("adamw32")
        registry = parameters(model)
        state_candidate = candidate(model, optimizer_configuration, registry)
        buffered = dump_state(
            bindings=bindings(model, optimizer_configuration, registry),
            candidate=state_candidate,
        )
        state_source = _MemorySource(buffered.state_tensorpack_bytes)
        ledger_source = _MemorySource(buffered.neuron_reset_generation_ledger_bytes)
        sources = OptimizerStateArtifactSources(
            descriptor_bytes=buffered.descriptor_bytes,
            state_tensorpack_source=state_source,
            neuron_reset_generation_ledger_source=ledger_source,
        )

        loaded = load_state_from_sources(  # When: the bounded loader authenticates them
            bindings=bindings(model, optimizer_configuration, registry),
            sources=sources,
            descriptor_byte_count=len(buffered.descriptor_bytes),
            descriptor_sha256=optimizer_state_artifact_sha256(buffered.descriptor_bytes),
        )

        assert (  # Then: state round-trips within bounds and sources close
            dump_state(
                bindings=bindings(model, optimizer_configuration, registry),
                candidate=loaded,
            )
            == buffered
        )
        assert state_source.maximum_read <= 1 << 16
        assert ledger_source.maximum_read <= 1 << 16
        assert state_source.closed and ledger_source.closed

    def should_expose_no_candidate_when_one_contained_digest_is_wrong(self) -> None:
        model = graph("adamw32")  # Given: a descriptor with a forged ledger digest
        optimizer_configuration = optimizer("adamw32")
        registry = parameters(model)
        buffered = dump_state(
            bindings=bindings(model, optimizer_configuration, registry),
            candidate=candidate(model, optimizer_configuration, registry),
        )
        descriptor = decode_optimizer_state_artifact(
            buffered.descriptor_bytes,
            expected_byte_count=len(buffered.descriptor_bytes),
            expected_sha256=optimizer_state_artifact_sha256(buffered.descriptor_bytes),
        )
        forged = replace(
            descriptor,
            neuron_reset_generation_ledger=replace(
                descriptor.neuron_reset_generation_ledger, sha256="f" * 64
            ),
        )
        descriptor_bytes = encode_optimizer_state_artifact(forged)
        state_source = _MemorySource(buffered.state_tensorpack_bytes)
        ledger_source = _MemorySource(buffered.neuron_reset_generation_ledger_bytes)
        with pytest.raises(ValueError, match="SHA-256 mismatch"):  # When: loading authenticates
            load_state_from_sources(
                bindings=bindings(model, optimizer_configuration, registry),
                sources=OptimizerStateArtifactSources(
                    descriptor_bytes=descriptor_bytes,
                    state_tensorpack_source=state_source,
                    neuron_reset_generation_ledger_source=ledger_source,
                ),
                descriptor_byte_count=len(descriptor_bytes),
                descriptor_sha256=optimizer_state_artifact_sha256(descriptor_bytes),
            )
        assert state_source.closed and ledger_source.closed  # Then: none escapes; both close
