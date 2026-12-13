"""Bounded streaming proofs for the canonical neuron-reset-generation ledger."""

from __future__ import annotations

import hashlib
from collections.abc import Buffer, Callable
from io import BytesIO
from typing import BinaryIO, cast

import pytest

from kamerton_canonical.configuration import ModelConfiguration, plan_parameter_shapes
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.neuron_reset import neuron_reset_ledger_stream as stream_core
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    NeuronResetGenerationEntry,
    NeuronResetGenerationLedger,
    create_neuron_reset_generation_ledger_root,
    encode_neuron_reset_generation_ledger,
)
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger_stream import (
    neuron_reset_generation_ledger_chunks,
    neuron_reset_generation_ledger_stream_identity,
    read_neuron_reset_generation_ledger_stream,
    write_neuron_reset_generation_ledger_stream,
)
from kamerton_canonical.optimizer.ports import OptimizerParameterPlan

_INITIALIZATION_IDENTITY = "01" * 32


def _parameter_plan() -> OptimizerParameterPlan:
    return plan_parameter_shapes(
        ModelConfiguration(
            input_width=2,
            model_width=2,
            intermediate_width=3,
            block_count=2,
            output_width=2,
            rms_epsilon=1.0e-6,
            output_bias=False,
        )
    )


def _populated_ledger() -> NeuronResetGenerationLedger:
    return NeuronResetGenerationLedger(
        initialization_event_identity_sha256=_INITIALIZATION_IDENTITY,
        neuron_reset_generation_entries=(
            NeuronResetGenerationEntry(
                block_number=0,
                intermediate_index=1,
                neuron_reset_generation=2,
            ),
            NeuronResetGenerationEntry(
                block_number=1,
                intermediate_index=2,
                neuron_reset_generation=30_023_997,
            ),
        ),
    )


class _FragmentedSource(BytesIO):
    def __init__(self, payload: bytes, fragment_byte_count: int = 3) -> None:
        super().__init__(payload)
        self._fragment_byte_count = fragment_byte_count

    def read(self, size: int | None = -1, /) -> bytes:
        requested = -1 if size is None else size
        if requested < 0 or requested > self._fragment_byte_count:
            requested = self._fragment_byte_count
        return super().read(requested)


class _FragmentedSink(BytesIO):
    def __init__(self, fragment_byte_count: int = 2) -> None:
        super().__init__()
        self._fragment_byte_count = fragment_byte_count

    def write(self, payload: Buffer, /) -> int:
        return super().write(memoryview(payload)[: self._fragment_byte_count])


class _ForeignRead:
    def __init__(self, value: object) -> None:
        self._value = value

    def read(self, _size: int = -1, /) -> object:
        return self._value


class _ForeignWrite:
    def __init__(self, value: object) -> None:
        self._value = value

    def write(self, _payload: memoryview, /) -> object:
        return self._value


@pytest.fixture(
    params=(
        pytest.param(
            create_neuron_reset_generation_ledger_root(_INITIALIZATION_IDENTITY),
            id="empty-root",
        ),
        pytest.param(_populated_ledger(), id="multiple-entries"),
    )
)
def ledger_case(request: pytest.FixtureRequest) -> NeuronResetGenerationLedger:
    return cast(NeuronResetGenerationLedger, request.param)


class WhenLedgerBytesCrossTheStreamingBoundary:
    def should_match_the_frozen_codec_when_chunks_stream(
        self, ledger_case: NeuronResetGenerationLedger
    ) -> None:
        # Given: one valid ledger and its frozen whole-bytes encoding
        parameter_plan = _parameter_plan()
        expected = encode_neuron_reset_generation_ledger(parameter_plan, ledger_case)

        # When: bounded chunk generation streams the value
        chunks = tuple(neuron_reset_generation_ledger_chunks(parameter_plan, ledger_case))

        # Then: joining the chunks reproduces the frozen codec exactly
        assert b"".join(chunks) == expected

    def should_match_the_frozen_codec_when_identity_streams(
        self, ledger_case: NeuronResetGenerationLedger
    ) -> None:
        # Given: one valid ledger and its frozen whole-bytes encoding
        parameter_plan = _parameter_plan()
        expected = encode_neuron_reset_generation_ledger(parameter_plan, ledger_case)

        # When: bounded identity derivation streams the value
        identity = neuron_reset_generation_ledger_stream_identity(parameter_plan, ledger_case)

        # Then: its extent and digest match the frozen codec
        assert identity.byte_count == len(expected)
        assert identity.sha256 == hashlib.sha256(expected).hexdigest()

    def should_match_the_frozen_codec_when_fragmented_writer_streams(
        self, ledger_case: NeuronResetGenerationLedger
    ) -> None:
        # Given: one valid ledger, its frozen bytes, and a fragmented sink
        parameter_plan = _parameter_plan()
        expected = encode_neuron_reset_generation_ledger(parameter_plan, ledger_case)
        sink = _FragmentedSink()

        # When: the bounded writer streams the value
        identity = write_neuron_reset_generation_ledger_stream(sink, parameter_plan, ledger_case)

        # Then: emitted bytes and their identity match the frozen codec
        assert sink.getvalue() == expected
        assert identity.byte_count == len(expected)
        assert identity.sha256 == hashlib.sha256(expected).hexdigest()

    def should_round_trip_the_value_when_fragmented_reader_streams(
        self, ledger_case: NeuronResetGenerationLedger
    ) -> None:
        # Given: one valid ledger exposed through a fragmented source
        parameter_plan = _parameter_plan()
        expected = encode_neuron_reset_generation_ledger(parameter_plan, ledger_case)

        # When: the bounded reader streams and authenticates the bytes
        decoded = read_neuron_reset_generation_ledger_stream(
            parameter_plan,
            _FragmentedSource(expected),
            expected_byte_count=len(expected),
            expected_sha256=hashlib.sha256(expected).hexdigest(),
        )

        # Then: the immutable ledger value round trips exactly
        assert decoded == ledger_case

    @pytest.mark.parametrize(
        "extent",
        (
            pytest.param(True, id="boolean"),
            pytest.param(0, id="zero"),
            pytest.param(-1, id="negative"),
            pytest.param(1 << 64, id="above-u64"),
        ),
    )
    def should_refuse_a_foreign_or_unbounded_declared_extent(self, extent: object) -> None:
        # Given: an expected extent outside the positive unsigned-u64 domain
        ledger = create_neuron_reset_generation_ledger_root(_INITIALIZATION_IDENTITY)
        payload = encode_neuron_reset_generation_ledger(_parameter_plan(), ledger)

        # When: streaming admission validates the extent
        # Then: it refuses before parsing any ledger bytes
        with pytest.raises(CanonicalReferenceError, match="positive unsigned-u64"):
            read_neuron_reset_generation_ledger_stream(
                _parameter_plan(),
                BytesIO(payload),
                expected_byte_count=cast(int, extent),
                expected_sha256=hashlib.sha256(payload).hexdigest(),
            )

    def should_refuse_an_extent_above_the_authenticated_parameter_plan_bound(self) -> None:
        # Given: a valid source whose declared extent exceeds the graph-derived maximum
        ledger = create_neuron_reset_generation_ledger_root(_INITIALIZATION_IDENTITY)
        payload = encode_neuron_reset_generation_ledger(_parameter_plan(), ledger)

        # When: bounded admission compares the extent with the parameter plan
        # Then: the oversized claim refuses without consuming the source
        source = BytesIO(payload)
        with pytest.raises(CanonicalReferenceError, match="parameter-plan bound"):
            read_neuron_reset_generation_ledger_stream(
                _parameter_plan(),
                source,
                expected_byte_count=10_000,
                expected_sha256=hashlib.sha256(payload).hexdigest(),
            )
        assert source.tell() == 0


class WhenLedgerStreamingPortsViolateTheirContracts:
    @pytest.mark.parametrize(
        ("sink", "message"),
        (
            pytest.param(object(), "must provide binary writes", id="missing-write"),
            pytest.param(_ForeignWrite(None), "no forward progress", id="none"),
            pytest.param(_ForeignWrite(False), "no forward progress", id="boolean"),
            pytest.param(_ForeignWrite(0), "no forward progress", id="zero"),
            pytest.param(_ForeignWrite(1 << 20), "no forward progress", id="oversized"),
        ),
    )
    def should_refuse_a_non_binary_or_nonprogressing_sink(self, sink: object, message: str) -> None:
        # Given: a sink that cannot honor exact bounded binary writes
        ledger = create_neuron_reset_generation_ledger_root(_INITIALIZATION_IDENTITY)

        # When: the streaming writer attempts its first fragment
        # Then: the invalid port refuses without returning an identity
        with pytest.raises(CanonicalReferenceError, match=message):
            write_neuron_reset_generation_ledger_stream(
                cast(BinaryIO, sink), _parameter_plan(), ledger
            )

    @pytest.mark.parametrize(
        ("source", "message"),
        (
            pytest.param(object(), "must provide binary reads", id="missing-read"),
            pytest.param(_ForeignRead(bytearray(b"x")), "violates its byte bound", id="mutable"),
            pytest.param(_ForeignRead(b""), "violates its byte bound", id="empty"),
            pytest.param(_ForeignRead(b"xx"), "violates its byte bound", id="oversized"),
        ),
    )
    def should_refuse_a_non_binary_or_nonprogressing_source(
        self, source: object, message: str
    ) -> None:
        # Given: a source that cannot honor a one-byte bounded read
        # When: the parser requests its first byte
        # Then: the invalid port refuses before exposing a ledger
        with pytest.raises(CanonicalReferenceError, match=message):
            read_neuron_reset_generation_ledger_stream(
                _parameter_plan(),
                cast(BinaryIO, source),
                expected_byte_count=1,
                expected_sha256="0" * 64,
            )

    def should_refuse_when_stream_identity_exceeds_u64(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a deliberately tiny stand-in for the unsigned-u64 accounting ceiling
        ledger = create_neuron_reset_generation_ledger_root(_INITIALIZATION_IDENTITY)
        monkeypatch.setattr(stream_core, "_MAXIMUM_U64", 10)

        # When: stream identity derivation crosses that ceiling
        # Then: accounting refuses rather than wrapping
        with pytest.raises(CanonicalReferenceError, match="extent exceeds"):
            neuron_reset_generation_ledger_stream_identity(_parameter_plan(), ledger)

    def should_refuse_when_stream_writing_exceeds_u64(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a deliberately tiny stand-in for the unsigned-u64 accounting ceiling
        ledger = create_neuron_reset_generation_ledger_root(_INITIALIZATION_IDENTITY)
        monkeypatch.setattr(stream_core, "_MAXIMUM_U64", 10)

        # When: stream writing crosses that ceiling
        # Then: accounting refuses rather than wrapping
        with pytest.raises(CanonicalReferenceError, match="extent exceeds"):
            write_neuron_reset_generation_ledger_stream(BytesIO(), _parameter_plan(), ledger)


def _replace_once(payload: bytes, old: bytes, new: bytes) -> bytes:
    assert payload.count(old) == 1
    return payload.replace(old, new, 1)


class WhenStreamedLedgerBytesAreNotTheExactCanonicalForm:
    @pytest.mark.parametrize(
        ("mutate", "message"),
        (
            pytest.param(
                lambda value: bytes((0xFF,)) + value[1:],
                "not exact canonical",
                id="wrong-prefix",
            ),
            pytest.param(
                lambda value: _replace_once(value, b'"01', b'"\xff1'),
                "strict ASCII",
                id="non-ascii-identity",
            ),
            pytest.param(
                lambda value: _replace_once(value, b'"01', b'"g1'),
                "lowercase SHA-256",
                id="non-hex-identity",
            ),
            pytest.param(
                lambda value: _replace_once(value, b'"block_number":"0"', b'"block_number":""'),
                "outside its authenticated bound",
                id="empty-block-number",
            ),
            pytest.param(
                lambda value: _replace_once(value, b'"block_number":"0"', b'"block_number":"00"'),
                "not canonical unsigned decimal",
                id="leading-zero-block-number",
            ),
            pytest.param(
                lambda value: _replace_once(value, b'"block_number":"0"', b'"block_number":"x"'),
                "not canonical unsigned decimal",
                id="nondigit-block-number",
            ),
            pytest.param(
                lambda value: _replace_once(value, b'"block_number":"0"', b'"block_number":"2"'),
                "outside its authenticated bound",
                id="block-number-above-plan",
            ),
            pytest.param(
                lambda value: _replace_once(
                    value, b'"intermediate_index":"1"', b'"intermediate_index":"3"'
                ),
                "outside its authenticated bound",
                id="intermediate-index-above-plan",
            ),
            pytest.param(
                lambda value: _replace_once(
                    value, b'"neuron_reset_generation":2', b'"neuron_reset_generation":30023998'
                ),
                "outside its authenticated bound",
                id="generation-above-contract",
            ),
            pytest.param(
                lambda value: _replace_once(value, b'}],"schema"', b'}x],"schema"'),
                "not exact canonical",
                id="invalid-entry-separator",
            ),
            pytest.param(
                lambda value: _replace_once(value, b'},{"block_number"', b'}x{"block_number"'),
                "not exact canonical",
                id="invalid-between-entry-separator",
            ),
            pytest.param(
                lambda value: value + b"\n",
                "trailing bytes",
                id="trailing-declared-byte",
            ),
        ),
    )
    def should_refuse_a_mutated_payload(
        self, mutate: Callable[[bytes], bytes], message: str
    ) -> None:
        # Given: one adjacent mutation of a valid populated ledger
        parameter_plan = _parameter_plan()
        payload = encode_neuron_reset_generation_ledger(parameter_plan, _populated_ledger())
        mutated = mutate(payload)

        # When: the bounded reader parses and authenticates the complete mutation
        # Then: no partially decoded ledger escapes
        with pytest.raises(CanonicalReferenceError, match=message):
            read_neuron_reset_generation_ledger_stream(
                parameter_plan,
                BytesIO(mutated),
                expected_byte_count=len(mutated),
                expected_sha256=hashlib.sha256(mutated).hexdigest(),
            )

    @pytest.mark.parametrize(
        ("declared_delta", "payload_suffix", "digest", "message"),
        (
            pytest.param(-1, b"", "exact", "truncated", id="short-declaration"),
            pytest.param(1, b"", "exact", "trailing bytes", id="long-declaration"),
            pytest.param(0, b"x", "exact", "violates its byte bound", id="hidden-byte"),
            pytest.param(0, b"", "wrong", "SHA-256 mismatch", id="wrong-digest"),
        ),
    )
    def should_refuse_extent_and_digest_mismatches(
        self, declared_delta: int, payload_suffix: bytes, digest: str, message: str
    ) -> None:
        # Given: valid bytes paired with one inconsistent extent, tail, or digest claim
        parameter_plan = _parameter_plan()
        payload = encode_neuron_reset_generation_ledger(
            parameter_plan,
            create_neuron_reset_generation_ledger_root(_INITIALIZATION_IDENTITY),
        )
        expected_sha256 = hashlib.sha256(payload).hexdigest() if digest == "exact" else "0" * 64

        # When: final stream authentication checks the complete source
        # Then: the inconsistent claim refuses
        with pytest.raises(CanonicalReferenceError, match=message):
            read_neuron_reset_generation_ledger_stream(
                parameter_plan,
                BytesIO(payload + payload_suffix),
                expected_byte_count=len(payload) + declared_delta,
                expected_sha256=expected_sha256,
            )
