"""Bounded streaming for the fixed neuron-reset-generation ledger wire form."""

import hashlib
import hmac
from collections.abc import Iterator
from typing import BinaryIO, Final

from ...errors import CanonicalReferenceError
from ..cohorts import optimizer_cohort_layout
from ..ports import OptimizerParameterPlan
from ..state_persistence.state_artifact import PayloadIdentity
from .neuron_reset_ledger import (
    _MAXIMUM_NEURON_RESET_GENERATION,
    NeuronResetGenerationEntry,
    NeuronResetGenerationLedger,
    _require_sha256,
    validate_neuron_reset_generation_ledger,
)

_MAXIMUM_U64: Final = (1 << 64) - 1
_CHUNK_BYTE_COUNT: Final = 1 << 16
_PREFIX: Final = b'{"initialization_event_identity_sha256":"'
_ENTRIES: Final = b'","neuron_reset_generation_entries":['
_ENTRY_BLOCK: Final = b'{"block_number":"'
_ENTRY_INTERMEDIATE: Final = b'","intermediate_index":"'
_ENTRY_GENERATION: Final = b'","neuron_reset_generation":'
_SUFFIX: Final = b'],"schema":"kamerton.neuron-reset-generation-ledger/v1"}'


def _checked_extent(value: object, role: str) -> int:
    if type(value) is not int or not 1 <= value <= _MAXIMUM_U64:
        raise CanonicalReferenceError(f"{role} must be a positive unsigned-u64 integer")
    return value


def _entry_bytes(entry: NeuronResetGenerationEntry) -> bytes:
    return b"".join(
        (
            _ENTRY_BLOCK,
            str(entry.block_number).encode("ascii"),
            _ENTRY_INTERMEDIATE,
            str(entry.intermediate_index).encode("ascii"),
            _ENTRY_GENERATION,
            str(entry.neuron_reset_generation).encode("ascii"),
            b"}",
        )
    )


def neuron_reset_generation_ledger_chunks(
    parameter_plan: OptimizerParameterPlan,
    ledger: NeuronResetGenerationLedger,
) -> Iterator[bytes]:
    """Yield the exact canonical ledger in bounded immutable fragments."""

    validate_neuron_reset_generation_ledger(parameter_plan, ledger)
    yield _PREFIX
    yield ledger.initialization_event_identity_sha256.encode("ascii")
    yield _ENTRIES
    for entry_number, entry in enumerate(ledger.neuron_reset_generation_entries):
        if entry_number:
            yield b","
        yield _entry_bytes(entry)
    yield _SUFFIX


def neuron_reset_generation_ledger_stream_identity(
    parameter_plan: OptimizerParameterPlan,
    ledger: NeuronResetGenerationLedger,
) -> PayloadIdentity:
    """Derive exact stream identity without retaining the serialized ledger."""

    digest = hashlib.sha256()
    byte_count = 0
    for chunk in neuron_reset_generation_ledger_chunks(parameter_plan, ledger):
        byte_count += len(chunk)
        if byte_count > _MAXIMUM_U64:
            raise CanonicalReferenceError("neuron reset ledger extent exceeds unsigned u64")
        digest.update(chunk)
    return PayloadIdentity(byte_count=byte_count, sha256=digest.hexdigest())


def write_neuron_reset_generation_ledger_stream(
    sink: BinaryIO,
    parameter_plan: OptimizerParameterPlan,
    ledger: NeuronResetGenerationLedger,
) -> PayloadIdentity:
    """Write canonical ledger chunks with exact forward-progress accounting."""

    if not callable(getattr(sink, "write", None)):
        raise CanonicalReferenceError("neuron reset ledger sink must provide binary writes")
    digest = hashlib.sha256()
    byte_count = 0
    for chunk in neuron_reset_generation_ledger_chunks(parameter_plan, ledger):
        view = memoryview(chunk)
        offset = 0
        while offset < len(view):
            written = sink.write(view[offset:])
            if type(written) is not int or not 0 < written <= len(view) - offset:
                raise CanonicalReferenceError("neuron reset ledger sink made no forward progress")
            digest.update(view[offset : offset + written])
            offset += written
            byte_count += written
            if byte_count > _MAXIMUM_U64:
                raise CanonicalReferenceError("neuron reset ledger extent exceeds unsigned u64")
    return PayloadIdentity(byte_count=byte_count, sha256=digest.hexdigest())


class _Reader:
    def __init__(self, source: BinaryIO, byte_count: int) -> None:
        if not callable(getattr(source, "read", None)):
            raise CanonicalReferenceError("neuron reset ledger source must provide binary reads")
        self._source = source
        self._remaining = byte_count
        self._buffer = b""
        self._offset = 0
        self._sha256 = hashlib.sha256()

    def _fill(self) -> None:
        if self._offset < len(self._buffer):
            return
        if self._remaining == 0:
            raise CanonicalReferenceError("neuron reset ledger is truncated")
        requested = min(self._remaining, _CHUNK_BYTE_COUNT)
        chunk = self._source.read(requested)
        if type(chunk) is not bytes or not chunk or len(chunk) > requested:
            raise CanonicalReferenceError("neuron reset ledger source violates its byte bound")
        self._remaining -= len(chunk)
        self._sha256.update(chunk)
        self._buffer = chunk
        self._offset = 0

    def one(self) -> int:
        self._fill()
        value = self._buffer[self._offset]
        self._offset += 1
        return value

    def expect(self, expected: bytes) -> None:
        for expected_byte in expected:
            if self.one() != expected_byte:
                raise CanonicalReferenceError("neuron reset ledger is not exact canonical v1 JSON")

    def decimal(self, *, quoted: bool, maximum: int, role: str) -> int:
        # The opening quote is part of each fixed quoted-field prefix.
        terminator = ord('"') if quoted else ord("}")
        maximum_digits = len(str(maximum))
        value = 0
        digits = 0
        leading_zero = False
        while True:
            character = self.one()
            if character == terminator:
                break
            if not ord("0") <= character <= ord("9") or digits == maximum_digits:
                raise CanonicalReferenceError(f"{role} is not canonical unsigned decimal")
            if digits == 0:
                leading_zero = character == ord("0")
            elif leading_zero:
                raise CanonicalReferenceError(f"{role} is not canonical unsigned decimal")
            value = value * 10 + character - ord("0")
            digits += 1
        if digits == 0 or value > maximum:
            raise CanonicalReferenceError(f"{role} is outside its authenticated bound")
        return value

    def finish(self, expected_sha256: str) -> None:
        if self._offset != len(self._buffer) or self._remaining:
            raise CanonicalReferenceError("neuron reset ledger has trailing bytes")
        trailing = self._source.read(1)
        if type(trailing) is not bytes or trailing:
            raise CanonicalReferenceError("neuron reset ledger source violates its byte bound")
        if not hmac.compare_digest(self._sha256.hexdigest(), expected_sha256):
            raise CanonicalReferenceError("neuron reset generation ledger SHA-256 mismatch")


def _maximum_ledger_byte_count(parameter_plan: OptimizerParameterPlan) -> int:
    layout = optimizer_cohort_layout(parameter_plan)
    entry_count = layout.block_count * layout.intermediate_width
    fixed = len(_PREFIX) + 64 + len(_ENTRIES) + len(_SUFFIX)
    if entry_count == 0:
        return fixed
    largest_entry = (
        len(_ENTRY_BLOCK)
        + len(str(layout.block_count - 1))
        + len(_ENTRY_INTERMEDIATE)
        + len(str(layout.intermediate_width - 1))
        + len(_ENTRY_GENERATION)
        + len(str(_MAXIMUM_NEURON_RESET_GENERATION))
        + 1
    )
    return min(_MAXIMUM_U64, fixed + entry_count * largest_entry + entry_count - 1)


def read_neuron_reset_generation_ledger_stream(
    parameter_plan: OptimizerParameterPlan,
    source: BinaryIO,
    *,
    expected_byte_count: int,
    expected_sha256: str,
) -> NeuronResetGenerationLedger:
    """Parse the fixed canonical ledger from one bounded non-seekable source."""

    count = _checked_extent(expected_byte_count, "neuron reset ledger byte count")
    digest = _require_sha256(expected_sha256, "neuron reset generation ledger")
    if count > _maximum_ledger_byte_count(parameter_plan):
        raise CanonicalReferenceError("neuron reset ledger exceeds its parameter-plan bound")
    layout = optimizer_cohort_layout(parameter_plan)
    reader = _Reader(source, count)
    reader.expect(_PREFIX)
    try:
        identity = bytes(reader.one() for _ in range(64)).decode("ascii", errors="strict")
    except UnicodeDecodeError as error:
        raise CanonicalReferenceError(
            "initialization_event_identity_sha256 must be strict ASCII"
        ) from error
    _require_sha256(identity, "initialization_event_identity_sha256")
    reader.expect(_ENTRIES)
    entries: list[NeuronResetGenerationEntry] = []
    if reader.one() != ord("]"):
        # The first byte belongs to the exact object prefix already inspected above.
        reader._offset -= 1
        while True:
            reader.expect(_ENTRY_BLOCK)
            block_number = reader.decimal(
                quoted=True,
                maximum=layout.block_count - 1,
                role="block_number",
            )
            reader.expect(_ENTRY_INTERMEDIATE[1:])
            intermediate_index = reader.decimal(
                quoted=True,
                maximum=layout.intermediate_width - 1,
                role="intermediate_index",
            )
            reader.expect(_ENTRY_GENERATION[1:])
            generation = reader.decimal(
                quoted=False,
                maximum=_MAXIMUM_NEURON_RESET_GENERATION,
                role="neuron_reset_generation",
            )
            entries.append(
                NeuronResetGenerationEntry(
                    block_number=block_number,
                    intermediate_index=intermediate_index,
                    neuron_reset_generation=generation,
                )
            )
            separator = reader.one()
            if separator == ord("]"):
                break
            if separator != ord(","):
                raise CanonicalReferenceError("neuron reset ledger is not exact canonical v1 JSON")
    reader.expect(_SUFFIX[1:])
    reader.finish(digest)
    ledger = NeuronResetGenerationLedger(
        initialization_event_identity_sha256=identity,
        neuron_reset_generation_entries=tuple(entries),
    )
    validate_neuron_reset_generation_ledger(parameter_plan, ledger)
    return ledger


__all__ = [
    "neuron_reset_generation_ledger_chunks",
    "neuron_reset_generation_ledger_stream_identity",
    "read_neuron_reset_generation_ledger_stream",
    "write_neuron_reset_generation_ledger_stream",
]
