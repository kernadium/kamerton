"""Authenticated optimizer-state state ledger admission."""

from std.collections import (
    List,
)
from kamerton_mojo.configuration import (
    ModelConfiguration,
)
from kamerton_mojo.optimizer.errors import (
    OptimizerStateError,
)
from kamerton_mojo.optimizer.persistence_types import (
    NeuronResetGenerationEntry,
    NeuronResetGenerationLedger,
)
from kamerton_mojo.optimizer.state_support.state_wire_cursor import (
    _expect,
    _finish,
    _next_is,
    _read_decimal,
    _read_quoted_u64,
    _read_sha256,
)
from kamerton_mojo.cryptography import (
    _digest_matches,
)
from kamerton_mojo.optimizer.state_support.state_payload_identity import (
    _hash,
)
from kamerton_mojo.optimizer.state_support.state_descriptor_admission import (
    _PayloadIdentity,
)


comptime _MAXIMUM_NEURON_RESET_GENERATION = UInt64(30023997)


def _strictly_after(
    prior: NeuronResetGenerationEntry,
    candidate: NeuronResetGenerationEntry,
) -> Bool:
    return (
        candidate.block_number() > prior.block_number()
        or candidate.block_number() == prior.block_number()
        and candidate.intermediate_index() > prior.intermediate_index()
    )


def _decode_ledger_entry(
    bytes: List[UInt8],
    mut offset: Int,
    block_maximum: UInt64,
    intermediate_maximum: UInt64,
) raises OptimizerStateError -> NeuronResetGenerationEntry:
    _expect(
        bytes,
        offset,
        '{"block_number":',
        OptimizerStateError.invalid_neuron_reset_ledger,
    )
    var block_number = _read_quoted_u64(
        bytes,
        offset,
        block_maximum,
        False,
        OptimizerStateError.invalid_neuron_reset_ledger,
    )
    _expect(
        bytes,
        offset,
        ',"intermediate_index":',
        OptimizerStateError.invalid_neuron_reset_ledger,
    )
    var intermediate_index = _read_quoted_u64(
        bytes,
        offset,
        intermediate_maximum,
        False,
        OptimizerStateError.invalid_neuron_reset_ledger,
    )
    _expect(
        bytes,
        offset,
        ',"neuron_reset_generation":',
        OptimizerStateError.invalid_neuron_reset_ledger,
    )
    var generation = _read_decimal(
        bytes,
        offset,
        _MAXIMUM_NEURON_RESET_GENERATION,
        OptimizerStateError.invalid_neuron_reset_ledger,
    )
    if generation == 0:
        raise OptimizerStateError.invalid_neuron_reset_ledger
    _expect(
        bytes,
        offset,
        "}",
        OptimizerStateError.invalid_neuron_reset_ledger,
    )
    var entry = NeuronResetGenerationEntry(
        _block_number=block_number,
        _intermediate_index=intermediate_index,
        _neuron_reset_generation=UInt32(generation),
    )
    return entry


def _decode_ledger(
    model_configuration: ModelConfiguration,
    bytes: List[UInt8],
    identity: _PayloadIdentity,
) raises OptimizerStateError -> NeuronResetGenerationLedger:
    if UInt64(len(bytes)) != identity.byte_count:
        raise OptimizerStateError.neuron_reset_ledger_byte_count_mismatch
    if not _digest_matches(_hash(bytes), identity.sha256):
        raise OptimizerStateError.neuron_reset_ledger_authentication_failed

    var offset = 0
    _expect(
        bytes,
        offset,
        '{"initialization_event_identity_sha256":',
        OptimizerStateError.invalid_neuron_reset_ledger,
    )
    var initialization_identity = _read_sha256(
        bytes, offset, OptimizerStateError.invalid_neuron_reset_ledger
    )
    _expect(
        bytes,
        offset,
        ',"neuron_reset_generation_entries":[',
        OptimizerStateError.invalid_neuron_reset_ledger,
    )
    var entries = List[NeuronResetGenerationEntry]()
    var block_maximum = UInt64(model_configuration.block_count()) - 1
    var intermediate_maximum = (
        UInt64(model_configuration.intermediate_width()) - 1
    )
    while not _next_is(bytes, offset, UInt8(ord("]"))):
        if len(entries) != 0:
            _expect(
                bytes,
                offset,
                ",",
                OptimizerStateError.invalid_neuron_reset_ledger,
            )
        var entry = _decode_ledger_entry(
            bytes, offset, block_maximum, intermediate_maximum
        )
        if len(entries) != 0 and not _strictly_after(
            entries[len(entries) - 1], entry
        ):
            raise OptimizerStateError.invalid_neuron_reset_ledger
        entries.append(entry)
    _expect(
        bytes,
        offset,
        '],"schema":"kamerton.neuron-reset-generation-ledger/v1"}',
        OptimizerStateError.invalid_neuron_reset_ledger,
    )
    _finish(bytes, offset, OptimizerStateError.invalid_neuron_reset_ledger)
    return NeuronResetGenerationLedger(initialization_identity, entries^)
