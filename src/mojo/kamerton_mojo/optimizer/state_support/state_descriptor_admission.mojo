"""Authenticated optimizer-state state descriptor admission."""

from std.collections import (
    List,
)
from kamerton_mojo.optimizer.errors import (
    OptimizerStateError,
)
from kamerton_mojo.optimizer.persistence_types import (
    _MAXIMUM_DESCRIPTOR_BYTE_COUNT,
)
from kamerton_mojo.cryptography import (
    _digest_matches,
    _is_lowercase_sha256,
)
from kamerton_mojo.optimizer.state_support.state_wire_cursor import (
    _expect,
    _finish,
    _read_ascii_string,
    _read_quoted_u64,
    _read_sha256,
)
from kamerton_mojo.optimizer.state_support.state_compatibility import (
    _OptimizerStateCompatibility,
    _compatibility_sha256,
    _decode_compatibility,
)
from kamerton_mojo.optimizer.state_support.state_payload_identity import (
    _hash,
)


@fieldwise_init
struct _PayloadIdentity(ImplicitlyCopyable):
    var byte_count: UInt64
    var sha256: String


@fieldwise_init
struct _StateArtifact(ImplicitlyCopyable):
    var configuration_sha256: String
    var optimizer_state_compatibility: _OptimizerStateCompatibility
    var optimizer_variant: String
    var parameter_generation_id: String
    var neuron_reset_generation_ledger: _PayloadIdentity
    var state_tensorpack: _PayloadIdentity


def _parse_payload_identity(
    bytes: List[UInt8], mut offset: Int
) raises OptimizerStateError -> _PayloadIdentity:
    _expect(
        bytes,
        offset,
        '{"byte_count":',
        OptimizerStateError.invalid_descriptor,
    )
    var byte_count = _read_quoted_u64(
        bytes,
        offset,
        UInt64.MAX,
        True,
        OptimizerStateError.invalid_descriptor,
    )
    _expect(
        bytes,
        offset,
        ',"sha256":',
        OptimizerStateError.invalid_descriptor,
    )
    var sha256 = _read_sha256(
        bytes, offset, OptimizerStateError.invalid_descriptor
    )
    _expect(bytes, offset, "}", OptimizerStateError.invalid_descriptor)
    return _PayloadIdentity(byte_count=byte_count, sha256=sha256)


def _decode_descriptor_ledger(
    bytes: List[UInt8], mut offset: Int
) raises OptimizerStateError -> _PayloadIdentity:
    _expect(
        bytes,
        offset,
        ',"contract_id":',
        OptimizerStateError.invalid_descriptor,
    )
    if (
        _read_ascii_string(
            bytes, offset, OptimizerStateError.invalid_descriptor
        )
        != "kamerton:optimizer_state:1.0"
    ):
        raise OptimizerStateError.invalid_descriptor
    _expect(
        bytes,
        offset,
        ',"neuron_reset_generation_ledger":',
        OptimizerStateError.invalid_descriptor,
    )
    return _parse_payload_identity(bytes, offset)


def _decode_descriptor_compatibility(
    bytes: List[UInt8], mut offset: Int
) raises OptimizerStateError -> _OptimizerStateCompatibility:
    _expect(
        bytes,
        offset,
        ',"optimizer_state_compatibility":',
        OptimizerStateError.invalid_descriptor,
    )
    var compatibility = _decode_compatibility(bytes, offset)
    _expect(
        bytes,
        offset,
        ',"optimizer_state_compatibility_sha256":',
        OptimizerStateError.invalid_descriptor,
    )
    var compatibility_sha256 = _read_sha256(
        bytes, offset, OptimizerStateError.invalid_descriptor
    )
    if not _digest_matches(
        _compatibility_sha256(compatibility), compatibility_sha256
    ):
        raise OptimizerStateError.descriptor_authentication_failed
    return compatibility


def _decode_descriptor(
    bytes: List[UInt8], expected_byte_count: UInt64, expected_sha256: String
) raises OptimizerStateError -> _StateArtifact:
    if (
        expected_byte_count == 0
        or expected_byte_count > _MAXIMUM_DESCRIPTOR_BYTE_COUNT
    ):
        raise OptimizerStateError.payload_extent_out_of_bounds
    if not _is_lowercase_sha256(expected_sha256):
        raise OptimizerStateError.invalid_descriptor_sha256
    if UInt64(len(bytes)) != expected_byte_count:
        raise OptimizerStateError.descriptor_byte_count_mismatch
    if not _digest_matches(_hash(bytes), expected_sha256):
        raise OptimizerStateError.descriptor_authentication_failed

    var offset = 0
    _expect(
        bytes,
        offset,
        '{"configuration_sha256":',
        OptimizerStateError.invalid_descriptor,
    )
    var configuration_sha256 = _read_sha256(
        bytes, offset, OptimizerStateError.invalid_descriptor
    )
    var ledger = _decode_descriptor_ledger(bytes, offset)
    var compatibility = _decode_descriptor_compatibility(bytes, offset)
    _expect(
        bytes,
        offset,
        ',"optimizer_variant":',
        OptimizerStateError.invalid_descriptor,
    )
    var optimizer_variant = _read_ascii_string(
        bytes, offset, OptimizerStateError.invalid_descriptor
    )
    if (
        optimizer_variant != "adamw32"
        and optimizer_variant != "hybrid_blockwise_adamw8bit"
    ):
        raise OptimizerStateError.invalid_descriptor
    if optimizer_variant != compatibility.optimizer_variant:
        raise OptimizerStateError.invalid_descriptor
    _expect(
        bytes,
        offset,
        ',"parameter_generation_id":',
        OptimizerStateError.invalid_descriptor,
    )
    var parameter_generation_id = _read_sha256(
        bytes, offset, OptimizerStateError.invalid_descriptor
    )
    _expect(
        bytes,
        offset,
        ',"state_tensorpack":',
        OptimizerStateError.invalid_descriptor,
    )
    var state = _parse_payload_identity(bytes, offset)
    _expect(bytes, offset, "}", OptimizerStateError.invalid_descriptor)
    _finish(bytes, offset, OptimizerStateError.invalid_descriptor)
    return _StateArtifact(
        configuration_sha256=configuration_sha256,
        optimizer_state_compatibility=compatibility,
        optimizer_variant=optimizer_variant,
        parameter_generation_id=parameter_generation_id,
        neuron_reset_generation_ledger=ledger,
        state_tensorpack=state,
    )
