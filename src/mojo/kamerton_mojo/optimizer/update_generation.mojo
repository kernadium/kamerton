"""Sole optimizer-owned phase-stable generation derivation; no runtime or protocol parser."""

from std.collections import List

from kamerton_mojo.cryptography.sha256 import _sha256_hex
from kamerton_mojo.optimizer.errors import OptimizerStateError
from kamerton_mojo.cryptography import _is_lowercase_sha256


def _frame(mut bytes: List[UInt8], value: List[UInt8]):
    var count = UInt64(len(value))
    for offset in range(7, -1, -1):
        bytes.append(UInt8((count >> UInt64(8 * offset)) & UInt64(255)))
    for byte in value:
        bytes.append(byte)


def _frame_text(mut bytes: List[UInt8], value: String):
    var body = List[UInt8]()
    for byte in value.as_bytes():
        body.append(byte)
    _frame(bytes, body)


def _derive_update_generation(
    configuration_sha256: String,
    source_generation: String,
    source_update_count: UInt64,
    original_input_identity: List[UInt8],
    original_target_identity: List[UInt8],
    freeze_selection_identity: List[UInt8],
    initialization_sha256: String,
) raises OptimizerStateError -> String:
    """Use the same v1 framing for CPU and resident device transactions.

    Runner supplies its authenticated, path-free, role-normalized content
    projections. Neither this owner nor an adapter invents a wire object.
    Payload fingerprints and imported gradients are authenticated independently
    at ingress and checkpoint publication, not read back between resident steps
    to derive semantic freshness (PROTOCOL-001 phase_identity_projection).
    A committed all-frozen update remains distinct.
    """
    for digest in [
        configuration_sha256,
        source_generation,
        initialization_sha256,
    ]:
        if not _is_lowercase_sha256(digest):
            raise OptimizerStateError.invalid_parameter_generation_id
    var bytes = List[UInt8]()
    _frame_text(bytes, "kamerton-mojo-optimizer-generation-v1")
    _frame_text(bytes, configuration_sha256)
    _frame_text(bytes, source_generation)
    _frame_text(bytes, initialization_sha256)
    _frame_text(bytes, String(source_update_count))
    _frame(bytes, original_input_identity)
    _frame(bytes, original_target_identity)
    _frame(bytes, freeze_selection_identity)
    try:
        return _sha256_hex(bytes)
    except _:
        raise OptimizerStateError.parameter_transaction_refused
