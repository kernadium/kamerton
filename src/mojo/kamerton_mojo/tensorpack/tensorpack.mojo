"""Closed, authenticated TensorPack v1 facade."""

from std.collections import List

from kamerton_mojo.cryptography.sha256 import _sha256_hex
from kamerton_mojo.tensorpack.decoding import _decode_tensor_pack
from kamerton_mojo.tensorpack.encoding import _encode_tensor_pack
from kamerton_mojo.tensorpack.errors import TensorPackError
from kamerton_mojo.tensorpack.records import (
    ResourceBudget,
    TensorPack,
    TensorRecord,
)
from kamerton_mojo.tensorpack.wire import (
    _require_budget_typed,
    _require_sha256,
)


def write_tensor_pack(
    records: List[TensorRecord], budget: ResourceBudget
) raises TensorPackError -> List[UInt8]:
    """Encode canonically, then authenticate and fully reread the result."""
    var output = _encode_tensor_pack(records, budget)
    _ = read_tensor_pack(output, hash_tensor_pack(output), budget)
    return output^


def read_tensor_pack(
    bytes: List[UInt8], expected_sha256: String, budget: ResourceBudget
) raises TensorPackError -> TensorPack:
    """Authenticate and decode exactly one complete TensorPack."""
    _require_budget_typed(UInt64(len(bytes)), 0, 0, budget)
    _require_sha256(bytes, expected_sha256)
    return _decode_tensor_pack(bytes, budget)


def hash_tensor_pack(bytes: List[UInt8]) raises TensorPackError -> String:
    """Return the lowercase SHA-256 identity of complete TensorPack bytes."""
    try:
        return _sha256_hex(bytes)
    except _:
        raise TensorPackError.hash_buffer_allocation_failed
