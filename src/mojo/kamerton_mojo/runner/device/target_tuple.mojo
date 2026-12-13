"""Pure approved MAX tuple framing, separate from execution-owner observation."""

from kamerton_mojo.runner.canonical_json import (
    _append_ascii,
    _append_json_string,
)
from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
    _unimplemented,
)


def encode_private_max_gpu_target_tuple(
    api: String,
    ordinal: Int64,
    name: String,
) raises OperationFailure -> List[UInt8]:
    if api != "hip" or ordinal < 0 or name.byte_length() == 0:
        raise _unimplemented("max_target_selected_owner_identity_mismatch")
    var bytes = List[UInt8]()
    _append_ascii(bytes, "[")
    _append_json_string(bytes, api)
    _append_ascii(bytes, ",")
    _append_json_string(bytes, String(ordinal))
    _append_ascii(bytes, ",")
    _append_json_string(bytes, name)
    _append_ascii(bytes, "]")
    return bytes^
