"""Authenticate one canonical JSON selection leaf before its closed decoding.

The freeze and reset selections share these checks. Each passes its own role,
and every refusal names that role: invalid_<role>_input_role,
<role>_snapshot_digest_failed, invalid_<role>_input_snapshot and
<role>_requires_exact_canonical_json.
"""

from kamerton_mojo.cryptography.sha256 import _sha256_hex
from kamerton_mojo.runner.activation_cache.activation_cache_identity import (
    _count,
)
from kamerton_mojo.runner.dispatch.dispatch_types import RunnerInputPayload
from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
    _io,
    _usage,
)
from kamerton_mojo.runner.snapshot.snapshot_json import canonical
from kamerton_mojo.runner.types import RunnerJsonValue


def admit_selection_leaf(
    payload: RunnerInputPayload, role: String
) raises OperationFailure -> RunnerJsonValue:
    """Return the canonical JSON value of one authenticated selection input."""
    var reference = payload.reference()
    if (
        reference.name() != role
        or reference.contract_id() != "kamerton:engine_protocol:1.0"
        or reference.media_type() != "application/json"
    ):
        raise _usage("invalid_" + role + "_input_role")
    var bytes = payload.bytes()
    var sha: String
    try:
        sha = _sha256_hex(bytes)
    except _:
        raise _io(role + "_snapshot_digest_failed")
    if UInt64(len(bytes)) != _count(reference) or sha != reference.sha256():
        raise _io("invalid_" + role + "_input_snapshot")
    var value = _json_value(bytes)
    if canonical(value) != bytes:
        raise _io(role + "_requires_exact_canonical_json")
    return value^
