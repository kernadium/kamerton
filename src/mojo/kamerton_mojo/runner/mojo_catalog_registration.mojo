"""Exact engine-catalog membership, not device support or route acceptance.

The native caller supplies immutable compiled catalog bytes. Parser fixtures
may exercise membership but cannot install a catalog or select an engine.
"""

from kamerton_mojo.runner.canonical_json import _canonicalize_json_value
from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.errors import RunnerRequestError
from kamerton_mojo.runner.operation_failure import OperationFailure, _io
from kamerton_mojo.runner.request.request_parsing import _TokenCursor
from kamerton_mojo.runner.types import RunnerJsonTokenKind


def _catalog_text(mut cursor: _TokenCursor) raises RunnerRequestError -> String:
    var value = cursor.take_string()
    if value.byte_length() == 0:
        raise RunnerRequestError.schema
    for byte in value.as_bytes():
        if byte == 0:
            raise RunnerRequestError.schema
    return value^


def _catalog_documentation(mut cursor: _TokenCursor) raises RunnerRequestError:
    # Decode the closed documentation metadata object required for every row.
    # Build admission checks that their targets are contained regular files;
    # the running image decodes its immutable embedded bytes, not runtime files.
    cursor.take_kind(RunnerJsonTokenKind.object_start)
    for name in [
        "build",
        "hardware",
        "help",
        "limitations",
        "reproduction",
        "roadmap",
        "status",
    ]:
        if cursor.take_member_name() != name:
            raise RunnerRequestError.schema
        _ = _catalog_text(cursor)
    cursor.take_kind(RunnerJsonTokenKind.object_end)


def _catalog_row(mut cursor: _TokenCursor) raises RunnerRequestError -> String:
    """Decode one complete current row; membership does not grade its status."""
    cursor.take_kind(RunnerJsonTokenKind.object_start)
    if cursor.take_member_name() != "documentation":
        raise RunnerRequestError.schema
    _catalog_documentation(cursor)
    if cursor.take_member_name() != "engine_id":
        raise RunnerRequestError.schema
    var engine = _catalog_text(cursor)
    if cursor.take_member_name() != "status":
        raise RunnerRequestError.schema
    var status = cursor.take_string()
    if status != "preview" and status != "accepted":
        raise RunnerRequestError.schema
    cursor.take_kind(RunnerJsonTokenKind.object_end)
    return engine^


def selected_mojo_catalog_membership(
    bytes: List[UInt8],
) raises OperationFailure -> Bool:
    var found = False
    var value = _json_value(bytes)
    var canonical: List[UInt8]
    try:
        # This authenticated source registry may be formatted JSON. Normalize
        # only its parsing view; embedded source/build identities stay original.
        canonical = _canonicalize_json_value(value)
    except _:
        raise _io("mojo_catalog_identity_or_shape_invalid")
    value = _json_value(canonical)
    try:
        var cursor = _TokenCursor(value.tokens())
        cursor.take_kind(RunnerJsonTokenKind.object_start)
        if cursor.take_member_name() != "engines":
            raise RunnerRequestError.schema
        cursor.take_kind(RunnerJsonTokenKind.array_start)
        var previous = String("")
        while cursor.current_kind() != RunnerJsonTokenKind.array_end:
            var engine = _catalog_row(cursor)
            if engine <= previous:
                raise RunnerRequestError.schema
            previous = engine
            found = found or engine == "mojo"
        cursor.take_kind(RunnerJsonTokenKind.array_end)
        cursor.take_kind(RunnerJsonTokenKind.object_end)
        if not cursor.at_end():
            raise RunnerRequestError.schema
    except _:
        raise _io("mojo_catalog_identity_or_shape_invalid")
    return found
