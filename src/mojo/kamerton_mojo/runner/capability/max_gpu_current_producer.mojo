"""Authenticate real shipping candidate/registered producer, never admission."""

from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.native.native_snapshot_context import (
    _digest,
    _embedded,
    actual_snapshot_producer,
    actual_consumed_versions,
)
from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
    _usage,
    _unimplemented,
)
from kamerton_mojo.runner.report.report_parsing import _is_null
from kamerton_mojo.runner.snapshot.snapshot_json import field, text
from kamerton_mojo.runner.snapshot.snapshot_producer_identity import (
    MojoSnapshotProducerIdentity,
)
from kamerton_mojo.runner.types import RunnerJsonTokenKind
from kamerton_mojo.runner.snapshot.snapshot_consumed_versions import (
    _semantic_map,
)

# Actual engine protocol meaning, not the bytes of a project rule file.
comptime _MAX_CAPABILITY_ENGINE_PROTOCOL = "kamerton:engine_protocol:1.0"


def _actual_engine_protocol() raises OperationFailure -> String:
    return text(
        field(
            _semantic_map(actual_consumed_versions().protocol_versions),
            "engine",
        )
    )


def authenticate_actual_max_capability_producer(
    producer: MojoSnapshotProducerIdentity,
) raises OperationFailure -> Bool:
    return _authenticate_max_capability_producer_columns(
        producer,
        actual_snapshot_producer().bytes(),
        _actual_engine_protocol(),
    )


def _max_capability_producer_is_selected(
    producer: MojoSnapshotProducerIdentity,
) raises OperationFailure -> Bool:
    var implementation = field(_json_value(producer.bytes()), "implementation")
    var flags = field(implementation, "registered").tokens()
    if len(flags) != 1:
        raise _usage("max_query_producer_registration_invalid")
    var kind = flags[0].kind()
    var selected = kind == RunnerJsonTokenKind.boolean_true
    var candidate = kind == RunnerJsonTokenKind.boolean_false and _is_null(
        field(implementation, "engine_id")
    )
    if (not selected and not candidate) or (
        selected and text(field(implementation, "engine_id")) != "mojo"
    ):
        raise _usage("max_query_registered_producer_not_actual_current_image")
    return selected


def _authenticate_max_capability_producer_columns(
    producer: MojoSnapshotProducerIdentity,
    actual_bytes: List[UInt8],
    protocol_version: String,
) raises OperationFailure -> Bool:
    # Pure identity join for focused unit controls. Only the wrapper above
    # captures actual shipping identity; synthetic inputs are not PID evidence.
    var selected = _max_capability_producer_is_selected(producer)
    if producer.bytes() != actual_bytes:
        raise _usage("max_query_registered_producer_not_actual_current_image")
    # Both candidate and registered paths require the same composed successor.
    if protocol_version != _MAX_CAPABILITY_ENGINE_PROTOCOL:
        raise _unimplemented("max_selected_capability_protocol_not_supported")
    return selected


def authenticate_actual_max_capability_publication(
    producer: MojoSnapshotProducerIdentity, retained_selected: Bool
) raises OperationFailure:
    _authenticate_max_capability_publication_columns(
        producer,
        actual_snapshot_producer().bytes(),
        _actual_engine_protocol(),
        retained_selected,
    )


def _authenticate_max_capability_publication_columns(
    producer: MojoSnapshotProducerIdentity,
    actual_bytes: List[UInt8],
    protocol_version: String,
    retained_selected: Bool,
) raises OperationFailure:
    # The actual-image wrapper owns observation. Synthetic unit columns can
    # exercise this same join, never manufacture a current PID or admission.
    var selected = _authenticate_max_capability_producer_columns(
        producer, actual_bytes, protocol_version
    )
    if selected != retained_selected:
        raise _usage("max_query_retained_binding_changed")
