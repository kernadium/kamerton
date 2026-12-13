"""Sole init/reset defaults from the existing actual compiled family metadata reader."""

from kamerton_mojo.configuration.record_versions import (
    RecordConsumedVersions,
)
from kamerton_mojo.runner.native.native_snapshot_context import (
    actual_consumed_versions,
)
from kamerton_mojo.runner.operation_failure import OperationFailure, _usage


def _record_context() raises OperationFailure -> RecordConsumedVersions:
    var actual = actual_consumed_versions()
    return RecordConsumedVersions(
        actual.spec_versions,
        actual.file_format_versions,
        actual.protocol_versions,
    )


def initialization_record_versions() raises OperationFailure -> RecordConsumedVersions:
    var current = _record_context()
    try:
        return current.initialization()
    except _:
        raise _usage("initialization_record_semantic_context_unavailable")


def reset_record_versions() raises OperationFailure -> RecordConsumedVersions:
    var current = _record_context()
    try:
        return current.neuron_reset()
    except _:
        raise _usage("reset_record_semantic_context_unavailable")


def optimizer_reset_prng_semantics_id(
    versions: Optional[RecordConsumedVersions] = None,
) raises OperationFailure -> String:
    var current: RecordConsumedVersions
    if versions:
        current = versions.value()
    else:
        current = reset_record_versions()
    try:
        return current.spec_identity("neuron_reset_prng")
    except _:
        raise _usage("reset_prng_semantic_identity_unavailable")
