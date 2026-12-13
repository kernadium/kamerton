"""Closed source-owned semantic compatibility, not rule-file fingerprints."""

from kamerton_mojo.runner.canonical_json import (
    _append_ascii,
    _canonicalize_json_value,
)
from kamerton_mojo.runner.json_parser import _JsonParser
from kamerton_mojo.runner.operation_failure import OperationFailure, _usage
from kamerton_mojo.runner.request.request_parsing import _TokenCursor
from kamerton_mojo.runner.errors import RunnerRequestError
from kamerton_mojo.runner.types import RunnerJsonValue, RunnerJsonTokenKind
from kamerton_mojo.runner.snapshot.snapshot_json import canonical, field
from kamerton_mojo.configuration.record_versions import validate_version_map


def _semantic_map(source: String) raises OperationFailure -> RunnerJsonValue:
    try:
        validate_version_map(source)
    except _:
        raise _usage("invalid_consumed_semantic_versions")
    var bytes = List[UInt8]()
    _append_ascii(bytes, source)
    var value: RunnerJsonValue
    try:
        var parser = _JsonParser(bytes)
        value = RunnerJsonValue(parser.parse())
        if _canonicalize_json_value(value) != bytes:
            raise RunnerRequestError.schema
    except _:
        raise _usage("invalid_consumed_semantic_versions")
    return value^


@fieldwise_init
struct SnapshotConsumedVersions(ImplicitlyCopyable):
    """Canonical maps captured from actual build-consumed source declarations."""

    var spec_versions: String
    var file_format_versions: String
    var protocol_versions: String

    def validate(self) raises OperationFailure:
        _ = _semantic_map(self.spec_versions)
        _ = _semantic_map(self.file_format_versions)
        _ = _semantic_map(self.protocol_versions)


def require_snapshot_versions(
    snapshot: RunnerJsonValue, expected: SnapshotConsumedVersions
) raises OperationFailure:
    expected.validate()
    var names: List[String] = [
        "spec_versions",
        "file_format_versions",
        "protocol_versions",
    ]
    var maps: List[String] = [
        expected.spec_versions,
        expected.file_format_versions,
        expected.protocol_versions,
    ]
    for index in range(3):
        if canonical(field(snapshot, names[index])) != canonical(
            _semantic_map(maps[index])
        ):
            raise _usage("consumed_semantic_versions_mismatch")


def validate_snapshot_versions(
    snapshot: RunnerJsonValue,
) raises OperationFailure:
    for name in ["spec_versions", "file_format_versions", "protocol_versions"]:
        var bytes = canonical(field(snapshot, name))
        var source: String
        try:
            source = String(from_utf8=bytes)
        except _:
            raise _usage("invalid_consumed_semantic_versions")
        _ = _semantic_map(source)


def _semantic_names(
    value: RunnerJsonValue,
) raises OperationFailure -> List[String]:
    var names = List[String]()
    try:
        var cursor = _TokenCursor(value.tokens())
        cursor.take_kind(RunnerJsonTokenKind.object_start)
        while cursor.current_kind() != RunnerJsonTokenKind.object_end:
            names.append(cursor.take_member_name())
            _ = cursor.take_string()
        cursor.take_kind(RunnerJsonTokenKind.object_end)
    except _:
        raise _usage("invalid_consumed_semantic_versions")
    return names^


def require_generation_versions(
    generation: RunnerJsonValue,
    consumed: SnapshotConsumedVersions,
    core: SnapshotConsumedVersions,
) raises OperationFailure:
    """Project authenticated generation maps without rewriting opaque provenance."""
    consumed.validate()
    core.validate()
    validate_snapshot_versions(generation)
    var names: List[String] = [
        "spec_versions",
        "file_format_versions",
        "protocol_versions",
    ]
    var required_maps: List[String] = [
        consumed.spec_versions,
        consumed.file_format_versions,
        consumed.protocol_versions,
    ]
    var core_maps: List[String] = [
        core.spec_versions,
        core.file_format_versions,
        core.protocol_versions,
    ]
    for index in range(3):
        var observed = field(generation, names[index])
        var accepted = _semantic_map(core_maps[index])
        var required = _semantic_map(required_maps[index])
        for meaning in _semantic_names(observed):
            try:
                # Known unconsumed values remain original opaque provenance.
                _ = field(accepted, meaning)
            except _:
                raise _usage("unknown_generation_semantic_meaning")
        for meaning in _semantic_names(required):
            if canonical(field(observed, meaning)) != canonical(
                field(required, meaning)
            ):
                raise _usage("generation_consumed_semantic_version_mismatch")
