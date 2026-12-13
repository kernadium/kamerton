"""Authenticated parameter producer content."""

from std.collections import (
    List,
)
from kamerton_mojo.runner.graph.graph_snapshot import (
    _json_value,
)
from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
    _io,
    _usage,
)
from kamerton_mojo.cryptography import _is_lowercase_sha256
from kamerton_mojo.runner.request.request_scalar_validation import (
    _positive_byte_count,
)
from kamerton_mojo.runner.snapshot.snapshot_inventory import (
    _append_content_identity,
)
from kamerton_mojo.runner.snapshot.snapshot_json import (
    closed,
    digest,
    equal,
    field,
    parse_unsigned_json_string,
    text,
)
from kamerton_mojo.runner.types import (
    ArtifactReference,
    RunnerJsonValue,
)


def reference_at(
    references: List[ArtifactReference], role: String
) raises OperationFailure -> ArtifactReference:
    var found = Optional[ArtifactReference]()
    for reference in references:
        if reference.name() == role:
            if found:
                raise _io("duplicate_state_producer_artifact_role")
            found = Optional(reference)
    if not found:
        raise _usage("missing_state_producer_artifact_role:" + role)
    return found.value()


def require_mapped_state_identity(
    current: ArtifactReference, produced: ArtifactReference
) raises OperationFailure:
    var role = current.name()
    if (
        role != "parameters"
        and role != "optimizer_state"
        and role != "optimizer_state_tensorpack"
        and role != "neuron_reset_ledger"
    ) or produced.name() != "next_" + role:
        raise _usage("invalid_current_to_produced_state_role_mapping")
    if (
        current.contract_id() != produced.contract_id()
        or current.media_type() != produced.media_type()
        or current.byte_count() != produced.byte_count()
        or current.sha256() != produced.sha256()
    ):
        raise _usage("current_state_differs_from_authenticated_producer_output")


def content(
    reference: ArtifactReference,
) raises OperationFailure -> RunnerJsonValue:
    var bytes = List[UInt8]()
    _append_content_identity(bytes, reference)
    return _json_value(bytes)


def _unsigned(value: RunnerJsonValue) raises OperationFailure -> UInt64:
    return parse_unsigned_json_string(
        value, "state_producer_count_is_not_canonical_uint64"
    )


def _side(
    side: RunnerJsonValue, artifacts: List[ArtifactReference], next: Bool
) raises OperationFailure -> UInt64:
    closed(
        side,
        [
            "parameters",
            "optimizer_state_tensorpack",
            "optimizer_state",
            "neuron_reset_ledger",
            "parameter_generation_id",
            "update_count",
        ],
    )
    _ = digest(field(side, "parameter_generation_id"))
    for role in [
        "parameters",
        "optimizer_state_tensorpack",
        "optimizer_state",
        "neuron_reset_ledger",
    ]:
        var reference = reference_at(
            artifacts, "next_" + role if next else role
        )
        var tensor = (
            role == "parameters" or role == "optimizer_state_tensorpack"
        )
        if reference.contract_id() != (
            "kamerton:tensorpack:1.0" if tensor else "kamerton:optimizer_state:1.0"
        ) or reference.media_type() != (
            "application/vnd.kamerton.tensorpack.v1" if tensor else "application/json"
        ):
            raise _usage("invalid_state_producer_member_format")
        equal(
            field(side, role),
            content(reference),
            "state_producer_member:" + role,
        )
    return _unsigned(field(side, "update_count"))


def _validate_artifacts(
    artifacts: List[ArtifactReference],
) raises OperationFailure:
    for artifact in artifacts:
        if not _is_lowercase_sha256(artifact.sha256()):
            raise _io("invalid_state_producer_artifact_digest")
        try:
            _ = _positive_byte_count(artifact.byte_count())
        except _:
            raise _io("invalid_state_producer_artifact_extent")
