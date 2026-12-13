"""Exact current activation cache identity."""

from std.collections import (
    List,
)
from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
    _io,
    _usage,
)
from kamerton_mojo.runner.request.request_scalar_validation import (
    _positive_byte_count,
)
from kamerton_mojo.runner.types import (
    ArtifactReference,
)


def _reference(
    references: List[ArtifactReference], role: String
) raises OperationFailure -> ArtifactReference:
    var found = Optional[ArtifactReference]()
    for reference in references:
        if reference.name() == role:
            if found:
                raise _io("duplicate_cache_producer_artifact_role")
            found = Optional[ArtifactReference](reference)
    if not found:
        raise _usage("missing_cache_producer_artifact_role:" + role)
    return found.value()


def _same_content(left: ArtifactReference, right: ArtifactReference) -> Bool:
    return (
        left.name() == right.name()
        and left.contract_id() == right.contract_id()
        and left.media_type() == right.media_type()
        and left.byte_count() == right.byte_count()
        and left.sha256() == right.sha256()
    )


def _count(reference: ArtifactReference) raises OperationFailure -> UInt64:
    try:
        return _positive_byte_count(reference.byte_count())
    except _:
        raise _io("invalid_cache_artifact_byte_count")
