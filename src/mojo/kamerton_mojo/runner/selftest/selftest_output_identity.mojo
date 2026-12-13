"""Private expected/observed payload ports for the selected five-field projection.

The build provider supplies each exact output triple independently of fixture
labels. These helpers neither select a roster nor qualify numerics.
"""

from std.collections import List
from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.native.native_snapshot_context import _digest
from kamerton_mojo.runner.operation_failure import OperationFailure, _io
from kamerton_mojo.runner.request.request_scalar_validation import (
    _is_artifact_name,
    _is_contract_id,
    _is_media_type,
    _positive_byte_count,
)
from kamerton_mojo.cryptography import _is_lowercase_sha256
from kamerton_mojo.runner.snapshot.snapshot_inventory import (
    _append_content_identity,
)
from kamerton_mojo.runner.types import ArtifactReference, RunnerJsonValue


@fieldwise_init
struct _SelftestOutputIdentityPair(Movable):
    var expected: ArtifactReference
    var observed: ArtifactReference
    var expected_bytes: List[UInt8]
    var observed_bytes: List[UInt8]

    def copy(self) -> Self:
        return Self(
            self.expected,
            self.observed,
            self.expected_bytes.copy(),
            self.observed_bytes.copy(),
        )


def capture_selftest_output_identity_pair(
    expected: ArtifactReference,
    expected_bytes: List[UInt8],
    observed_bytes: List[UInt8],
) raises OperationFailure -> _SelftestOutputIdentityPair:
    """Authenticate an independent answer; derive only the actual output identity."""
    if (
        not _is_artifact_name(expected.name())
        or not _is_contract_id(expected.contract_id())
        or not _is_media_type(expected.media_type())
        or not _is_lowercase_sha256(expected.sha256())
    ):
        raise _io("selftest_expected_output_identity_invalid")
    var count: UInt64
    try:
        count = _positive_byte_count(expected.byte_count())
    except _:
        raise _io("selftest_expected_output_identity_invalid")
    if (
        UInt64(len(expected_bytes)) != count
        or _digest(expected_bytes) != expected.sha256()
    ):
        raise _io("selftest_expected_output_payload_mismatch")
    if len(observed_bytes) == 0:
        raise _io("selftest_observed_output_missing")
    var observed = ArtifactReference(
        expected.name(),
        expected.contract_id(),
        expected.media_type(),
        "",
        String(len(observed_bytes)),
        _digest(observed_bytes),
    )
    return _SelftestOutputIdentityPair(
        expected, observed, expected_bytes.copy(), observed_bytes.copy()
    )


def project_selftest_output_identity(
    pair: _SelftestOutputIdentityPair, expected: Bool
) raises OperationFailure -> RunnerJsonValue:
    # Reuse the existing path-free five-field writer, preserving string counts.
    if (
        pair.expected.name() != pair.observed.name()
        or pair.expected.contract_id() != pair.observed.contract_id()
        or pair.expected.media_type() != pair.observed.media_type()
        or String(len(pair.expected_bytes)) != pair.expected.byte_count()
        or _digest(pair.expected_bytes) != pair.expected.sha256()
        or String(len(pair.observed_bytes)) != pair.observed.byte_count()
        or _digest(pair.observed_bytes) != pair.observed.sha256()
    ):
        raise _io("selftest_output_identity_pair_changed")
    var bytes = List[UInt8]()
    _append_content_identity(
        bytes, pair.expected if expected else pair.observed
    )
    return _json_value(bytes)


def project_selftest_output_identities(
    pairs: List[_SelftestOutputIdentityPair], expected: Bool
) raises OperationFailure -> List[RunnerJsonValue]:
    """Preserve stored phase/variant/apply pack order, without numerical inference."""
    if len(pairs) == 0:
        raise _io("selftest_output_identity_inventory_empty")
    var identities = List[RunnerJsonValue]()
    for index in range(len(pairs)):
        identities.append(
            project_selftest_output_identity(pairs[index], expected)
        )
    return identities^
