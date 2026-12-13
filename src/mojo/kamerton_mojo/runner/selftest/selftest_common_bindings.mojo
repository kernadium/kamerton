"""Selected independent common output identities."""

from kamerton_mojo.runner.native.native_snapshot_context import _digest
from kamerton_mojo.runner.operation_failure import OperationFailure, _io
from kamerton_mojo.runner.selftest.selftest_common import (
    _CommonSelftestResult,
)
from kamerton_mojo.runner.selftest.selftest_fixtures import (
    _AuthenticatedSelftestFixtures,
)
from kamerton_mojo.runner.selftest.selftest_output_identity import (
    _SelftestOutputIdentityPair,
    capture_selftest_output_identity_pair,
)
from kamerton_mojo.runner.snapshot.snapshot_json import digest, field, text
from kamerton_mojo.runner.types import ArtifactReference


def bind_build_owned_common_output_identities(
    fixtures: _AuthenticatedSelftestFixtures,
    results: List[_CommonSelftestResult],
) raises OperationFailure -> List[_SelftestOutputIdentityPair]:
    var fixtures_ids: List[String] = [
        "dtype_scalar_conversion_kat",
        "initialization_kat",
        "normal_random_numbers_kat",
        "random_permutation_kat",
    ]
    var output_names: List[String] = [
        "scalar_conversion",
        "initial_parameters",
        "normal_random_numbers",
        "random_permutation",
    ]
    var rows = fixtures.common_rows()
    if len(results) != 4 or len(rows) != 4:
        raise _io("selftest_selected_common_identity_inventory_incomplete")
    var pairs = List[_SelftestOutputIdentityPair]()
    for index in range(4):
        ref result = results[index]
        if (
            result.fixture_id != fixtures_ids[index]
            or text(field(rows[index], "fixture_id")) != fixtures_ids[index]
        ):
            raise _io("selftest_selected_common_identity_row_mismatch")
        var expected_sha = digest(
            field(field(rows[index], "comparison"), "expected_sha256")
        )
        var answer = fixtures.content(expected_sha)
        if (
            result.expected_sha256 != expected_sha
            or result.observed_sha256 != _digest(result.observed_bytes)
            or result.byte_count != UInt64(len(result.observed_bytes))
            or answer != result.observed_bytes
        ):
            raise _io("selftest_selected_common_identity_payload_mismatch")
        # Output triple is selected independently of the input/fixture contract.
        var expected = ArtifactReference(
            output_names[index],
            "kamerton:tensorpack:1.0" if index
            == 1 else "kamerton:engine_protocol:1.0",
            "application/vnd.kamerton.tensorpack.v1" if index
            == 1 else "application/octet-stream",
            "",
            String(len(answer)),
            expected_sha,
        )
        pairs.append(
            capture_selftest_output_identity_pair(
                expected, answer, result.observed_bytes
            )
        )
    return pairs^
