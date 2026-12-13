"""Authenticated numerical selftest evidence; collection never invents a PASS."""

from std.collections import List
from kamerton_mojo.runner.operation_failure import OperationFailure, _io
from kamerton_mojo.runner.native.native_snapshot_context import _digest
from kamerton_mojo.runner.selftest.selftest_fixtures import (
    _case_reference,
    _retained_fixture_content,
)
from kamerton_mojo.runner.snapshot.snapshot_json import digest, field, text
from kamerton_mojo.runner.types import RunnerJsonValue
from kamerton_mojo.tensorpack import (
    ResourceBudget,
    TensorRecord,
    read_tensor_pack,
)


@fieldwise_init
struct _NumericSelftestResult(Movable):
    """Actual collected evidence; no numerical tolerance verdict is implied."""

    var fixture_id: String
    var numeric_mode: String
    var phase: String
    var expected_sha256: String
    var observed_sha256: String
    var tolerance_sha256: String
    var observed_byte_count: UInt64
    var comparison_count: UInt64
    var disposition: String
    var observed_bytes: List[UInt8]

    def copy(self) -> Self:
        return Self(
            self.fixture_id,
            self.numeric_mode,
            self.phase,
            self.expected_sha256,
            self.observed_sha256,
            self.tolerance_sha256,
            self.observed_byte_count,
            self.comparison_count,
            self.disposition,
            self.observed_bytes.copy(),
        )


def _collect_numeric_phase(
    repository_root: String,
    manifest: RunnerJsonValue,
    fixture_id: String,
    numeric_mode: String,
    phase: String,
    expected_role: String,
    tolerance_role: String,
    observed: List[UInt8],
    comparison_count: UInt64,
) raises OperationFailure -> _NumericSelftestResult:
    if comparison_count == 0 or len(observed) == 0:
        raise _io("selftest_numeric_phase_empty")
    var expected_reference = _case_reference(manifest, expected_role)
    var tolerance_reference = _case_reference(manifest, tolerance_role)
    var expected_bytes = _retained_fixture_content(
        repository_root, expected_reference
    )
    # Interim qualification is absent: authenticate the complete opaque tolerance
    # bytes without pushing a multi-megabyte asset through the request JSON parser.
    _ = _retained_fixture_content(repository_root, tolerance_reference)
    if (
        text(field(tolerance_reference, "contract_id"))
        != "kamerton:tolerance:1.0"
    ):
        raise _io("selftest_numeric_tolerance_contract_mismatch")
    var expected_sha256 = digest(field(expected_reference, "sha256"))
    var observed_sha256 = _digest(observed)
    var expected_records: List[TensorRecord]
    var actual_records: List[TensorRecord]
    try:
        var budget = ResourceBudget(UInt64.MAX, UInt32.MAX, UInt64.MAX)
        expected_records = read_tensor_pack(
            expected_bytes, expected_sha256, budget
        ).records()
        actual_records = read_tensor_pack(
            observed, observed_sha256, budget
        ).records()
    except _:
        raise _io("selftest_numeric_output_structure_refused")
    if len(actual_records) != len(expected_records):
        raise _io("selftest_numeric_output_inventory_mismatch")
    for index in range(len(actual_records)):
        if (
            expected_records[index].name() != actual_records[index].name()
            or expected_records[index].shape() != actual_records[index].shape()
            or expected_records[index].element_data_type().identifier()
            != actual_records[index].element_data_type().identifier()
        ):
            raise _io(
                "selftest_numeric_output_shape_or_dtype_mismatch:"
                + phase
                + ":"
                + expected_records[index].name()
                + ":"
                + actual_records[index].name()
                + ":"
                + expected_records[index].element_data_type().identifier()
                + ":"
                + actual_records[index].element_data_type().identifier()
            )
    return _NumericSelftestResult(
        fixture_id,
        numeric_mode,
        phase,
        digest(field(expected_reference, "sha256")),
        _digest(observed),
        digest(field(tolerance_reference, "sha256")),
        UInt64(len(observed)),
        comparison_count,
        "no_evidence",
        observed.copy(),
    )
