"""BDD coverage for authenticated deterministic diagnostic inspection."""

from std.collections import (
    List,
)
from std.memory import (
    bitcast,
)
from std.testing import (
    assert_equal,
    TestSuite,
)
from kamerton_mojo.diagnostics import (
    inspect,
    AbsentDiagnosticOptimizerSnapshot,
    DiagnosticError,
    DiagnosticEvidenceDisposition,
    DiagnosticField,
    DiagnosticInspection,
    DiagnosticNumericMatrix,
    DiagnosticNumericSeries,
    DiagnosticOptimizerParameterSnapshot,
    DiagnosticUnavailableReason,
)
from kamerton_mojo.diagnostics.reductions import (
    _strict_absolute_fraction,
)
from tests.diagnostic.diagnostic_inspection_support import (
    _CONFIGURATION_SHA256,
    _configuration,
    _CompleteEngineSnapshot,
    _CompleteOptimizerSnapshot,
    _inspect_complete,
    _metric,
    _raw_bits,
)
from tests.diagnostic.diagnostic_inspection_assertions import (
    _assert_inspection_identity_and_neuron_formulas,
    _assert_weight_and_layer_formulas,
)


def test_should_publish_every_exact_raw_formula_from_complete_snapshots_when_inspecting_complete_immutable_snapshots() raises:
    # Given: Complete immutable engine and optimizer snapshots for the small graph.
    # When: The public inspection operation evaluates the closed raw-v1 registry.
    var inspection = _inspect_complete()
    # Then: All 63 cells, the composite identity, and representative exact KATs match.
    _assert_inspection_identity_and_neuron_formulas(inspection)
    _assert_weight_and_layer_formulas(inspection)


def test_should_retain_structured_cells_when_numeric_evidence_is_unavailable() raises:
    # Given: An authenticated engine snapshot with no numeric evidence and no optimizer.
    var configuration = _configuration()
    var inspection: DiagnosticInspection
    # When: The same complete field and subject registries are inspected.
    try:
        inspection = inspect(
            configuration,
            _CONFIGURATION_SHA256,
            _CompleteEngineSnapshot(1),
            AbsentDiagnosticOptimizerSnapshot(),
        )
    except error:
        raise Error("unexpected_no_evidence_refusal:" + error.identifier())
    # Then: Cells remain explicit with exact no-evidence reasons and terminal counts.
    assert_equal(inspection.metric_count(), UInt64(63))
    var activation = _metric(
        inspection, "per_neuron:0:0", DiagnosticField.activation_statistics
    )
    assert_equal(
        activation.disposition().identifier(),
        DiagnosticEvidenceDisposition.no_evidence.identifier(),
    )
    var activation_reason: String
    try:
        activation_reason = activation.unavailable_reason().identifier()
    except error:
        raise Error(
            "unexpected_unavailable_reason_refusal:" + error.identifier()
        )
    assert_equal(
        activation_reason,
        DiagnosticUnavailableReason.activation_source_unavailable.identifier(),
    )
    var ratio = _metric(
        inspection,
        "per_weight_block:0:0",
        DiagnosticField.update_to_weight_ratio,
    )
    var ratio_reason: String
    try:
        ratio_reason = ratio.unavailable_reason().identifier()
    except error:
        raise Error("unexpected_ratio_reason_refusal:" + error.identifier())
    assert_equal(
        ratio_reason,
        DiagnosticUnavailableReason.parameter_source_unavailable.identifier(),
    )
    var moments = _metric(
        inspection, "per_weight_block:0:0", DiagnosticField.moment_norms
    )
    var moment_reason: String
    try:
        moment_reason = moments.unavailable_reason().identifier()
    except error:
        raise Error("unexpected_moment_reason_refusal:" + error.identifier())
    assert_equal(
        moment_reason,
        DiagnosticUnavailableReason.optimizer_moment_source_unavailable.identifier(),
    )
    assert_equal(
        _raw_bits(
            _metric(
                inspection, "per_layer:1", DiagnosticField.dead_neuron_count
            ),
            0,
        ),
        UInt64(0),
    )


def test_should_reproduce_identities_and_own_numeric_source_bytes_when_repeating_inspection_after_hostile_source_mutation() raises:
    # Given: Equal authenticated snapshots and a series captured from mutable source bytes.
    var source: List[Float64] = [1.0, 2.0]
    var captured: DiagnosticNumericSeries
    try:
        captured = DiagnosticNumericSeries(source)
    except error:
        raise Error("unexpected_series_capture_refusal:" + error.identifier())
    var first = _inspect_complete()
    # When: The caller mutates its source and an equal inspection is repeated.
    source[0] = 99.0
    var second = _inspect_complete()
    # Then: Identities reproduce and the captured diagnostic evidence remains owned.
    assert_equal(
        first.inspection_identity_sha256(),
        second.inspection_identity_sha256(),
    )
    var first_value: Float64
    var second_value: Float64
    try:
        first_value = captured.value_at(0)
        second_value = captured.value_at(1)
    except error:
        raise Error("unexpected_series_access_refusal:" + error.identifier())
    assert_equal(first_value, 1.0)
    assert_equal(second_value, 2.0)


def test_should_own_matrix_values_when_copying_a_snapshot_from_mutable_source() raises:
    # Given: A finite matrix captured from caller-owned mutable source values.
    var source: List[Float64] = [1.0, 2.0, 3.0, 4.0]
    var captured: DiagnosticNumericMatrix
    var copied: DiagnosticNumericMatrix
    try:
        captured = DiagnosticNumericMatrix(2, 2, source)
        copied = captured.copy()
    except error:
        raise Error("unexpected_matrix_copy_refusal:" + error.identifier())
    # When: The caller changes its source after the matrix and its copy exist.
    source[0] = 99.0
    source[3] = 88.0
    # Then: Both snapshots retain the original values and the copied extents.
    assert_equal(copied.row_count(), UInt64(2))
    assert_equal(copied.column_count(), UInt64(2))
    var captured_first: Float64
    var captured_last: Float64
    var copied_first: Float64
    var copied_last: Float64
    try:
        captured_first = captured.value_at(0, 0)
        captured_last = captured.value_at(1, 1)
        copied_first = copied.value_at(0, 0)
        copied_last = copied.value_at(1, 1)
    except error:
        raise Error("unexpected_matrix_access_refusal:" + error.identifier())
    assert_equal(captured_first, 1.0)
    assert_equal(captured_last, 4.0)
    assert_equal(copied_first, 1.0)
    assert_equal(copied_last, 4.0)


def test_should_refuse_snapshot_mismatch_before_publication_when_snapshot_authorities_or_dimensions_disagree() raises:
    # Given: Authenticated-looking snapshots that disagree on identity or generation.
    var configuration = _configuration()
    var refusal_count = 0
    # When: Each mismatch reaches the public operation.
    # Then: Inspection is refused before a result can be published.
    try:
        _ = inspect(
            configuration,
            _CONFIGURATION_SHA256,
            _CompleteEngineSnapshot(3),
            _CompleteOptimizerSnapshot(),
        )
    except error:
        if error != DiagnosticError.invalid_identity:
            raise Error("wrong_identity_refusal:" + error.identifier())
        refusal_count += 1
    try:
        _ = inspect(
            configuration,
            _CONFIGURATION_SHA256,
            _CompleteEngineSnapshot(2),
            AbsentDiagnosticOptimizerSnapshot(),
        )
    except error:
        if error != DiagnosticError.snapshot_mismatch:
            raise Error("wrong_configuration_refusal:" + error.identifier())
        refusal_count += 1
    try:
        _ = inspect(
            configuration,
            _CONFIGURATION_SHA256,
            _CompleteEngineSnapshot(),
            _CompleteOptimizerSnapshot(1),
        )
    except error:
        if error != DiagnosticError.snapshot_mismatch:
            raise Error("wrong_generation_refusal:" + error.identifier())
        refusal_count += 1
    try:
        _ = inspect(
            configuration,
            _CONFIGURATION_SHA256,
            _CompleteEngineSnapshot(4),
            _CompleteOptimizerSnapshot(),
        )
    except error:
        if error != DiagnosticError.invalid_snapshot_shape:
            raise Error("wrong_shape_refusal:" + error.identifier())
        refusal_count += 1
    assert_equal(refusal_count, 4)


def test_should_apply_strict_thresholds_at_exact_boundaries_when_samples_equal_or_cross_the_threshold() raises:
    # Given: Values below, on, and above both strict raw-v1 thresholds.
    var values: DiagnosticNumericSeries
    try:
        values = DiagnosticNumericSeries(
            [0.0, 0.000000005, 0.00000001, 0.00005, 0.0001]
        )
    except error:
        raise Error("unexpected_threshold_series_refusal:" + error.identifier())
    # When: The shared exact reduction applies the zero and near-zero predicates.
    var zero_fraction: Float64
    var near_zero_fraction: Float64
    try:
        zero_fraction = _strict_absolute_fraction(values, 0.00000001)
        near_zero_fraction = _strict_absolute_fraction(values, 0.0001)
    except error:
        raise Error(
            "unexpected_threshold_reduction_refusal:" + error.identifier()
        )
    # Then: Boundary values are excluded under the strict less-than contract.
    assert_equal(
        bitcast[DType.uint64](zero_fraction), UInt64(0x3FD999999999999A)
    )
    assert_equal(
        bitcast[DType.uint64](near_zero_fraction),
        UInt64(0x3FE999999999999A),
    )


def test_should_reject_invalid_immutable_numeric_evidence_when_constructing_nonfinite_or_malformed_evidence() raises:
    # Given: Empty, nonfinite, shape-mismatched, and invalid optimizer inputs.
    var refusal_count = 0
    # When: Each invalid candidate reaches its owning immutable constructor.
    # Then: No invalid snapshot value is admitted.
    try:
        _ = DiagnosticNumericSeries([])
    except error:
        if error != DiagnosticError.invalid_snapshot_value:
            raise Error("wrong_empty_series_refusal:" + error.identifier())
        refusal_count += 1
    try:
        _ = DiagnosticNumericSeries(
            [bitcast[DType.float64](UInt64(0x7FF0000000000000))]
        )
    except error:
        if error != DiagnosticError.invalid_snapshot_value:
            raise Error("wrong_nonfinite_series_refusal:" + error.identifier())
        refusal_count += 1
    try:
        _ = DiagnosticNumericMatrix(2, 2, [1.0, 2.0, 3.0])
    except error:
        if error != DiagnosticError.invalid_snapshot_shape:
            raise Error("wrong_matrix_shape_refusal:" + error.identifier())
        refusal_count += 1
    try:
        _ = DiagnosticOptimizerParameterSnapshot(
            [0.0, 0.0],
            [-1.0, 0.0],
            [1.0, 1.0],
            [1.0, 1.0],
            False,
        )
    except error:
        if error != DiagnosticError.invalid_optimizer_state:
            raise Error("wrong_optimizer_state_refusal:" + error.identifier())
        refusal_count += 1
    assert_equal(refusal_count, 4)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
