"""Current independent backward diagnostics: accuracy remains NoEvidence.

Both modes compare actual MAX GPU loss/input/all parameter gradients against
current canonical stored tensors selected by semantic case/role, not hashes.
This does not replace the missing current calibrated row qualification.
"""

from std.testing import assert_equal, TestSuite
from kamerton_mojo.runner.native.native_paths import native_cwd
from kamerton_mojo.runner.selftest.selftest_max_gpu_build_inputs import (
    capture_private_max_build_inputs,
    PrivateMaxGpuBuildInputs,
)
from kamerton_mojo.runner.selftest.selftest_graph import (
    _graph_manifest,
    _select_max_graph_selftest_row,
    execute_max_gpu_graph_selftests,
)
from kamerton_mojo.runner.selftest.selftest_numeric_phase import (
    _NumericSelftestResult,
)
from kamerton_mojo.runner.selftest.selftest_fixtures import (
    _case_reference,
    _retained_fixture_content,
)
from kamerton_mojo.tensorpack import ResourceBudget
from tests.tensorpack.tensorpack_support import (
    _hash_admitted,
    _read_admitted,
    _records_admitted,
)
from tests.max_gpu.full_graph.case1a_backward_diagnostic_support import (
    _current_case1a_diagnostic_floors,
    _floor_for_role,
    _fp32_values,
    _require_current_case1a_role_error,
    _require_current_case1a_backward_diagnostic,
)


def _exercise_current_case1a(mode: String) raises:
    var root: String
    var selected: PrivateMaxGpuBuildInputs
    var expected_bytes: List[UInt8]
    var tolerance_bytes: List[UInt8]
    try:
        root = native_cwd()
        selected = capture_private_max_build_inputs(root)
        var row = _select_max_graph_selftest_row(selected.fixtures, mode)
        var manifest = _graph_manifest(selected.fixtures, row, mode)
        expected_bytes = _retained_fixture_content(
            root, _case_reference(manifest, "phase01_expected_backward")
        )
        tolerance_bytes = _retained_fixture_content(
            root, _case_reference(manifest, "phase01_backward_tolerance")
        )
    except error:
        raise Error("case1a_diagnostic_fixture_refused:" + error.message())
    var floors = _current_case1a_diagnostic_floors(tolerance_bytes, mode)
    var budget = ResourceBudget(UInt64.MAX, UInt32.MAX, UInt64.MAX)
    var expected = _read_admitted(
        expected_bytes, _hash_admitted(expected_bytes), budget
    )
    # The identity/shape/finite controls accompany a real independent numerical
    # cross-check. Same-route repeatability is NOT its expected answer.
    var phases: List[_NumericSelftestResult]
    try:
        phases = execute_max_gpu_graph_selftests(root, selected.fixtures, mode)
    except error:
        raise Error("case1a_diagnostic_execution_refused:" + error.message())
    assert_equal(len(phases), 2)
    assert_equal(phases[1].phase, "canonical_backward_v1")
    assert_equal(phases[1].disposition, "no_evidence")
    var observed = _read_admitted(
        phases[1].observed_bytes, phases[1].observed_sha256, budget
    )
    _require_current_case1a_backward_diagnostic(observed, expected, floors)
    # Every stored role has a discriminating finite-error control. These
    # authored mutations are not replacement goldens or tolerance calibration.
    var checked = 0
    var references = _records_admitted(expected)
    for index in range(len(references)):
        var role = references[index].name()
        var values = _fp32_values(references[index])
        var limit = _floor_for_role(
            floors, role, references[index].element_data_type().identifier()
        )
        _require_current_case1a_role_error(role, values, values, limit)
        var corrupt = values.copy()
        corrupt[0] = Float64(3.0e38)
        var refused = False
        try:
            _require_current_case1a_role_error(role, corrupt, values, limit)
        except error:
            assert_equal(
                String(error), "case1a_diagnostic_floor_exceeded:" + role
            )
            refused = True
        assert_equal(refused, True)
        checked += 1
    assert_equal(checked, Int(phases[1].comparison_count))
    print(
        "current_case1a_backward_diagnostic",
        mode,
        "roles",
        checked,
        "accuracy=NoEvidence current_TOL_verdict=false",
    )


def test_should_compare_current_fp32_backward_when_max_gpu_executes_current_case1a() raises:
    # Given: Current independently generated fp32 backward tensors and floors.
    # When: The selected MAX GPU route executes current case1a reverse.
    _exercise_current_case1a("fp32")
    # Then: Independent expectations bound every role and corruptions refuse.


def test_should_compare_current_bf16_backward_when_max_gpu_executes_current_case1a() raises:
    # Given: Current bf16 inputs and independent backward tensors and floors.
    # When: The selected MAX GPU route executes current case1a reverse.
    _exercise_current_case1a("bf16")
    # Then: Input stores, fp32 master gradients and loss are checked without qualification.


def _mixed_mode_floor_bytes() -> List[UInt8]:
    return List(
        String(
            '{"contract_id":"kamerton:tolerance:1.0","payload":{"comparisons":['
            + '{"comparison_id":"loss","concrete_absolute_floor":0.25,"numeric_mode":"fp32"},'
            + '{"comparison_id":"input_projection.input_gradient","concrete_absolute_floor":0.5,"numeric_mode":"bf16"},'
            + '{"comparison_id":"output_projection.weight_gradient","concrete_absolute_floor":0.75,"numeric_mode":"fp32"}'
            + "]}}"
        ).as_bytes()
    )


def test_should_retain_fp32_loss_and_master_gradient_floors_when_case_mode_is_bf16() raises:
    # Given: Independent authored rows matching the real mixed stored-mode contract.
    var floors = _current_case1a_diagnostic_floors(
        _mixed_mode_floor_bytes(), "bf16"
    )
    # When: Each floor is selected using its reference tensor's stored dtype.
    var loss = _floor_for_role(floors, "loss", "fp32")
    var input = _floor_for_role(floors, "input_gradient", "bf16")
    var weight = _floor_for_role(floors, "output_projection.weight", "fp32")
    # Then: All rows survive, including FP32 loss and parameter gradient rows.
    assert_equal(len(floors), 3)
    assert_equal(loss, Float64(0.25))
    assert_equal(input, Float64(0.5))
    assert_equal(weight, Float64(0.75))


def test_should_refuse_wrong_reference_dtype_when_floor_has_a_different_stored_mode() raises:
    # Given: A valid mixed-mode asset; enclosing bf16 is not every row's dtype.
    var floors = _current_case1a_diagnostic_floors(
        _mixed_mode_floor_bytes(), "bf16"
    )
    var refused = False
    # When: A caller incorrectly treats the FP32 loss row as BF16 storage.
    try:
        _ = _floor_for_role(floors, "loss", "bf16")
    except error:
        assert_equal(String(error), "case1a_diagnostic_mode_mismatch:loss")
        refused = True
    # Then: Mismatched per-row semantics refuse rather than silently filtering.
    assert_equal(refused, True)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
