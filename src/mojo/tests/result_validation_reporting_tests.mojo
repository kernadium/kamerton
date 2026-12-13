"""CPU controls for result validation and independent collect-all reporting."""

from std.testing import assert_equal, TestSuite
from kamerton_mojo.tensorpack import TensorPack, TensorRecord
from tests.tensorpack.tensorpack_support import (
    _data_type_admitted,
    _record_admitted,
)
from tests.max_gpu.full_graph.result_storage_support import _record
from tests.max_gpu.full_graph.result_validation_support import (
    _collect_absolute_error_limit,
    _collect_validation_condition,
    _collect_result_storage_structure,
    _require_absolute_error_limit,
    _require_validation_predicate_success,
)


def _expected[
    bf16_input: Bool = False
](include_input: Bool = True) raises -> TensorPack:
    var records = List[TensorRecord]()
    if include_input:
        var payload: List[UInt8]
        comptime if bf16_input:
            payload = [0, 0]
        else:
            payload = [0, 0, 0, 0]
        records.append(
            _record_admitted(
                name="input_gradient",
                data_type=_data_type_admitted("bf16" if bf16_input else "fp32"),
                shape=[UInt64(1)],
                payload=payload,
            )
        )
    records.append(
        _record_admitted(
            name="loss",
            data_type=_data_type_admitted("fp32"),
            shape=[UInt64(1)],
            payload=[0, 0, 0, 0],
        )
    )
    try:
        return TensorPack(records^)
    except error:
        raise Error("reporting_fixture_refused:" + error.identifier())


def _final_failure(failures: List[String]) -> String:
    try:
        _require_validation_predicate_success(failures)
    except error:
        return String(error)
    return "not_refused"


def test_should_collect_both_failures_when_independent_validation_floors_are_exceeded() raises:
    # Given: Two independent one-element validation expectations and zero bands.
    var expected = _expected()
    var failures = List[String]()
    # When: Both actual predicates fail and a later independent predicate passes.
    _collect_absolute_error_limit(
        failures, "loss", [UInt64(0x3F800000)], expected, 0
    )
    _collect_absolute_error_limit(
        failures, "input_gradient", [UInt64(0x40000000)], expected, 0
    )
    _collect_absolute_error_limit(failures, "loss", [UInt64(0)], expected, 0)
    # Then: Neither failure is hidden and the unchanged Error exit remains required.
    assert_equal(len(failures), 2)
    assert_equal(
        failures[0].startswith(
            "result_validation_concrete_floor_exceeded:loss:"
        ),
        True,
    )
    assert_equal(
        failures[1].startswith(
            "result_validation_concrete_floor_exceeded:input_gradient:"
        ),
        True,
    )
    assert_equal(_final_failure(failures), failures[0] + "\n" + failures[1])


def test_should_preserve_exact_single_failure_when_one_validation_floor_is_exceeded() raises:
    # Given: One actual numerical failure from the unchanged raw predicate.
    var expected = _expected()
    var old_message = String()
    try:
        _require_absolute_error_limit(
            "loss", [UInt64(0x3F800000)], _record(expected, "loss"), 0
        )
    except error:
        old_message = String(error)
    var failures = List[String]()
    # When: The same candidate passes through collect-all reporting.
    _collect_absolute_error_limit(
        failures, "loss", [UInt64(0x3F800000)], expected, 0
    )
    # Then: Existing failure bytes and final Error behavior are unchanged.
    assert_equal(len(failures), 1)
    assert_equal(
        old_message.startswith(
            "result_validation_concrete_floor_exceeded:loss:"
        ),
        True,
    )
    assert_equal(_final_failure(failures), old_message)


def test_should_skip_only_dependent_predicate_when_expected_record_is_missing() raises:
    # Given: A validated pack has loss but lacks input-gradient data.
    var expected = _expected(include_input=False)
    var failures = List[String]()
    # When: Missing-record admission fails, then independent loss is evaluated.
    _collect_absolute_error_limit(
        failures, "input_gradient", [UInt64(0)], expected, 0
    )
    _collect_absolute_error_limit(failures, "loss", [UInt64(0)], expected, 0)
    # Then: No fake expected tensor is created and only its dependent row fails.
    assert_equal(len(failures), 1)
    assert_equal(
        failures[0].startswith("validation_tensor_missing:input_gradient:"),
        True,
    )
    assert_equal(_final_failure(failures), failures[0])


def test_should_retain_finite_refusal_when_an_independent_candidate_is_nonfinite() raises:
    # Given: One nonfinite loss payload and an independent finite gradient.
    var expected = _expected()
    var failures = List[String]()
    # When: Both unchanged predicates run, despite the first finite refusal.
    _collect_absolute_error_limit(
        failures, "loss", [UInt64(0x7F800000)], expected, 0
    )
    _collect_absolute_error_limit(
        failures, "input_gradient", [UInt64(0)], expected, 0
    )
    # Then: The original finite refusal remains the final failure identifier.
    assert_equal(len(failures), 1)
    assert_equal(_final_failure(failures), "result_validation_nonfinite:loss")


def test_should_finish_without_failure_when_every_retained_predicate_passes() raises:
    # Given: Exact finite BF16 input and FP32 loss storage expectations.
    var expected = _expected[True]()
    var failures = List[String]()
    # When: Structural, count and numerical predicates all pass independently.
    _collect_result_storage_structure[16](
        failures, "input_gradient", [UInt64(0)], expected
    )
    _collect_result_storage_structure[32](
        failures, "loss", [UInt64(0)], expected
    )
    _collect_validation_condition(
        failures, "gradient_count", True, "count_mismatch"
    )
    _collect_absolute_error_limit(failures, "loss", [UInt64(0)], expected, 0)
    _require_validation_predicate_success(failures)
    # Then: No failure or zero-count numerical substitute is synthesized.
    assert_equal(len(failures), 0)


def test_should_collect_storage_failures_when_shape_and_encoding_are_invalid() raises:
    # Given: Exact BF16/FP32 records, a wrong input shape and overwide loss code.
    var expected = _expected[True]()
    var failures = List[String]()
    # When: Both independent structural guards execute before a valid numeric row.
    _collect_result_storage_structure[16](
        failures, "input_gradient", [UInt64(0), 0], expected
    )
    _collect_result_storage_structure[32](
        failures, "loss", [UInt64(0x100000000)], expected
    )
    _collect_absolute_error_limit(failures, "loss", [UInt64(0)], expected, 0)
    # Then: Existing shape/encoding refusals are both retained in final Error.
    assert_equal(len(failures), 2)
    assert_equal(failures[0], "result_validation_shape_mismatch:input_gradient")
    assert_equal(failures[1], "result_validation_candidate_dtype_mismatch:loss")
    assert_equal(_final_failure(failures), failures[0] + "\n" + failures[1])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
