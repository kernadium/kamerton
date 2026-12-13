"""BDD coverage for finite stop-first ordered runner batches."""

from std.atomic import Atomic, Ordering
from std.collections import List
from std.memory import ArcPointer
from std.testing import assert_equal, TestSuite

from kamerton_mojo.runner import (
    cancel,
    run_ordered_batch,
    OrderedBatchCancellationSource,
    OrderedBatchError,
    OrderedBatchItemDisposition,
    OrderedBatchItemPort,
    OrderedBatchRequest,
    OrderedBatchResult,
    RunnerSingleRequestResult,
)
from kamerton_mojo.runner.ordered_batch import (
    _admit_single_request_result,
)
from tests.byte_support import _bytes


struct _ExecutionTrace(Movable):
    var sequence: Atomic[UInt8]

    def __init__(out self):
        self.sequence = Atomic[UInt8](0)


struct _TestBatchItem(Movable, OrderedBatchItemPort):
    var _item_id: String
    var _expected_sequence: UInt8
    var _exit_code: Int32
    var _report: String
    var _cancel_after_execution: Bool
    var _must_not_execute: Bool
    var _trace: ArcPointer[_ExecutionTrace]
    var _cancellation: OrderedBatchCancellationSource

    def __init__(
        out self,
        item_id: String,
        expected_sequence: UInt8,
        exit_code: Int32,
        report: String,
        cancel_after_execution: Bool,
        must_not_execute: Bool,
        var trace: ArcPointer[_ExecutionTrace],
        cancellation: OrderedBatchCancellationSource,
    ):
        self._item_id = item_id
        self._expected_sequence = expected_sequence
        self._exit_code = exit_code
        self._report = report
        self._cancel_after_execution = cancel_after_execution
        self._must_not_execute = must_not_execute
        self._trace = trace^
        self._cancellation = cancellation

    def item_id(self) -> String:
        return self._item_id

    def execute(
        mut self,
    ) raises OrderedBatchError -> RunnerSingleRequestResult:
        if self._must_not_execute:
            raise OrderedBatchError.executor_contract_violation
        var expected = Scalar[DType.uint8](self._expected_sequence)
        if not self._trace[].sequence.compare_exchange[
            success_ordering=Ordering.SEQUENTIAL,
            failure_ordering=Ordering.SEQUENTIAL,
        ](expected, Scalar[DType.uint8](self._expected_sequence + 1)):
            raise OrderedBatchError.executor_contract_violation
        if self._cancel_after_execution:
            _ = cancel(self._cancellation)
        return _admit_single_request_result(
            self._exit_code, True, _bytes(self._report)
        )


def _item(
    item_id: String,
    expected_sequence: UInt8,
    exit_code: Int32,
    var trace: ArcPointer[_ExecutionTrace],
    cancellation: OrderedBatchCancellationSource,
    cancel_after_execution: Bool = False,
    must_not_execute: Bool = False,
) -> _TestBatchItem:
    return _TestBatchItem(
        item_id,
        expected_sequence,
        exit_code,
        '{"item":"' + item_id + '"}',
        cancel_after_execution,
        must_not_execute,
        trace^,
        cancellation,
    )


def _result_at(
    result: OrderedBatchResult, index: UInt64
) raises -> Tuple[String, String, Bool, Int32, List[UInt8]]:
    try:
        var item = result.item_at(index)
        var exit_code = Int32(-1)
        var report = List[UInt8]()
        if item.has_single_request_result():
            exit_code = item.single_request_exit_code()
            report = item.single_request_report_bytes()
        return (
            item.item_id(),
            item.disposition().identifier(),
            item.has_single_request_result(),
            exit_code,
            report^,
        )
    except error:
        raise Error(
            "unexpected_ordered_batch_result_refusal:" + error.identifier()
        )


def _run(
    var items: List[_TestBatchItem],
    cancellation: OrderedBatchCancellationSource,
) raises -> OrderedBatchResult:
    try:
        var request = OrderedBatchRequest(items^)
        return run_ordered_batch(request, cancellation)
    except error:
        raise Error("unexpected_ordered_batch_refusal:" + error.identifier())


def test_should_preserve_exact_rows_when_all_dispatches_succeed() raises:
    # Given: Two dispatch-bound items with independently owned report bytes.
    var trace_state = _ExecutionTrace()
    var trace = ArcPointer(trace_state^)
    var cancellation = OrderedBatchCancellationSource()
    var items = List[_TestBatchItem]()
    items.append(_item("first", 0, 0, trace.copy(), cancellation))
    items.append(_item("second", 1, 0, trace.copy(), cancellation))
    # When: The resident batch executes in declared order.
    var result = _run(items^, cancellation)
    # Then: Both identities and exact single-request bytes remain unchanged.
    assert_equal(result.item_count(), UInt64(2))
    assert_equal(
        trace[].sequence.load[ordering=Ordering.SEQUENTIAL](), UInt8(2)
    )
    var first = _result_at(result, 0)
    var second = _result_at(result, 1)
    assert_equal(first[0], "first")
    assert_equal(first[1], "executed_success")
    assert_equal(first[2], True)
    assert_equal(first[3], Int32(0))
    assert_equal(first[4], _bytes('{"item":"first"}'))
    assert_equal(second[0], "second")
    assert_equal(second[1], "executed_success")


def test_should_stop_later_dispatches_when_one_item_fails() raises:
    # Given: Success, nonfinite failure, and a forbidden third execution.
    var trace_state = _ExecutionTrace()
    var trace = ArcPointer(trace_state^)
    var cancellation = OrderedBatchCancellationSource()
    var items = List[_TestBatchItem]()
    items.append(_item("first", 0, 0, trace.copy(), cancellation))
    items.append(_item("failing", 1, 3, trace.copy(), cancellation))
    items.append(
        _item(
            "later",
            2,
            0,
            trace.copy(),
            cancellation,
            must_not_execute=True,
        )
    )
    # When: The second ordinary dispatch returns a nonzero protocol result.
    var result = _run(items^, cancellation)
    # Then: Its report is retained and the later identity is explicitly not run.
    assert_equal(
        trace[].sequence.load[ordering=Ordering.SEQUENTIAL](), UInt8(2)
    )
    var failed = _result_at(result, 1)
    var later = _result_at(result, 2)
    assert_equal(failed[1], "executed_failure")
    assert_equal(failed[3], Int32(3))
    assert_equal(later[0], "later")
    assert_equal(later[1], "not_run_after_failure")
    assert_equal(later[2], False)


def test_should_cancel_only_between_items_when_signal_arrives_during_dispatch() raises:
    # Given: A first item that signals the shared source and a forbidden second item.
    var trace_state = _ExecutionTrace()
    var trace = ArcPointer(trace_state^)
    var cancellation = OrderedBatchCancellationSource()
    var items = List[_TestBatchItem]()
    items.append(
        _item(
            "active",
            0,
            0,
            trace.copy(),
            cancellation,
            cancel_after_execution=True,
        )
    )
    items.append(
        _item(
            "queued",
            1,
            0,
            trace.copy(),
            cancellation,
            must_not_execute=True,
        )
    )
    # When: Cancellation becomes visible while the first dispatch is active.
    var result = _run(items^, cancellation)
    # Then: The active result completes and cancellation stops only the next item.
    assert_equal(
        trace[].sequence.load[ordering=Ordering.SEQUENTIAL](), UInt8(1)
    )
    assert_equal(_result_at(result, 0)[1], "executed_success")
    var queued = _result_at(result, 1)
    assert_equal(queued[0], "queued")
    assert_equal(queued[1], "cancelled_before_execution")
    assert_equal(queued[2], False)


def _admission_refusal(
    var items: List[_TestBatchItem],
) raises -> OrderedBatchError:
    try:
        _ = OrderedBatchRequest(items^)
    except error:
        return error
    raise Error("ordered batch admission mutation was not refused")


def test_should_refuse_whole_envelope_when_batch_admission_is_invalid() raises:
    # Given: Empty, duplicate, invalid-identity, and above-bound item sets.
    var trace_state = _ExecutionTrace()
    var trace = ArcPointer(trace_state^)
    var cancellation = OrderedBatchCancellationSource()
    var empty = List[_TestBatchItem]()
    assert_equal(_admission_refusal(empty^).identifier(), "empty_batch")
    var duplicate = List[_TestBatchItem]()
    duplicate.append(_item("same", 0, 0, trace.copy(), cancellation))
    duplicate.append(_item("same", 0, 0, trace.copy(), cancellation))
    assert_equal(
        _admission_refusal(duplicate^).identifier(), "duplicate_item_id"
    )
    var invalid = List[_TestBatchItem]()
    invalid.append(_item("not valid", 0, 0, trace.copy(), cancellation))
    assert_equal(
        _admission_refusal(invalid^).identifier(), "noncanonical_item_id"
    )
    var oversized = List[_TestBatchItem](capacity=1025)
    for index in range(1025):
        oversized.append(_item(String(index), 0, 0, trace.copy(), cancellation))
    # When: Each complete envelope is admitted before any execution.
    # Then: The exact finite/identity refusal occurs and no item runs.
    assert_equal(
        _admission_refusal(oversized^).identifier(), "item_limit_exceeded"
    )
    assert_equal(
        trace[].sequence.load[ordering=Ordering.SEQUENTIAL](), UInt8(0)
    )


def test_should_refuse_invalid_single_result_when_executor_returns_it() raises:
    # Given: A direct result with an unknown exit or success without a report.
    var unknown = List[UInt8]()
    var missing = List[UInt8]()
    var unknown_error = Optional[OrderedBatchError]()
    var missing_error = Optional[OrderedBatchError]()
    # When: The consumer-owned dispatch result crosses the batch boundary.
    try:
        _ = _admit_single_request_result(6, False, unknown)
    except error:
        unknown_error = Optional[OrderedBatchError](error)
    try:
        _ = _admit_single_request_result(0, False, missing)
    except error:
        missing_error = Optional[OrderedBatchError](error)
    # Then: Neither malformed result can be classified as an executed row.
    if not unknown_error or not missing_error:
        raise Error("invalid single-request result was not refused")
    assert_equal(
        unknown_error.value().identifier(), "invalid_single_request_result"
    )
    assert_equal(
        missing_error.value().identifier(), "invalid_single_request_result"
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
