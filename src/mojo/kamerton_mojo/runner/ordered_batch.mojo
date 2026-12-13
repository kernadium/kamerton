"""Finite stop-first composition over one consumer-owned dispatch port."""

from std.collections import List

from kamerton_mojo.runner.cancellation import (
    OrderedBatchCancellationSource,
)
from kamerton_mojo.runner.errors import OrderedBatchError


comptime _ORDERED_BATCH_CONTRACT_ID = "kamerton:ordered-batch:1.0"
comptime _MAXIMUM_ITEM_COUNT = 1024


@fieldwise_init
struct _SingleRequestResultAdmission(Equatable, ImplicitlyCopyable):
    var _variant: UInt8


comptime _SINGLE_REQUEST_RESULT_ADMISSION = _SingleRequestResultAdmission(
    _variant=0xB4
)


def _is_item_id(value: String) -> Bool:
    var bytes = value.as_bytes()
    if len(bytes) == 0 or len(bytes) > 128:
        return False
    for character in bytes:
        if not (
            (character >= 65 and character <= 90)
            or (character >= 97 and character <= 122)
            or (character >= 48 and character <= 57)
            or character == 46
            or character == 95
            or character == 58
            or character == 45
        ):
            return False
    return True


struct RunnerSingleRequestResult(Movable):
    """Exact exit and report bytes returned by one ordinary dispatch."""

    var _exit_code: Int32
    var _report_published: Bool
    var _report_bytes: List[UInt8]

    def __init__(
        out self,
        exit_code: Int32,
        report_published: Bool,
        report_bytes: List[UInt8],
        admission: _SingleRequestResultAdmission,
    ) raises OrderedBatchError:
        var has_report = len(report_bytes) != 0
        if (
            admission != _SINGLE_REQUEST_RESULT_ADMISSION
            or exit_code < 0
            or exit_code > 5
            or report_published != has_report
            or exit_code == 0
            and not report_published
        ):
            raise OrderedBatchError.invalid_single_request_result
        self._exit_code = exit_code
        self._report_published = report_published
        self._report_bytes = report_bytes.copy()

    def _authenticated_copy(self) raises OrderedBatchError -> Self:
        return Self(
            self._exit_code,
            self._report_published,
            self._report_bytes,
            _SINGLE_REQUEST_RESULT_ADMISSION,
        )

    def exit_code(self) -> Int32:
        return self._exit_code

    def succeeded(self) -> Bool:
        return self._exit_code == 0

    def report_published(self) -> Bool:
        return self._report_published

    def report_bytes(self) -> List[UInt8]:
        return self._report_bytes.copy()


def _admit_single_request_result(
    exit_code: Int32,
    report_published: Bool,
    report_bytes: List[UInt8],
) raises OrderedBatchError -> RunnerSingleRequestResult:
    """Admit bytes already authenticated by the ordinary dispatch boundary."""
    return RunnerSingleRequestResult(
        exit_code,
        report_published,
        report_bytes,
        _SINGLE_REQUEST_RESULT_ADMISSION,
    )


trait OrderedBatchItemPort(Deinitable, Movable):
    """Consumer-owned binding from one batch identity to ordinary dispatch."""

    def item_id(self) -> String:
        ...

    def execute(
        mut self,
    ) raises OrderedBatchError -> RunnerSingleRequestResult:
        ...


struct OrderedBatchRequest[SourceType: OrderedBatchItemPort](Movable):
    """One captured finite resident envelope of dispatch-bound items."""

    var _items: List[Self.SourceType]
    var _item_ids: List[String]

    def __init__(
        out self, var items: List[Self.SourceType]
    ) raises OrderedBatchError:
        if len(items) == 0:
            raise OrderedBatchError.empty_batch
        if len(items) > _MAXIMUM_ITEM_COUNT:
            raise OrderedBatchError.item_limit_exceeded
        var item_ids = List[String](capacity=len(items))
        for index in range(len(items)):
            var item_id = items[index].item_id()
            if not _is_item_id(item_id):
                raise OrderedBatchError.noncanonical_item_id
            for prior in range(index):
                if item_ids[prior] == item_id:
                    raise OrderedBatchError.duplicate_item_id
            item_ids.append(item_id)
        self._items = items^
        self._item_ids = item_ids^

    def contract_id(self) -> String:
        return _ORDERED_BATCH_CONTRACT_ID

    def item_count(self) -> UInt64:
        return UInt64(len(self._item_ids))

    def item_id_at(self, index: UInt64) raises OrderedBatchError -> String:
        if index >= self.item_count():
            raise OrderedBatchError.executor_contract_violation
        return self._item_ids[Int(index)]

    def _authenticate(self) raises OrderedBatchError:
        if len(self._items) != len(self._item_ids):
            raise OrderedBatchError.item_identity_changed
        for index in range(len(self._items)):
            var item_id = self._items[index].item_id()
            if not _is_item_id(item_id) or item_id != self._item_ids[index]:
                raise OrderedBatchError.item_identity_changed

    def _execute_at(
        mut self, index: Int
    ) raises OrderedBatchError -> RunnerSingleRequestResult:
        if index < 0 or index >= len(self._items):
            raise OrderedBatchError.executor_contract_violation
        var result = self._items[index].execute()
        return result._authenticated_copy()


@fieldwise_init
struct OrderedBatchItemDisposition(Equatable, ImplicitlyCopyable):
    """Closed disposition for one identity-preserving result row."""

    var _variant: UInt8

    comptime executed_success = OrderedBatchItemDisposition(_variant=1)
    comptime executed_failure = OrderedBatchItemDisposition(_variant=2)
    comptime not_run_after_failure = OrderedBatchItemDisposition(_variant=3)
    comptime cancelled_before_execution = OrderedBatchItemDisposition(
        _variant=4
    )

    def identifier(self) -> String:
        if self == Self.executed_success:
            return "executed_success"
        if self == Self.executed_failure:
            return "executed_failure"
        if self == Self.not_run_after_failure:
            return "not_run_after_failure"
        if self == Self.cancelled_before_execution:
            return "cancelled_before_execution"
        return "unknown_ordered_batch_disposition"


struct OrderedBatchItemResult(Movable):
    """One stable item identity and its exact execution outcome."""

    var _item_id: String
    var _disposition: OrderedBatchItemDisposition
    var _has_single_request_result: Bool
    var _single_request_exit_code: Int32
    var _single_request_report_published: Bool
    var _single_request_report_bytes: List[UInt8]

    def __init__(
        out self,
        item_id: String,
        disposition: OrderedBatchItemDisposition,
        has_single_request_result: Bool,
        single_request_exit_code: Int32,
        single_request_report_published: Bool,
        single_request_report_bytes: List[UInt8],
    ) raises OrderedBatchError:
        var executed = (
            disposition == OrderedBatchItemDisposition.executed_success
            or disposition == OrderedBatchItemDisposition.executed_failure
        )
        if (
            not _is_item_id(item_id)
            or executed != has_single_request_result
            or disposition == OrderedBatchItemDisposition.executed_success
            and single_request_exit_code != 0
            or disposition == OrderedBatchItemDisposition.executed_failure
            and single_request_exit_code == 0
        ):
            raise OrderedBatchError.invalid_disposition
        if executed:
            _ = RunnerSingleRequestResult(
                single_request_exit_code,
                single_request_report_published,
                single_request_report_bytes,
                _SINGLE_REQUEST_RESULT_ADMISSION,
            )
        elif (
            disposition != OrderedBatchItemDisposition.not_run_after_failure
            and disposition
            != OrderedBatchItemDisposition.cancelled_before_execution
        ):
            raise OrderedBatchError.invalid_disposition
        self._item_id = item_id
        self._disposition = disposition
        self._has_single_request_result = has_single_request_result
        self._single_request_exit_code = single_request_exit_code
        self._single_request_report_published = single_request_report_published
        self._single_request_report_bytes = single_request_report_bytes.copy()

    @staticmethod
    def executed(
        item_id: String,
        var result: RunnerSingleRequestResult,
    ) raises OrderedBatchError -> Self:
        var disposition = (
            OrderedBatchItemDisposition.executed_success if result.succeeded() else OrderedBatchItemDisposition.executed_failure
        )
        return Self(
            item_id,
            disposition,
            True,
            result.exit_code(),
            result.report_published(),
            result.report_bytes(),
        )

    @staticmethod
    def not_executed(
        item_id: String, disposition: OrderedBatchItemDisposition
    ) raises OrderedBatchError -> Self:
        return Self(item_id, disposition, False, 1, False, List[UInt8]())

    def copy(self) raises OrderedBatchError -> Self:
        return Self(
            self._item_id,
            self._disposition,
            self._has_single_request_result,
            self._single_request_exit_code,
            self._single_request_report_published,
            self._single_request_report_bytes,
        )

    def item_id(self) -> String:
        return self._item_id

    def disposition(self) -> OrderedBatchItemDisposition:
        return self._disposition

    def has_single_request_result(self) -> Bool:
        return self._has_single_request_result

    def single_request_exit_code(self) raises OrderedBatchError -> Int32:
        if not self._has_single_request_result:
            raise OrderedBatchError.invalid_disposition
        return self._single_request_exit_code

    def single_request_report_published(
        self,
    ) raises OrderedBatchError -> Bool:
        if not self._has_single_request_result:
            raise OrderedBatchError.invalid_disposition
        return self._single_request_report_published

    def single_request_report_bytes(
        self,
    ) raises OrderedBatchError -> List[UInt8]:
        if not self._has_single_request_result:
            raise OrderedBatchError.invalid_disposition
        return self._single_request_report_bytes.copy()


struct OrderedBatchResult(Movable):
    """Complete immutable result with one row per request item."""

    var _items: List[OrderedBatchItemResult]

    def __init__(out self, var items: List[OrderedBatchItemResult]):
        self._items = items^

    def item_count(self) -> UInt64:
        return UInt64(len(self._items))

    def item_at(
        self, index: UInt64
    ) raises OrderedBatchError -> OrderedBatchItemResult:
        if index >= self.item_count():
            raise OrderedBatchError.invalid_disposition
        return self._items[Int(index)].copy()


def _fill_tail[
    SourceType: OrderedBatchItemPort
](
    batch: OrderedBatchRequest[SourceType],
    mut results: List[OrderedBatchItemResult],
    start: Int,
    disposition: OrderedBatchItemDisposition,
) raises OrderedBatchError:
    for index in range(start, Int(batch.item_count())):
        results.append(
            OrderedBatchItemResult.not_executed(
                batch.item_id_at(UInt64(index)), disposition
            )
        )


def run_ordered_batch[
    SourceType: OrderedBatchItemPort
](
    mut batch: OrderedBatchRequest[SourceType],
    cancellation: OrderedBatchCancellationSource,
) raises OrderedBatchError -> OrderedBatchResult:
    """Execute in request order, stopping after failure or cancellation."""

    batch._authenticate()
    var results = List[OrderedBatchItemResult](capacity=Int(batch.item_count()))
    for index in range(Int(batch.item_count())):
        if cancellation.is_cancellation_requested():
            _fill_tail(
                batch,
                results,
                index,
                OrderedBatchItemDisposition.cancelled_before_execution,
            )
            break
        var item_id = batch.item_id_at(UInt64(index))
        var single = batch._execute_at(index)
        var succeeded = single.succeeded()
        results.append(OrderedBatchItemResult.executed(item_id, single^))
        if not succeeded:
            _fill_tail(
                batch,
                results,
                index + 1,
                OrderedBatchItemDisposition.not_run_after_failure,
            )
            break
    return OrderedBatchResult(results^)
