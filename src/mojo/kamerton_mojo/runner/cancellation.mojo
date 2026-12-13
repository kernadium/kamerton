"""Runner-owned sequentially consistent ordered-batch cancellation state."""

from std.atomic import Atomic, Ordering
from std.memory import ArcPointer


@fieldwise_init
struct OrderedBatchCancellationReceipt(Equatable, ImplicitlyCopyable):
    """Whether this call established or merely observed cancellation."""

    var _variant: UInt8

    comptime newly_requested = OrderedBatchCancellationReceipt(_variant=1)
    comptime already_requested = OrderedBatchCancellationReceipt(_variant=2)

    def identifier(self) -> String:
        if self == Self.newly_requested:
            return "newly_requested"
        if self == Self.already_requested:
            return "already_requested"
        return "unknown_cancellation_receipt"

    def was_already_requested(self) -> Bool:
        return self == Self.already_requested

    def is_cancellation_requested(self) -> Bool:
        return True


struct _CancellationState(Movable):
    var requested: Atomic[UInt8]

    def __init__(out self):
        self.requested = Atomic[UInt8](0)


struct OrderedBatchCancellationSource(ImplicitlyCopyable):
    """One reference-semantic cancellation identity safe to share."""

    var _state: ArcPointer[_CancellationState]

    def __init__(out self):
        var state = _CancellationState()
        self._state = ArcPointer(state^)

    def is_cancellation_requested(ref self) -> Bool:
        return self._state[].requested.load[
            ordering=Ordering.SEQUENTIAL
        ]() != UInt8(0)

    def _request(ref self) -> Bool:
        var expected = Scalar[DType.uint8](0)
        return self._state[].requested.compare_exchange[
            success_ordering=Ordering.SEQUENTIAL,
            failure_ordering=Ordering.SEQUENTIAL,
        ](expected, Scalar[DType.uint8](1))


def cancel(
    source: OrderedBatchCancellationSource,
) -> OrderedBatchCancellationReceipt:
    """Idempotently signal cancellation and report whether this call won."""
    if source._request():
        return OrderedBatchCancellationReceipt.newly_requested
    return OrderedBatchCancellationReceipt.already_requested
