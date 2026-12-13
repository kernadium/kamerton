"""BDD coverage for runner-owned ordered-batch cancellation."""

from std.testing import assert_equal, TestSuite

from kamerton_mojo.runner import (
    cancel,
    OrderedBatchCancellationReceipt,
    OrderedBatchCancellationSource,
)


def test_should_signal_once_when_cancellation_is_requested_repeatedly() raises:
    # Given: One fresh source and a second handle to its shared identity.
    var source = OrderedBatchCancellationSource()
    assert_equal(source.is_cancellation_requested(), False)
    var shared_observer = source
    # When: The same shared identity is cancelled through both handles.
    var first = cancel(shared_observer)
    var second = cancel(source)
    # Then: The first call establishes the signal and every later call observes it.
    if first != OrderedBatchCancellationReceipt.newly_requested:
        raise Error("first cancellation receipt was not newly requested")
    assert_equal(first.identifier(), "newly_requested")
    assert_equal(first.was_already_requested(), False)
    assert_equal(first.is_cancellation_requested(), True)
    if second != OrderedBatchCancellationReceipt.already_requested:
        raise Error("second cancellation receipt was not already requested")
    assert_equal(second.identifier(), "already_requested")
    assert_equal(second.was_already_requested(), True)
    assert_equal(shared_observer.is_cancellation_requested(), True)
    assert_equal(source.is_cancellation_requested(), True)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
