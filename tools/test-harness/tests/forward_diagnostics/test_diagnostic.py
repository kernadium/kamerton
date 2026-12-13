"""A diagnostic uses the real session interface; the clock here does not measure performance."""

from unittest.mock import Mock

import pytest
from kamerton_benchmark.forward_diagnostics.diagnostic import collect_forward_diagnostic
from kamerton_benchmark.jsonio import BenchmarkError
from kamerton_benchmark.supervision.session_client import OrdinarySessionClient


def test_should_finish_only_acknowledged_forwards_when_budget_expires() -> None:
    # Given: a ready session and two acknowledged operations, the second crossing the deadline.
    session = Mock(spec_set=OrdinarySessionClient)
    ticks = iter((0, 900_000_000, 1_100_000_000))

    # When: collecting with a one-second budget.
    record = collect_forward_diagnostic(
        session, seconds=1, declared_work_limit=5, clock_ns=ticks.__next__
    )

    # Then: finish the positive prefix, with no speed value or publication claim.
    assert record == {
        "kind": "forward_diagnostic",
        "publication_eligible": False,
        "completed_forwards": 2,
        "stop": "time_budget",
        "budget_seconds": 1,
    }
    assert [call.args for call in session.run.call_args_list] == [(1,), (1,)]
    session.finish.assert_called_once_with()


def test_should_respect_declared_work_even_when_clock_does_not_advance() -> None:
    # Given: an engine allowed only one completed forward.
    session = Mock(spec_set=OrdinarySessionClient)

    # When: more collection time remains.
    record = collect_forward_diagnostic(
        session, seconds=10, declared_work_limit=1, clock_ns=lambda: 0
    )

    # Then: no second run is sent.
    assert record["stop"] == "work_limit"
    session.run.assert_called_once_with(1)
    session.finish.assert_called_once_with()


@pytest.mark.parametrize("command", ["run", "finish"], ids=["run-refused", "finish-refused"])
def test_should_not_report_a_success_when_a_session_command_fails(command: str) -> None:
    # Given: a refusal from the engine or its supervisor.
    session = Mock(spec_set=OrdinarySessionClient)
    getattr(session, command).side_effect = BenchmarkError("BENCH_SESSION_PROTOCOL", "refused")

    # When: the diagnostic reaches the refused command.
    with pytest.raises(BenchmarkError, match="refused"):
        collect_forward_diagnostic(session, seconds=1, declared_work_limit=1)
    # Then: FINISH was attempted only if RUN succeeded.
    assert session.finish.call_count == int(command == "finish")
