"""The real worker records engine CPU time beside each RUN's external clock; fake engine only."""

from pathlib import Path

from kamerton_benchmark.jsonio import require_object
from kamerton_benchmark.supervision.session_evidence import read_session_evidence
from ordinary_session_test_support import session_fixture


def test_should_record_engine_cpu_time_beside_the_clock_when_a_real_worker_runs_work(
    tmp_path: Path,
) -> None:
    # Given: the real worker supervising a fake load-once engine process.
    with (
        session_fixture(tmp_path, "good") as (worker, declaration, directory),
        worker.ordinary_session(declaration) as session,
    ):
        empty = session.empty()
        # When: one RUN is externally timed through its completed-work ACK.
        run = session.run(declaration.work_limit)
        session.finish()
        retained = read_session_evidence(directory)[2].record
    # Then: only the RUN carries the engine tree's procfs CPU time, retained with its record.
    cpu = require_object(run["engine_cpu_time"], "engine CPU time")
    assert (
        cpu["status"] == "observed"
        and cpu["source"] == "proc_pid_stat_utime_plus_stime_clock_ticks"
    )
    cpu_time_ns = cpu["cpu_time_ns"]
    assert isinstance(cpu_time_ns, int) and cpu_time_ns >= 0
    assert cpu["process_count"] == 1
    assert "engine_cpu_time" not in empty
    assert retained["engine_cpu_time"] == cpu
