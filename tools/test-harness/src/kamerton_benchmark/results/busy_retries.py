"""A job that fails only because the machine was busy runs again on the same files.

Busy means one of two refusals that say nothing about the job itself: another owner holds the
machine lock when the job would start, or the harness's own CPU check found the host busy for its
whole two-minute wait. Any other failure stays the job's result.

The first attempt runs at once. Before each further attempt the run waits for a quiet host, then
runs the same job again as a new attempt of the same queue job. A job gets at most
BUSY_ATTEMPT_LIMIT attempts. After its last busy failure the run stops instead of starting later
jobs; the job stays runnable, so the next run on the same state root resumes at that job, on the
same files. Every busy failure is recorded: job, attempt, time and reason.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import UTC, datetime
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

from ..jsonio import BenchmarkError, JsonObject
from ..machine.measurement_cpu import processor_use_complaint

# contract: at most three attempts per job; after the third busy failure the run stops.
BUSY_ATTEMPT_LIMIT = 3
# contract: the host is quiet after three ten-second windows in a row under 5 percent busy,
# system-wide: the test the published procedure applies before the run starts.
QUIET_WINDOWS = 3
QUIET_BUSY_PERCENT = Decimal(5)
# contract: one wait for a quiet host lasts at most 30 minutes; a wait that runs out counts as a
# busy failure of the job.
QUIET_WAIT_LIMIT_SECONDS = 1800
MACHINE_BUSY = "BENCH_MACHINE_BUSY"
BUSY_RECORD_SCHEMA = "kamerton.busy-failure/v1"
BUSY_RECORD_FOLDER = Path("busy-failures")
# The two refusals that only say the machine was busy, by error code and exact message.
_BUSY_REFUSALS = frozenset(
    {
        ("BENCH_MEASUREMENT_LOCK", "shared execution resource is locked"),
        ("BENCH_MEAS_FITNESS", "cpu_busy_exceeded"),
    }
)
_NO_QUIET_HOST = "no quiet host within the wait limit"


def is_busy_refusal(error: BenchmarkError) -> bool:
    """True for the two refusals that only say the machine was busy."""
    return (error.code, str(error)) in _BUSY_REFUSALS


def recorded_failure(error: BenchmarkError) -> BenchmarkError:
    """The error a failed attempt is recorded with: a busy refusal as BENCH_MACHINE_BUSY, so the
    job stays runnable; anything else unchanged."""
    return BenchmarkError(MACHINE_BUSY, str(error)) if is_busy_refusal(error) else error


def window_is_quiet(window: JsonObject) -> bool:
    """One observed ten-second window under the quiet percentage; an unassessable window refuses."""
    if processor_use_complaint(window, QUIET_BUSY_PERCENT) == "cpu_busy_unassessable":
        raise BenchmarkError("BENCH_MEAS_FITNESS", "cpu_busy_unassessable")
    busy, total = window["busy_delta"], window["total_delta"]
    assert type(busy) is int and type(total) is int
    return Fraction(busy * 100, total) < QUIET_BUSY_PERCENT


def wait_for_quiet_host(
    quiet_window: Callable[[], bool], *, clock: Callable[[], float] = time.monotonic
) -> bool:
    """Observe windows until QUIET_WINDOWS in a row are quiet: True; False when the wait limit runs
    out first."""
    deadline = clock() + QUIET_WAIT_LIMIT_SECONDS
    quiet = 0
    while quiet < QUIET_WINDOWS:
        if clock() >= deadline:
            return False
        quiet = quiet + 1 if quiet_window() else 0
    return True


def run_with_busy_retries[Result](
    job_id: str,
    run_once: Callable[[int], Result],
    wait_quiet: Callable[[], bool],
    record: Callable[[JsonObject], None],
) -> Result:
    """Run one job's attempts (numbered from 1) until one is not refused as busy.

    A real failure is raised at once. After BUSY_ATTEMPT_LIMIT busy failures, a wait that ran out
    included, BENCH_MACHINE_BUSY stops the run.
    """
    for attempt in range(1, BUSY_ATTEMPT_LIMIT + 1):
        if attempt > 1 and not wait_quiet():
            record(_failure(job_id, attempt, MACHINE_BUSY, _NO_QUIET_HOST))
            continue
        try:
            return run_once(attempt)
        except BenchmarkError as error:
            if not is_busy_refusal(error):
                raise
            record(_failure(job_id, attempt, error.code, str(error)))
    raise BenchmarkError(
        MACHINE_BUSY,
        f"job {job_id}: the machine was busy at each of its {BUSY_ATTEMPT_LIMIT} attempts; the run"
        " stops here, and the next run on the same state root resumes at this job",
    )


def _failure(job_id: str, attempt: int, code: str, reason: str) -> JsonObject:
    return {
        "attempt": attempt,
        "error_code": code,
        "job_id": job_id,
        "reason": reason,
        "schema": BUSY_RECORD_SCHEMA,
        "utc": datetime.now(UTC).isoformat(),
    }
