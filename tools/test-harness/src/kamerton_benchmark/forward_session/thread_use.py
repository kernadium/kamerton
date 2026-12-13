"""Threads used: engine CPU time over the 10-second measured RUN divided by that RUN's elapsed
time; and, from the same /proc/<pid>/stat reads, the engine's page faults per pass.

An added observation beside the measured speed; no timing, stability, precision or fitness rule
reads it. On graphics-card routes it is the engine's host-thread use only.
"""

from __future__ import annotations

from decimal import ROUND_HALF_EVEN, Decimal
from itertools import groupby
from statistics import median

from ..jsonio import JsonObject, JsonValue, require_array, require_integer, require_object
from ..measurement.measurement_inference_inputs import MAXIMUM_SESSION_FORWARD_COUNT
from ..statistics import decimal_text

BASIS = (
    "user_plus_system_cpu_time_of_engine_root_all_threads_and_its_live_descendants_"
    "read_from_procfs_before_RUN_and_after_completed_ACK_divided_by_measured_RUN_elapsed_ns"
)
SCOPE = "host_threads_only_device_execution_time_not_counted"
# derived: one thousandth of a thread equals one 10 ms clock tick over the plan's 10-second
# measured interval (0.001 threads); a coarser step would hide the recorded resolution.
_THREADS_STEP = Decimal("0.001")
_LARGEST = (1 << 63) - 1
# Contract: shared protocol safety bound (2_147_483_647) for forward and training sessions.
_SESSION_WORK_SAFETY_BOUND = MAXIMUM_SESSION_FORWARD_COUNT


def _threads(cpu_time_ns: int, elapsed_ns: int) -> Decimal:
    return Decimal(cpu_time_ns) / Decimal(elapsed_ns)


def _rounded(value: Decimal) -> str:
    return decimal_text(value.quantize(_THREADS_STEP, rounding=ROUND_HALF_EVEN))


def _engine_cpus(affinity: JsonValue) -> list[JsonValue] | None:
    """The engine's kernel-observed CPU set after exec, when that observation is consistent."""
    if not isinstance(affinity, dict) or affinity.get("status") != "observed":
        return None
    if affinity.get("consistent") is not True:
        return None
    return require_array(affinity["cpus"], "engine CPU set")


def _measured_work_limit(record: JsonObject) -> int:
    """Declared session work limit when present, else the shared protocol safety bound."""
    raw_limit = record.get("session_work_limit")
    if raw_limit is None:
        return _SESSION_WORK_SAFETY_BOUND
    return require_integer(raw_limit, 1, _SESSION_WORK_SAFETY_BOUND, "measured RUN work limit")


def interval_thread_use(
    exchanges: list[JsonValue], record: JsonObject, affinity: JsonValue
) -> JsonObject | None:
    """The measured RUN's thread use, or None when CPU observations are absent."""
    runs = require_array(record["runs"], "session runs")
    measured = [
        index for index, run in enumerate(runs) if require_object(run, "run")["phase"] == "measured"
    ]
    if not measured:
        return None
    exchange = require_object(exchanges[2 + measured[0]], "measured RUN")
    if "engine_cpu_time" not in exchange:
        return None
    cpu = require_object(exchange["engine_cpu_time"], "engine CPU time")
    elapsed = require_integer(exchange["duration_ns"], 1, _LARGEST, "measured RUN elapsed")
    result: JsonObject = {
        "status": cpu["status"],
        "elapsed_ns": elapsed,
        "source": cpu["source"],
        "resolution_ns": cpu["resolution_ns"],
        "engine_cpus": _engine_cpus(affinity),
    }
    if cpu["status"] != "observed":
        return {**result, "reason": cpu["reason"]}
    used = require_integer(cpu["cpu_time_ns"], 0, _LARGEST, "engine CPU time")
    observed: JsonObject = {
        **result,
        "cpu_time_ns": used,
        "process_count": cpu["process_count"],
        "threads_used": _rounded(_threads(used, elapsed)),
    }
    if "minor_page_faults" not in cpu:
        return observed  # page fault counters omitted
    passes = require_integer(
        require_object(runs[measured[0]], "run")["work_count"],
        1,
        _measured_work_limit(record),
        "measured RUN passes",
    )
    return {**observed, "page_faults_per_pass": _faults_per_pass(cpu, passes)}


def _faults_per_pass(cpu: JsonObject, passes: int) -> JsonObject:
    """Minor and major page faults of the engine tree over the measured RUN, per forward pass."""
    return {
        kind: _rounded(
            Decimal(require_integer(cpu[f"{kind}_page_faults"], 0, _LARGEST, f"{kind} faults"))
            / Decimal(passes)
        )
        for kind in ("minor", "major")
    }


def cpu_list_text(cpus: list[int]) -> str:
    """Linux cpulist form, as in /sys/devices/system/cpu/online: '16-31' or '0-2,5'."""
    ranges: list[str] = []
    for _offset, run in groupby(enumerate(cpus), key=lambda item: item[1] - item[0]):
        members = [cpu for _index, cpu in run]
        ranges.append(f"{members[0]}-{members[-1]}" if len(members) > 1 else str(members[0]))
    return ",".join(ranges)


def _cpu_set(records: list[JsonObject]) -> JsonObject | None:
    """One CPU set shared by every interval; None when any is unobserved or they differ."""
    sets = {
        None
        if record["engine_cpus"] is None
        else tuple(require_array(record["engine_cpus"], "CPUs"))
        for record in records
    }
    if len(sets) != 1 or None in sets:
        return None
    cpus = [int(str(cpu)) for cpu in sets.pop() or ()]
    return {"cpus": cpu_list_text(cpus), "cpu_count": len(cpus)}


def report_thread_use(samples: list[JsonObject]) -> JsonObject | None:
    """Median over the measured intervals, each interval's value, the basis and the CPU set.

    Absent when no interval carries an observation.
    """
    records = [
        require_object(sample["engine_thread_use"], "interval thread use")
        for sample in samples
        if sample.get("engine_thread_use") is not None
    ]
    if not records:
        return None
    observed = [record for record in records if record["status"] == "observed"]
    complete = len(observed) == len(records) == len(samples)
    median_threads = (
        _rounded(
            median(
                [
                    _threads(int(str(record["cpu_time_ns"])), int(str(record["elapsed_ns"])))
                    for record in observed
                ]
            )
        )
        if complete
        else None
    )
    return {
        "status": "observed" if complete else "unavailable",
        "median_threads_used": median_threads,
        "interval_threads_used": [record.get("threads_used") for record in records],
        "intervals": list(records),
        "basis": BASIS,
        "scope": SCOPE,
        "source": records[0]["source"],
        "resolution_ns": records[0]["resolution_ns"],
        "cpu_set": _cpu_set(records),
        **({} if complete else {"reason": "an_interval_lacks_its_engine_cpu_observation"}),
    }
