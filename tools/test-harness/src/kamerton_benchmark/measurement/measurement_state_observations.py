"""Recovery-before-launch and terminal-after-launch observation joins."""

from pathlib import Path

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    load_json,
    require_array,
    require_integer,
    require_object,
)
from ..machine.measurement_memory_observer import MAXIMUM_COUNTER
from .measurement_state_records import PENDING_MEMORY

SAMPLE_STATE_FIELDS = frozenset(
    {
        "schema",
        "kind",
        "retention_mode",
        "position",
        "step_count",
        "scratch_location",
        "initial_source",
        "scratch_peak_basis",
        "free_space_bytes",
        "free_space_gate",
        "power_source",
        "memory",
        "energy",
        "publication_eligible",
        "status",
        "worker_response",
        "checks",
        "last_training_loss",
        "transient_files",
        "fingerprint_errors",
        "launch_status",
        "cleanup",
        "replay_scope",
    }
)

POINT_STATE_FIELDS = frozenset(
    {
        "schema",
        "kind",
        "retention_mode",
        "recipe",
        "source",
        "initial_state",
        "measurement_parameters",
        "machine_state",
        "recreation",
        "matching_reruns",
        "memory",
        "peak_memory_run",
        "energy_run",
        "point_record_complete",
        "publication_eligible",
    }
)


def verify_observations(sample: Path, record: JsonObject) -> None:
    recovery = load_json(sample / "state-recovery.json", "recovery note", canonical=True)
    expected = {name: value for name, value in record.items() if name in recovery}
    expected["memory"] = PENDING_MEMORY
    expected.update(status="started", recovery="retain_scratch_if_terminal_record_missing")
    if recovery != expected:
        raise BenchmarkError("BENCH_STATE_RECORD", "recovery note differs")
    if record["free_space_gate"] is not False:
        raise BenchmarkError("BENCH_STATE_RECORD", "free-space observation became admission")
    require_integer(record["free_space_bytes"], 0, MAXIMUM_COUNTER, "free space observation")
    power = require_object(record["power_source"], "power source")
    observed = require_object(power["observation"], "mains observation")
    state = (
        "mains"
        if observed["status"] == "online"
        else "battery"
        if observed["status"] == "offline"
        else "unknown"
    )
    if power["state"] != state:
        raise BenchmarkError("BENCH_STATE_RECORD", "power-source classification differs")
    if record["cleanup"] == "eligible_after_record":
        disposition = load_json(
            sample / "state-disposition.json", "state disposition", canonical=True
        )
        if disposition != {"status": "states_removed", "initial_state": "returned_for_next_sample"}:
            raise BenchmarkError("BENCH_STATE_RECORD", "state disposition differs")
    elif record["cleanup"] != "retained_for_recovery":
        raise BenchmarkError("BENCH_STATE_RECORD", "unknown state disposition")


def verify_unprepared_failure(record: JsonObject) -> None:
    """Request absence is failed preparation custody, never completed work."""
    errors = require_array(record["fingerprint_errors"], "preparation errors")
    if (
        record["status"] != "failed"
        or record["launch_status"] != "unknown"
        or record["worker_response"] is not None
        or record["transient_files"] != []
        or errors != []
        or record["cleanup"] != "retained_for_recovery"
        or require_object(record["checks"], "preparation checks")["status"] != "failed"
    ):
        raise BenchmarkError(
            "BENCH_STATE_RECORD", "missing request lacks failed preparation custody"
        )
