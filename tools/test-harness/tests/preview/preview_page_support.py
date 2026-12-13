"""Report shapes and a small repository/state root for the preview results page tests.

The report dictionaries keep only the fields the page reads, copied from real retained reports
(job ids name their source runs); the stopped-set report follows the labels the current
forward-session report code writes, because no retained run has produced one yet.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from kamerton_benchmark.jsonio import JsonObject, JsonValue, canonical_json_bytes, sha256_bytes
from kamerton_benchmark.storage.queue_control import QUEUE_SCHEMA, queue_attempt_id
from kamerton_benchmark.storage.store import ATTEMPT_SCHEMA

SOURCE_ROOT = Path(__file__).resolve().parents[4]
# Run starts are one hour apart from this fixed UTC instant, in queue order.
FIRST_RUN_UNIX_MS = 1_794_700_000_000
RUN_SPACING_MS = 3_600_000
NETWORK_1 = "diagnostic_network_1_batch1_existing_2a_streams"
_RULE: JsonObject = {
    "maximum_ratio": "0.10",
    "metric": "observed_range_over_median",
    "positive_estimates_required": True,
}
_JULIA_CPU_ESTIMATES = [
    "7635066.37109375",
    "7673999.828125",
    "7652942.0390625",
    "7692686.671875",
    "7696018.80078125",
]


def _report(job_id: str, reason: str, speed: JsonObject, **fields: JsonValue) -> JsonObject:
    report: JsonObject = {
        "job_id": job_id,
        "reason": reason,
        "inference_speed": speed,
        "precision": None,
        "interval_estimates_ns_per_forward": [],
        "measurement_parameters": {"sampling": {"interval_count": 8}},
        "forward_session": {"outcome": "scored", "limit_reason": None},
        "warm_not_stable_sessions": 0,
        "warm_slowdown_sessions": [],
        "repeatability": {"status": "matched"},
        "route_identity": {"source_commit": None, "source_tree": "2" * 40},
    }
    report.update(fields)
    return report


def _precision(range_over_median: str, *, satisfied: bool) -> JsonObject:
    return {
        "range_over_median": range_over_median,
        "rule": dict(_RULE),
        "satisfies_precision_rule": satisfied,
        "all_estimates_positive": True,
    }


# Measured: job-06a4a8f000fb9b150dfb4e4b, .NET optimized CPU, network 1.
COMPLETE = _report(
    "job-06a4a8f000fb9b150dfb4e4b",
    "inference_numerics_not_verified",
    {"median_ns": "2608418.6806640625", "status": "observed"},
    precision=_precision("0.02309555045014403555383264867", satisfied=True),
)
# Observed report shape with spread above the precision rule.
SPREAD_ONLY = _report(
    "job-0a6264d0464caca2e59f3e0c",
    "inference_numerics_not_verified; precision_not_satisfied; "
    "range_over_median_0.1848074254972333815842999159_above_maximum_ratio_0.10",
    {"median_ns": "18099281.203125", "status": "observed"},
    precision=_precision("0.1848074254972333815842999159", satisfied=False),
)
_HIDDEN_SPEED: JsonObject = {
    "reason": "precision_or_fitness_or_complete_set_not_satisfied",
    "status": "not_measured",
}
# Stopped-set report shape whose inference speed is reported as not_measured.
HIDDEN_STOPPED = _report(
    "job-b935334663725cfb1aba187e",
    "inference_numerics_not_verified; precision_not_satisfied; scored_outside_plan_limits",
    _HIDDEN_SPEED,
    interval_estimates_ns_per_forward=list(_JULIA_CPU_ESTIMATES),
    forward_session={"outcome": "scored_outside_plan_limits", "limit_reason": "retained_evidence"},
    warm_not_stable_sessions=1,
    warm_slowdown_sessions=[{"ordinal": 4, "stage": "score"}],
)
# Over-spread report shape whose inference speed is reported as not_measured.
HIDDEN_SPREAD = _report(
    "job-f6961a5d4f88de13d5f70dd1",
    "inference_numerics_not_verified; precision_not_satisfied",
    _HIDDEN_SPEED,
    precision=_precision("0.1387187608570249202757984328", satisfied=False),
)
# Stopped-set report shape using the five interval estimates above with an observed median.
STOPPED_SET = _report(
    "job-b935334663725cfb1aba187e",
    "inference_numerics_not_verified; precision_not_satisfied; scored_outside_plan_limits; "
    "limit_retained_evidence; measured_intervals_5_of_8; "
    "range_over_median_0.007942719709754358888979728179",
    {"median_ns": "7673999.828125", "status": "observed"},
    interval_estimates_ns_per_forward=list(_JULIA_CPU_ESTIMATES),
    forward_session={"outcome": "scored_outside_plan_limits", "limit_reason": "retained_evidence"},
)
THREADS: JsonObject = {
    "status": "observed",
    "median_threads_used": "7.981",
    "cpu_set": {"cpus": "16-31", "cpu_count": 16},
}
_DEVICE = "/sys/devices/pci0000:00/0000:00:08.1/0000:c3:00.0"


def _sysfs(name: str, value: str | None) -> JsonObject:
    status = "unassessable" if value is None else "observed"
    return {"status": status, "value": value, "source": f"{_DEVICE}/{name}"}


# Machine identity fixture shape matching observe_machine_identity output.
RUN_IDENTITY: JsonObject = {
    "machine": {
        "schema": "kamerton.machine-identity/v1",
        "cpu_model_names": ["AMD RYZEN AI MAX+ PRO 395 w/ Radeon 8060S"],
        "logical_cpu_count": 32,
        "physical_core_count": 16,
        "thread_siblings": [f"{core * 2}-{core * 2 + 1}" for core in range(16)],
        "gpu": {
            "device_path": _DEVICE,
            "identity_files": {
                name: _sysfs(name, value)
                for name, value in (
                    ("product_name", None),
                    ("vendor", "0x1002"),
                    ("device", "0x1586"),
                    ("subsystem_vendor", "0x103c"),
                    ("subsystem_device", "0x8d01"),
                    ("revision", "0xd1"),
                )
            },
        },
    },
    "engine_cpu_set": {
        "cpus": "16-31",
        "cpu_count": 16,
        "physical_core_count": 8,
        "basis": "bound_execution_settings_child_affinity",
    },
    "source_checkout": {
        "commit": "1" * 40,
        "commit_matches_bound_source": True,
    },
}


def write_json(path: Path, document: JsonObject) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_json_bytes(document))


def write_route(
    root: Path, plan_id: str, engine_id: str, backend_id: str, target: str = "cpu"
) -> None:
    write_json(
        root / f"benchmarks/plans/{plan_id}.json",
        {
            "plan_id": plan_id,
            "requested_execution": {
                "engine_id": engine_id,
                "backend_id": backend_id,
                "target_id": target,
                "compute_dtype": "bf16",
            },
        },
    )


def create_preview_repository(tmp_path: Path) -> Path:
    """A repository with the real names, profiles and envelope schema and one CPU route."""
    root = tmp_path / "repository"
    (root / ".git").mkdir(parents=True)
    shutil.copytree(SOURCE_ROOT / "benchmarks/schemas", root / "benchmarks/schemas")
    shutil.copytree(SOURCE_ROOT / "benchmarks/profiles", root / "benchmarks/profiles")
    shutil.copy2(SOURCE_ROOT / "benchmarks/route-names.json", root / "benchmarks/route-names.json")
    write_route(root, "rust-burn-cpu-forward-session", "rust_burn", "burn_flex")
    return root


def record_jobs(
    state: Path,
    jobs: list[tuple[str, str, str, JsonObject | None]],
    *,
    error_code: str = "BENCH_ENGINE_EXIT",
) -> None:
    """Write a valid queue with one run per job: (job id, plan id, terminal status, report)."""
    queue_jobs: list[JsonValue] = []
    requests: list[JsonValue] = []
    for job_id, plan_id, status, report in jobs:
        queue_jobs.append(_queue_job(job_id, plan_id))
        run: JsonObject = {
            "actor": "tester",
            "client_request_id": f"run-{job_id}",
            "job_id": job_id,
            "requested_at_unix_ms": FIRST_RUN_UNIX_MS + len(requests) * RUN_SPACING_MS,
            "resulting_revision": len(requests) + 1,
        }
        run["command_sha256"] = sha256_bytes(
            canonical_json_bytes(
                {
                    "actor": "tester",
                    "client_request_id": run["client_request_id"],
                    "job_id": job_id,
                    "operation": "run",
                    "retry_abandoned": False,
                }
            )
        )
        requests.append(run)
        attempt = queue_attempt_id(run)
        write_json(
            state / f"attempts/{attempt}.json",
            {
                "attempt_id": attempt,
                "error_code": error_code if status == "failed" else None,
                "job_id": job_id,
                "schema": ATTEMPT_SCHEMA,
                "status": status,
                "superseded_attempt_ids": [],
            },
        )
        if report is not None:
            bundle = state / f"results/{job_id}/{plan_id}/result-{sha256_bytes(job_id.encode())}"
            write_json(bundle / "report.json", {**report, "job_id": job_id, "plan_id": plan_id})
    write_json(
        state / "queue-state.json",
        {
            "jobs": queue_jobs,
            "paused": False,
            "queue_id": "queue-preview-test",
            "requests": requests,
            "revision": len(requests),
            "schema": QUEUE_SCHEMA,
        },
    )


def _queue_job(job_id: str, plan_id: str) -> JsonObject:
    return {
        "added_request_id": f"add-{job_id}",
        "cancel_requested": False,
        "cells": [
            {
                "attempt_id": None,
                "cell_id": plan_id,
                "state": "queued",
                "superseded_attempt_ids": [],
            }
        ],
        "decision_digests": {"MEAS-001": "0" * 64, "SCEN-001": "0" * 64},
        "job_id": job_id,
        "plan_id": plan_id,
        "plan_path": f"build/benchmark/plans/{plan_id}/plan.json",
        "plan_sha256": "0" * 64,
        "removed": False,
        "run_mode": "development",
    }
