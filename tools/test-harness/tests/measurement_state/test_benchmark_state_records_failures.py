"""A records-only bundle refuses mutation, and a failed attempt keeps its record."""

from __future__ import annotations

import copy
import shutil
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from benchmark_adaptive_worker_support import (
    create_initial_states,
)
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.machine.measurement_memory import memory_path
from kamerton_benchmark.measurement import measurement_state_records
from kamerton_benchmark.measurement.measurement_execution import MeasurementContext
from kamerton_benchmark.measurement.measurement_state_replay import (
    verify_sample_record,
)
from kamerton_benchmark.ordinary.ordinary_train import INITIAL_ROLES
from kamerton_benchmark.results.report import derived_sample_id
from kamerton_benchmark.storage.store import FileStore

from measurement_state.state_records_support import bind_records_runtime, records_bundle

__all__ = ["records_bundle"]

_FAILED_DURATION = 123
_SAMPLE_SCOPE: JsonObject = dict.fromkeys(
    (
        "binding_sha256",
        "cell_id",
        "job_id",
        "plan_sha256",
        "requested_execution_sha256",
        "result_identity",
    ),
    "TEST_ONLY",
)


@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param("memory", id="memory"),
        pytest.param("input", id="input"),
        pytest.param("output", id="output"),
        pytest.param("loss", id="loss"),
        pytest.param("power", id="power"),
        pytest.param("free_space_gate", id="free-space-not-gate"),
    ],
)
def test_should_reject_records_only_mutation_when_raw_states_are_unavailable(
    records_bundle: Path, tmp_path: Path, mutation: str
) -> None:
    # Given: authentic retained joins from one synthetic sample, copied without changing inputs.

    sample = next((records_bundle / "samples").iterdir())
    destination = tmp_path / "samples" / sample.name
    shutil.copytree(sample, destination)
    copied_memory = memory_path(tmp_path, destination)
    copied_memory.parent.mkdir()
    shutil.copyfile(memory_path(records_bundle, sample), copied_memory)
    record_path = destination / "state-record.json"
    record = copy.deepcopy(load_json(record_path, "record"))
    request = load_json(destination / "request.json", "request")
    profile = load_json(records_bundle / "profile.json", "profile")
    initial = load_json(records_bundle / "preparation/outputs/report.json", "initial")
    if mutation == "memory":
        record["memory"] = {"status": "not_measured", "reason": "sensor_unavailable"}
    elif mutation in {"input", "output"}:
        part = "/inputs/" if mutation == "input" else "/outputs/"
        row = next(
            require_object(value, "file")
            for value in require_array(record["transient_files"], "files")
            if part in str(require_object(value, "file")["path"])
        )
        row["sha256"] = "0" * 64
    elif mutation == "loss":
        record["last_training_loss"] = {"status": "observed", "value": "999"}
    elif mutation == "power":
        require_object(record["power_source"], "power")["state"] = "battery"
    else:
        record["free_space_gate"] = True
    if mutation in {"power", "free_space_gate"}:
        recovery_path = destination / "state-recovery.json"
        recovery = load_json(recovery_path, "recovery")
        recovery["power_source" if mutation == "power" else "free_space_gate"] = record[
            "power_source" if mutation == "power" else "free_space_gate"
        ]
        recovery_path.write_bytes(canonical_json_bytes(recovery))
    record_path.write_bytes(canonical_json_bytes(record))
    # When: the records verifier reaches the changed join directly, without a stale manifest.
    with pytest.raises(BenchmarkError) as caught:
        verify_sample_record(tmp_path, destination, request, initial, profile)
    # Then: a digest record is not treated as unconstrained or as retained raw-state evidence.
    assert caught.value.code == (
        "BENCH_MEMORY_RECORD" if mutation == "memory" else "BENCH_STATE_RECORD"
    )
    expected = {
        "memory": "memory sidecar identity or readings differ",
        "input": "recorded input fingerprint differs",
        "output": "recorded output fingerprint differs",
        "loss": "recorded last loss differs",
        "power": "power-source classification differs",
        "free_space_gate": "free-space observation became admission",
    }
    assert expected[mutation] in str(caught.value)


@pytest.mark.parametrize(
    "outcome",
    [
        pytest.param("failed", id="failed"),
        pytest.param("interrupted", id="joined-timeout"),
        pytest.param("cancelled", id="joined-cancellation"),
        pytest.param("unjoined", id="consumer-remains"),
        pytest.param("malformed", id="failed-report-malformed"),
        pytest.param("controller", id="controller-interrupted"),
    ],
)
def test_should_record_failed_attempt_when_existing_checks_or_execution_are_interrupted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    # Given: disposable owned initial states, with no real engine, clock or GPU work.
    bind_records_runtime(monkeypatch)
    monkeypatch.setattr(shutil, "disk_usage", lambda _path: SimpleNamespace(free=0))
    with closing(FileStore(tmp_path / "state")) as store:
        bundle = store.create_directory(Path("work/fixture"))
        initial = create_initial_states(store, bundle)
        context = cast(
            MeasurementContext,
            SimpleNamespace(store=store, bundle=bundle, cell=SimpleNamespace(operation="train")),
        )
        scope = dict(_SAMPLE_SCOPE)
        position: JsonObject = {"arm": "calibration-0-A", "ordinal": 0, "pair_index": 0}
        sample = bundle / "samples" / derived_sample_id(scope, position)

        def fail(binding: dict[str, str]) -> JsonObject:
            inputs: list[JsonValue] = []
            for role, value in zip(INITIAL_ROLES, initial, strict=True):
                source = bundle / "preparation" / str(require_object(value, "initial")["path"])
                inode = source.stat().st_ino
                inputs.append(
                    measurement_state_records.lease_initial_state(
                        store, bundle, sample, role, require_object(value, "initial")
                    )
                )
                assert (sample / "inputs" / role).stat().st_ino == inode
            request: JsonObject = {"inputs": inputs, "expected_outputs": []}
            store.create_once_json(sample / "request.json", request)
            binding["sha256"] = sha256_bytes(canonical_json_bytes(request))
            store.create_once_bytes(
                sample / "outputs/TEST_ONLY_undeclared", b"not a declared state"
            )
            if outcome == "controller":
                raise KeyboardInterrupt("TEST_ONLY controller interruption")
            response: JsonObject = {
                "status": {"interrupted": "timed_out", "cancelled": "cancelled"}.get(
                    outcome, "failed"
                ),
                "descendant_cleanup_status": "linux_subreaper_procfs_cleanup_failed"
                if outcome == "unjoined"
                else "linux_subreaper_procfs_no_survivor_observed",
                "duration_ns": _FAILED_DURATION,
                "exit_code": 1,
            }
            store.create_once_json(sample / "worker-response.json", response)
            if outcome == "malformed":
                store.create_once_bytes(
                    sample / "outputs/report.json", b"TEST_ONLY malformed report"
                )
            raise BenchmarkError(
                "TEST_ONLY_ENGINE_FAILED", "TEST_ONLY failed or bounded invocation"
            )

        # When: a failure happens after states were leased but before sample success.
        with pytest.raises(KeyboardInterrupt if outcome == "controller" else BenchmarkError):
            measurement_state_records.run_recorded_sample(context, scope, position, 1, fail)
        # Then: the terminal disposition retains every attempt and protects any live consumer.
        _require_failed_sample_disposition(sample, position, outcome)


def _require_failed_sample_disposition(sample: Path, position: JsonObject, outcome: str) -> None:
    record = load_json(sample / "state-record.json", "terminal record")
    response = record["worker_response"]
    # Then: every attempt survives, and live consumers prevent cleanup.
    assert record["status"] == (
        "interrupted" if outcome in {"controller", "interrupted", "cancelled"} else "failed"
    )
    assert record["position"] == position and record["checks"] != {
        "status": "passed",
        "reason": None,
    }
    assert record["free_space_bytes"] == 0 and record["free_space_gate"] is False
    assert record["last_training_loss"] == {
        "status": "not_measured",
        "reason": "engine_report_not_available",
    }
    if outcome != "controller":
        assert require_object(response, "response")["duration_ns"] == _FAILED_DURATION
    retained = outcome in {"controller", "unjoined"}
    assert bool(list((sample / "inputs").iterdir())) is retained
    assert record["cleanup"] == ("retained_for_recovery" if retained else "eligible_after_record")
    assert (sample / "state-disposition.json").exists() is not retained
    assert (sample / "outputs/TEST_ONLY_undeclared").is_file()
