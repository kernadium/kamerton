"""Cheap synthetic retention/deadline controls, never device or numerical evidence."""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from forward_session.support import time_budget_parameters
from kamerton_benchmark.adaptive.adaptive_checkpoints import checkpoint_writer
from kamerton_benchmark.adaptive.adaptive_history import (
    IdentityObservation,
    change_identities,
    preflight_history,
    prior_measurements,
    retain_history,
    scope_identity,
)
from kamerton_benchmark.adaptive.adaptive_history_replay import (
    verify_history,
    verify_history_census,
)
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    require_array,
    require_object,
)
from kamerton_benchmark.measurement.measurement_execution import MeasurementContext
from kamerton_benchmark.measurement.measurement_inference_inputs import (
    MAXIMUM_SESSION_FORWARD_COUNT,
)
from kamerton_benchmark.storage.artifacts import file_record
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.supervision.worker import WorkerClient

_CALIBRATION_AND_SCORE_CHECKPOINTS = 4
_CALIBRATION_COUNTS: JsonObject = {
    "session_work_limit": MAXIMUM_SESSION_FORWARD_COUNT,
    "warm_round_work_count": None,
    "measured_work_count": None,
}
_SCORE_COUNTS: JsonObject = {
    "session_work_limit": 212992,
    "warm_round_work_count": 2048,
    "measured_work_count": 4096,
}


def test_should_keep_failed_scored_attempt_when_an_ordinary_engine_crashes(
    tmp_path: Path,
) -> None:
    # Given: synthetic calibration, then an ordinary-error seam on the first fresh score.
    store = FileStore(tmp_path / "state")
    try:
        bundle = store.create_work_directory("job-synthetic", "cell-synthetic")
        context = cast(
            MeasurementContext,
            SimpleNamespace(
                store=store,
                bundle=bundle,
                expected={
                    "result_identity": "a" * 64,
                    "job_id": "job-synthetic",
                    "cell_id": "cell-synthetic",
                },
                attempt_id="attempt-crash",
                adaptive_context=None,
            ),
        )
        identities: JsonObject = dict.fromkeys(("engine", "machine_setup", "plan"), "b" * 64)
        writer = checkpoint_writer(context, "c" * 64, identities, 7)
        # When: calibration checkpoints and score-started are persisted before an ordinary crash.
        for event, counts in (
            ("calibration-0-started", _CALIBRATION_COUNTS),
            ("calibration-0-warmup", _CALIBRATION_COUNTS),
            ("calibration-0-finished", _CALIBRATION_COUNTS),
            ("score-started", _SCORE_COUNTS),
        ):
            writer.write(event, {"counts": counts, "pairs": []})
        history = prior_measurements(store, "c" * 64)
        previous = require_object(history[0], "failed history")
        retain_history(history)
        verify_history(store.root, history, "c" * 64)
        original_root = previous["store_root"]
        previous["store_root"] = str(tmp_path / "unauthenticated-other-store")
        with pytest.raises(BenchmarkError) as redirected:
            verify_history(store.root, history, "c" * 64)
        assert redirected.value.code == "BENCH_ADAPTIVE_HISTORY"
        previous["store_root"] = original_root
        # Then: every failed checkpoint survives and earns no score.
        assert previous["outcome"] == "failed_ordinary_attempt"
        assert previous["scored_set_started"] is True
        assert previous["counts"] == _SCORE_COUNTS
        assert require_object(previous["score_summary"], "summary")["precision"] is None
        assert (
            len(require_array(previous["retained"], "checkpoints"))
            == _CALIBRATION_AND_SCORE_CHECKPOINTS
        )
        work_archive = store.root / "work-retained-for-diagnosis"
        bundle.rename(work_archive)
        assert prior_measurements(store, "c" * 64) == [
            {name: value for name, value in previous.items() if name != "retained"}
        ]
        _repeat_unchanged_attempt(store, identities)
    finally:
        store.close()


def _repeat_unchanged_attempt(store: FileStore, identities: JsonObject) -> None:
    prior_bytes = {path: path.read_bytes() for path in store.attempts_path.rglob("*.json")}
    # When: unchanged inputs begin a new numbered attempt without a change declaration.
    history = preflight_history(time_budget_parameters(), "c" * 64, store, None)
    retain_history(history)
    repeated = cast(
        MeasurementContext,
        SimpleNamespace(
            store=store,
            bundle=store.create_work_directory("job-repeat", "cell-synthetic"),
            expected={
                "result_identity": "d" * 64,
                "job_id": "job-repeat",
                "cell_id": "cell-synthetic",
            },
            attempt_id="attempt-repeat",
            adaptive_context=None,
        ),
    )
    repeated_writer = checkpoint_writer(repeated, "c" * 64, identities, 8)
    repeated_writer.write("score-started", {"counts": _SCORE_COUNTS, "pairs": []})
    assert repeated_writer.predecessor is not None
    # Then: the prior failure stays authenticated and unchanged beside the new score.
    verify_history(store.root, history, "c" * 64)
    verify_history_census(
        {
            "history_store_root": str(store.root.resolve()),
            "scope_sha256": "c" * 64,
            "queue_revision": 8,
            "comparison": None,
            "history_head": repeated_writer.predecessor,
        },
        history,
        "attempt-repeat",
    )
    assert all(path.read_bytes() == payload for path, payload in prior_bytes.items())
    assert {path.name for path in store.attempts_path.glob("adaptive/*/*")} == {
        "attempt-crash",
        "attempt-repeat",
    }


def test_should_launch_no_training_when_worker_ping_consumes_the_remaining_wall_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a deadline already consumed by establishing the worker cleanup handler.
    worker = WorkerClient.__new__(WorkerClient)
    exchanges: list[JsonObject] = []
    monkeypatch.setattr(worker, "ping", dict)
    monkeypatch.setattr(worker, "_exchange", exchanges.append)
    # When: the actual worker deadline check runs after ping and before execute exchange.
    with pytest.raises(BenchmarkError) as caught:
        worker.execute("synthetic-sample", 10, "train", deadline_ns=1)
    # Then: no measured invocation is launched beyond the declared bound.
    assert caught.value.code == "BENCH_ADAPTIVE_WALL_LIMIT" and exchanges == []


@pytest.mark.parametrize(
    "field",
    [
        pytest.param("runtime_inputs", id="runtime-order"),
        pytest.param("build_outputs", id="output-order"),
    ],
)
def test_should_ignore_locator_order_when_the_authenticated_engine_byte_set_is_unchanged(
    field: str,
) -> None:
    # Given: two authenticated engine-input byte identities, not a numerical result.
    references: list[JsonValue] = [
        {"path": "a", "byte_count": 1, "sha256": "a" * 64},
        {"path": "b", "byte_count": 2, "sha256": "b" * 64},
    ]
    binding: JsonObject = {
        "executable_sha256": "c" * 64,
        "runtime_inputs": [],
        "build_outputs": [],
        field: references,
    }
    before = change_identities(time_budget_parameters(), binding, {}, {}, IdentityObservation({}))
    references.reverse()
    # When: only declaration order changes, then one actual input digest changes.
    reordered = change_identities(
        time_budget_parameters(), binding, {}, {}, IdentityObservation({})
    )
    require_object(references[0], "reference")["sha256"] = "d" * 64
    changed = change_identities(time_budget_parameters(), binding, {}, {}, IdentityObservation({}))
    # Then: metadata preserves byte identity independently of declaration order.
    assert reordered == before and changed["engine"] != before["engine"]


@pytest.mark.parametrize(
    "field",
    [
        pytest.param("engine_id", id="engine"),
        pytest.param("backend_id", id="backend"),
        pytest.param("provider_id", id="provider"),
        pytest.param("configuration_id", id="configuration"),
        pytest.param("target_id", id="target"),
        pytest.param("device_id", id="device"),
        pytest.param("master_dtype", id="master-dtype"),
        pytest.param("compute_dtype", id="compute-dtype"),
        pytest.param("accumulation_dtype", id="accumulation-dtype"),
        pytest.param("storage_dtype", id="storage-dtype"),
        pytest.param("materialization_permission", id="materialization"),
    ],
)
def test_should_separate_count_history_when_any_requested_execution_field_changes(
    field: str,
) -> None:
    # Given: the complete requested execution identity and one logical scenario/configuration.
    execution: JsonObject = {
        "engine_id": "fake",
        "backend_id": "fake",
        "provider_id": "fake",
        "configuration_id": "config-a",
        "target_id": "cpu",
        "device_id": "cpu0",
        "master_dtype": "fp32",
        "compute_dtype": "bf16",
        "accumulation_dtype": "fp32",
        "storage_dtype": "bf16",
        "materialization_permission": False,
    }
    profile: JsonObject = dict.fromkeys(
        (
            "scenario_manifest",
            "model_configuration",
            "workload_configuration",
            "optimizer_configuration",
        ),
        "synthetic-scenario",
    )
    original_scope = scope_identity(execution, profile)
    # When: only one requested execution dimension differs, never merely a queue identifier.
    changed = {**execution, field: True if field == "materialization_permission" else "changed"}
    # Then: dtype/mode/configuration histories cannot pool counts.
    assert scope_identity(changed, profile) != original_scope
    assert scope_identity(dict(execution), dict(profile)) == original_scope


def test_should_keep_only_required_predecessor_state_when_every_attempt_remains_durable(
    tmp_path: Path,
) -> None:
    # Given: a score followed by two failed calibrations, linked through create-once receipts.
    store = FileStore(tmp_path / "state")
    try:
        identities: JsonObject = dict.fromkeys(("engine", "machine_setup", "plan"), "b" * 64)
        for revision, event, counts in (
            (1, "score-started", _SCORE_COUNTS),
            (2, "calibration-0-started", _CALIBRATION_COUNTS),
            (3, "calibration-0-started", _CALIBRATION_COUNTS),
        ):
            context = cast(
                MeasurementContext,
                SimpleNamespace(
                    store=store,
                    bundle=store.create_work_directory("job-synthetic", "cell-synthetic"),
                    expected={
                        "result_identity": str(revision),
                        "job_id": "job-synthetic",
                        "cell_id": "cell-synthetic",
                    },
                    attempt_id=str(revision),
                    adaptive_context=None,
                ),
            )
            checkpoint_writer(context, "scope", identities, revision).write(
                event, {"counts": counts, "pairs": []}
            )
        store.create_once_bytes(
            store.result_path("other-job", "other-cell") / "result-other/raw.json",
            b"TEST_ONLY unreadable diagnostic",
        )
        history = prior_measurements(store, "scope")
        metadata: JsonObject = {
            "history_store_root": str(store.root.resolve()),
            "scope_sha256": "scope",
            "queue_revision": 4,
            "comparison": None,
            "history_head": file_record(
                store.root, store.attempts_path / "adaptive/scope/3/calibration-0-started.json"
            ),
        }
        retain_history(history)
        verify_history(store.root, history, "scope")
        verify_history_census(metadata, history, "4")
        # When: an intermediate durable predecessor is missing at its authenticated path.
        predecessor = store.attempts_path / "adaptive/scope/2/calibration-0-started.json"
        predecessor.rename(store.root / "missing-predecessor-diagnosis.json")
        with pytest.raises(BenchmarkError) as caught:
            verify_history_census(metadata, history, "4")
        # Then: at most two small predecessor states suffice, but lost attempts fail closed.
        assert [require_object(value, "history")["result_identity"] for value in history] == [
            "1",
            "3",
        ]
        assert caught.value.code == "BENCH_ADAPTIVE_HISTORY"
    finally:
        store.close()


@pytest.mark.parametrize(
    "component",
    [
        pytest.param("initialization_input", id="initialization"),
        pytest.param("freeze_selection", id="freeze"),
        pytest.param("steps", id="ordered-steps"),
    ],
)
def test_should_bind_workload_bytes_when_complete_execution_scope_is_selected(
    component: str,
) -> None:
    # Given: byte-authenticated workload references at cosmetic repository paths.
    reference: JsonObject = {"path": "first/input", "byte_count": 2, "sha256": "a" * 64}
    profile: JsonObject = {
        "profile_id": "first-name",
        "initialization_input": reference,
        "freeze_selection": reference,
        "steps": [{"input": reference, "target": reference}],
    }
    execution: JsonObject = {"compute_dtype": "bf16"}
    original = scope_identity(execution, profile)
    cosmetic = copy.deepcopy(profile)
    cosmetic["profile_id"] = "second-name"
    require_object(cosmetic["initialization_input"], "initialization")["path"] = "moved/input"
    assert scope_identity(execution, cosmetic) == original
    changed = copy.deepcopy(profile)
    target = (
        require_object(require_array(changed["steps"], "steps")[0], "step")["input"]
        if component == "steps"
        else changed[component]
    )
    require_object(target, "reference")["sha256"] = "b" * 64
    # When: one meaningful initialization/freeze/ordered operand identity differs.
    # Then: history changes scope, unlike path/profile-name-only metadata.
    assert scope_identity(execution, changed) != original


@pytest.mark.parametrize(
    "field",
    [
        pytest.param("environment", id="declared-environment"),
        pytest.param("gpu_device_path", id="device-locator"),
        pytest.param("runtime_inputs", id="runtime-locator"),
    ],
)
def test_should_not_invent_machine_change_when_only_declared_inputs_or_locators_change(
    field: str,
) -> None:
    # Given: no observed machine readings, and the same authenticated executable bytes.
    binding: JsonObject = {
        "executable_sha256": "a" * 64,
        "build_outputs": [],
        "runtime_inputs": [{"path": "first", "byte_count": 2, "sha256": "b" * 64}],
        "environment": {"MODE": "first"},
        "gpu_device_path": "/sys/first",
    }
    before = change_identities(time_budget_parameters(), binding, {}, {}, IdentityObservation({}))
    if field == "runtime_inputs":
        require_object(require_array(binding[field], field)[0], "runtime")["path"] = "moved"
    elif field == "environment":
        binding[field] = {"MODE": "second"}
    else:
        binding[field] = "/sys/second"
    # When: plan declarations alone change, without an observed setup reading.
    after = change_identities(time_budget_parameters(), binding, {}, {}, IdentityObservation({}))
    # Then: neither observed setup nor authenticated engine bytes change with these declarations.
    assert after == before


@pytest.mark.parametrize(
    "field",
    [
        pytest.param("scored_run_budget_seconds", id="scored-run-budget"),
        pytest.param("load_compile_budget_seconds", id="load-compile-budget"),
        pytest.param("evidence_file_limit", id="files"),
        pytest.param("evidence_byte_limit", id="bytes"),
    ],
)
def test_should_witness_plan_change_when_an_actual_declared_bound_differs(field: str) -> None:
    # Given: the same workload and byte-bound engine with a bounded plan.
    parameters = time_budget_parameters()
    binding: JsonObject = {"executable_sha256": "a" * 64, "build_outputs": [], "runtime_inputs": []}
    before = change_identities(parameters, binding, {}, {}, IdentityObservation({}))
    bounds = require_object(parameters["session_time_budget"], "bounds")
    bounds[field] = int(str(bounds[field])) + 1
    # When: a bound's value differs, not merely the name or assertion of change.
    after = change_identities(parameters, binding, {}, {}, IdentityObservation({}))
    # Then: the plan value changes independently of the observed setup and engine bytes.
    assert before["plan"] != after["plan"]
    assert before["engine"] == after["engine"] and before["machine_setup"] == after["machine_setup"]
