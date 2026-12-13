"""Real-collector replay and export tests for later-start crashes under MEAS-001."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path

import pytest
from benchmark_adaptive_worker_support import run_queued_job, stub_build
from benchmark_measurement_support import (
    create_measurement_repository,
    reference,
    synthetic_fitness,
)
from benchmark_source_support import committed_synthetic_source_identity
from benchmark_support import run_git
from benchmark_train_support import create_training_repository
from forward_session.session_repo_support import ForwardTimingFixture, forward_session_repository
from kamerton_benchmark.fair_comparison.timing_extractor import extract_training_step_times
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
)
from kamerton_benchmark.machine import measurement_cpu, measurement_fitness
from kamerton_benchmark.measurement import measurement_routes
from kamerton_benchmark.models import load_plan
from kamerton_benchmark.publication.assessment import assess_result_bundle
from kamerton_benchmark.publication.public_rows.bundle_measurements import (
    BundleMeasurementProjection,
    project_forward_measurements,
    project_training_measurements,
)
from kamerton_benchmark.publication.public_rows.checks import check_preview_eligibility
from kamerton_benchmark.publication.public_rows.export import (
    PublicResultValues,
    public_result_row,
)
from kamerton_benchmark.publication.public_rows.measurement_validation import (
    LABEL_PARTIAL,
    PARTIAL_ESTIMATE_NOTE,
)
from kamerton_benchmark.publication.public_rows.output_check import (
    forward_output_check,
    training_output_check,
)
from kamerton_benchmark.results.point_retries import RETRY_TRIGGER_CRASH, classify_retry_trigger
from kamerton_benchmark.results.verify import verify_result_bundle
from kamerton_benchmark.runtime import runtime_identity
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.time_budget import time_budget_shared
from kamerton_benchmark.time_budget.later_start_stop import (
    LATER_START_CRASHED_REASON,
    build_later_start_stop_record,
)
from kamerton_benchmark.train_session.replay import verify_train_session_metadata
from supervision.test_benchmark_processor_use import producer_windows

from train_session import test_train_session_end_to_end as train_e2e

_ROOT = Path(__file__).resolve().parents[5]
_KAMERTON_VERSION = (_ROOT / "VERSION").read_text(encoding="ascii").strip()
_EXPECTED_PARTIAL_INTERVALS = 3
_PLANNED_INTERVALS = 9
_DUMMY_SCOPE: JsonObject = {
    "binding_sha256": "0" * 64,
    "cell_id": "cell",
    "job_id": "job-1",
    "plan_sha256": "1" * 64,
    "requested_execution_sha256": "2" * 64,
    "result_identity": "r",
}


def _patch_fake_engine_to_sigkill_on_flag(
    root: Path, flag_file: Path, *, cyclic_train: bool = False
) -> Path:
    executable = (
        root
        / "build/dotnet/bin/Kamerton.Educational.Runner/Release/net11.0"
        / "kamerton-engine-dotnet_educational"
    )
    source = executable.read_text(encoding="utf-8")
    if cyclic_train:
        source = train_e2e._timed_cyclic_engine_source(source, step_delay_s=0.005)
    target = '                completed += cmd["work_count"]'
    if target not in source:
        target = '            completed += cmd["work_count"]'
    assert target in source
    indent = target[: len(target) - len(target.lstrip())]
    hook = (
        f"{indent}import pathlib as _crash_pl, signal as _crash_sig\n"
        f"{indent}if _crash_pl.Path({str(flag_file)!r}).exists():\n"
        f"{indent}    os.kill(os.getpid(), _crash_sig.SIGKILL)\n"
        f"{target}"
    )
    executable.write_text(source.replace(target, hook, 1), encoding="utf-8")
    executable.chmod(0o755)
    return executable


def _rehash_plan_executable(root: Path, plan_path: Path, executable: Path) -> None:
    plan = load_json(plan_path, "fake plan")
    cell = require_object(require_array(plan["cells"], "cells")[0], "cell")
    route = require_object(cell["route_binding"], "route")
    outputs = require_array(route["build_outputs"], "build_outputs")
    for idx, value in enumerate(outputs):
        row = require_object(value, "output")
        if root / str(row["path"]) == executable:
            outputs[idx] = reference(root, str(row["path"]))
    plan_path.write_bytes(canonical_json_bytes(plan))


def _install_sigkill_trigger_on_score_ordinal(
    monkeypatch: pytest.MonkeyPatch, flag_file: Path, target_ordinal: int
) -> None:
    original = time_budget_shared.run_observed_session

    def trigger_on_ordinal(
        observer: time_budget_shared.SessionObserver,
        request: time_budget_shared.ObservedSessionRequest,
    ) -> JsonObject:
        if request.stage == "score" and request.ordinal == target_ordinal:
            flag_file.write_text("crash", encoding="utf-8")
        else:
            flag_file.unlink(missing_ok=True)
        try:
            return original(observer, request)
        finally:
            flag_file.unlink(missing_ok=True)

    monkeypatch.setattr(time_budget_shared, "run_observed_session", trigger_on_ordinal)


def test_should_raise_on_first_scored_start_and_keep_partial_on_second_when_training_crashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a real training collector where N > 1 so finish_reference also has a timed pass.
    original = time_budget_shared.run_observed_session
    failing_ordinal = [0]

    def crash_on_selected_start(
        observer: time_budget_shared.SessionObserver,
        request: time_budget_shared.ObservedSessionRequest,
    ) -> JsonObject:
        if request.stage == "score" and request.ordinal == failing_ordinal[0]:
            raise BenchmarkError("BENCH_ENGINE_EXIT", "killed by a signal", exit_status=-9)
        return original(observer, request)

    def build_with_scope(
        bundle: Path,
        scope: JsonObject,
        *,
        ordinal: int,
        reason: str,
        error_code: str,
    ) -> JsonObject:
        return build_later_start_stop_record(
            bundle,
            {**scope, **_DUMMY_SCOPE},
            ordinal=ordinal,
            reason=reason,
            error_code=error_code,
        )

    monkeypatch.setattr(time_budget_shared, "build_later_start_stop_record", build_with_scope)
    monkeypatch.setattr(time_budget_shared, "run_observed_session", crash_on_selected_start)

    # When: scored start 0 crashes (despite finish_reference) vs scored start 1 crashes.
    start0_dir = tmp_path / "start0"
    start0_dir.mkdir()
    failing_ordinal[0] = 0
    with pytest.raises(BenchmarkError) as start0_error:
        train_e2e._run_collector_point(start0_dir, step_delay_s=0.005)
    start1_dir = tmp_path / "start1"
    start1_dir.mkdir()
    failing_ordinal[0] = 1
    bundle, raw = train_e2e._run_collector_point(start1_dir, step_delay_s=0.005)
    metadata = require_object(raw["train_session"], "train_session")
    stop = require_object(metadata["later_start_stop"], "later_start_stop")

    # Then: start 0 raises BENCH_ENGINE_EXIT for retry, while start 1 replays as a partial point.
    assert start0_error.value.code == "BENCH_ENGINE_EXIT"
    assert metadata["finish_reference"] is not None
    assert metadata["outcome"] == "scored_outside_plan_limits"
    assert metadata["limit_reason"] == LATER_START_CRASHED_REASON
    assert len(require_array(metadata["intervals"], "intervals")) == 1
    assert stop["ordinal"] == 1
    verify_train_session_metadata(bundle, raw)


def _run_verified_later_start_crash_job(
    monkeypatch: pytest.MonkeyPatch,
    root: Path,
    plan: Path,
    flag_file: Path,
    request_id: str,
) -> tuple[Path, JsonObject, JsonObject]:
    monkeypatch.setattr(runtime_identity, "source_identity", committed_synthetic_source_identity)
    monkeypatch.setattr(measurement_routes, "_registered_build", stub_build)
    monkeypatch.setattr(measurement_fitness, "observe_fitness", synthetic_fitness)
    monkeypatch.setattr(
        measurement_cpu, "_observe_window", lambda _proc_root: dict(producer_windows([1])[0])
    )
    _install_sigkill_trigger_on_score_ordinal(monkeypatch, flag_file, target_ordinal=1)
    with closing(FileStore(root / "build/benchmark")) as store:
        store.add_job(load_plan(root, plan), expected_revision=0, client_request_id=request_id)
        run_result = run_queued_job(root, store)
    bundle = (
        root / "build/benchmark" / str(require_array(run_result["result_bundles"], "bundles")[0])
    )
    verify_result_bundle(bundle)
    raw = load_json(bundle / "raw.json", "raw", canonical=True, document_kind="raw")
    report = load_json(bundle / "report.json", "report", canonical=True, document_kind="report")
    return bundle, raw, report


def _export_partial_preview_row(
    projected: BundleMeasurementProjection,
    *,
    operation: str,
    profile_id: str,
    unit: str,
    output_check: JsonObject,
) -> JsonObject:
    return public_result_row(
        PublicResultValues(
            kamerton_version=_KAMERTON_VERSION,
            profile_id=profile_id,
            route_plan_id="dotnet-educational-forward-session",
            operation=operation,
            unit=unit,
            median=projected.median,
            spread_range_over_median=projected.spread_range_over_median,
            repeat_count=projected.repeat_count,
            not_run_reason=projected.not_run_reason,
            outcome=projected.outcome,
            check_note=projected.check_note,
            labels=projected.labels,
            output_check=output_check,
            minimum=projected.minimum,
            maximum=projected.maximum,
            start_medians=projected.start_medians,
            load_to_ready_ns=projected.load_to_ready_ns,
            load_to_ready_stage=projected.load_to_ready_stage,
        ),
        root=_ROOT,
    )


def _assert_partial_later_start_crash(
    metadata: JsonObject, report: JsonObject, exported: JsonObject
) -> None:
    assert metadata["outcome"] == "scored_outside_plan_limits"
    assert metadata["limit_reason"] == LATER_START_CRASHED_REASON
    assert require_object(metadata["later_start_stop"], "stop")["ordinal"] == 1
    assert classify_retry_trigger(report) == RETRY_TRIGGER_CRASH
    assert exported["outcome"] == "preview"
    measurements = require_object(exported["measurements"], "measurements")
    assert LABEL_PARTIAL in require_array(measurements["labels"], "labels")
    assert measurements["check_note"] == {
        "code": PARTIAL_ESTIMATE_NOTE,
        "completed_intervals": _EXPECTED_PARTIAL_INTERVALS,
        "planned_intervals": _PLANNED_INTERVALS,
        "stop_limit": LATER_START_CRASHED_REASON,
    }


def test_should_replay_and_export_partial_row_when_forward_collector_crashes_on_later_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a real supervised forward repository whose engine dies by SIGKILL on scored start 1.
    flag_file = tmp_path / "crash-forward.flag"
    fake = forward_session_repository(
        tmp_path / "forward-crash",
        timing=ForwardTimingFixture(
            budget_overrides={
                "scored_run_budget_seconds": 60,
                "warm_time_cap_seconds": 10,
                "point_wall_time_limit_seconds": 120,
            }
        ),
    )
    executable = _patch_fake_engine_to_sigkill_on_flag(fake.root, flag_file)
    _rehash_plan_executable(fake.root, fake.plan, executable)
    run_git(fake.root, "add", ".")
    run_git(fake.root, "commit", "--quiet", "-m", "TEST_ONLY patch fake forward engine for SIGKILL")

    # When: running the real queued forward job, verifying the bundle, and exporting a public row.
    bundle, raw, report = _run_verified_later_start_crash_job(
        monkeypatch, fake.root, fake.plan, flag_file, "fwd-later-crash"
    )
    assessment = assess_result_bundle(bundle, fake.root)
    eligibility = check_preview_eligibility(assessment, raw, report, "forward")
    exported = _export_partial_preview_row(
        project_forward_measurements(report, eligibility),
        operation="forward",
        profile_id="diagnostic_network_2_batch1_existing_2a_streams",
        unit="ns/forward",
        output_check=forward_output_check(
            outcome="not_checked",
            reason_code="no_reference_check_recorded",
            tolerance_status=None,
        ),
    )

    # Then: full bundle replay passes, retry sees crash, and exported row is partial (3 of 9).
    _assert_partial_later_start_crash(
        require_object(raw["forward_session"], "forward_session"), report, exported
    )


def test_should_replay_and_export_partial_row_when_training_collector_crashes_on_later_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a real supervised training repository whose engine dies by SIGKILL on scored start 1.
    flag_file = tmp_path / "crash-train.flag"
    train_dir = tmp_path / "train-crash"
    train_dir.mkdir()
    base_fake = create_training_repository(train_dir)
    _patch_fake_engine_to_sigkill_on_flag(base_fake.root, flag_file, cyclic_train=True)
    fake = create_measurement_repository(train_dir, kind="benchmark", fake=base_fake)

    # When: running the real queued training job, verifying the bundle, and exporting a public row.
    bundle, raw, report = _run_verified_later_start_crash_job(
        monkeypatch, fake.root, fake.plan, flag_file, "train-later-crash"
    )
    assessment = assess_result_bundle(bundle, fake.root)
    eligibility = check_preview_eligibility(
        assessment, raw, report, "ordinary_train_session_completed_work_v1"
    )
    exported = _export_partial_preview_row(
        project_training_measurements(
            report, eligibility, extract_step_times=extract_training_step_times
        ),
        operation="ordinary_train_session_completed_work_v1",
        profile_id="network_2_batch16384_adamw32",
        unit="ns/training-step",
        output_check=training_output_check(),
    )

    # Then: full bundle replay passes, retry sees crash, and exported row is partial (3 of 9).
    _assert_partial_later_start_crash(
        require_object(raw["train_session"], "train_session"), report, exported
    )
