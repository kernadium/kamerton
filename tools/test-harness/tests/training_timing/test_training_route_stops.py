"""Planted refusal and schema closure tests for run-scoped training route-stop records."""

from __future__ import annotations

import json
from contextlib import closing
from copy import deepcopy
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    require_array,
    require_object,
    validate_public_document,
)
from kamerton_benchmark.storage.artifacts import file_record
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.training_timing import plan_identity
from kamerton_benchmark.training_timing.training_report import training_report

from training_timing.test_training_runner import (
    EXPECTED_ROUTE_STOP_REASON,
    EXPECTED_STEP_LIMIT_REASON,
    EXPECTED_UNMEASURABLE,
    ORDERED_FOUR_POINTS,
    ROUTE_B,
    four_point_checkout,
    install_fake_executor,
)
from training_timing.training_plan_support import (
    OUTPUT,
    REPOSITORY_ROOT,
    STATE,
    plan_options,
    prepared_index,
    route_points,
)

_STOP_SCHEMA = "kamerton.training-route-stop/v1"
_RUN_SCHEMA = "kamerton.training-route-run/v1"
_STOP_DIR = Path("training-route-stops")
_RUN_ID = "run-00000000000000000001-abcdef012345"


def _stop_filename(plan_id: str, plan_sha256: str) -> str:
    return f"{plan_id}-{plan_sha256[:16]}.json"


def _trigger_entry(
    route_id: str, point_id: str, points_by_id: dict[str, JsonObject], bundle_rel: str
) -> JsonObject:
    return {
        "point_id": point_id,
        "plan_id": plan_identity(route_id, point_id),
        "plan_sha256": str(require_object(points_by_id[point_id]["plan"], "plan")["sha256"]),
        "result_bundle": bundle_rel,
    }


def _write_run_marker(
    store: FileStore,
    index_sha256: str,
    point_bundles: dict[str, JsonValue],
    skipped_point_ids: list[str],
) -> Path:
    run_dir = store.create_directory(_STOP_DIR / _RUN_ID)
    marker = run_dir / f"route-{ROUTE_B}.json"
    if marker.exists():
        marker.unlink()
    skipped_values: list[JsonValue] = list(skipped_point_ids)
    store.create_once_json(
        marker,
        {
            "schema": _RUN_SCHEMA,
            "run_id": _RUN_ID,
            "route_id": ROUTE_B,
            "index_sha256": index_sha256,
            "ended_at_second_step_safety_stop": bool(skipped_point_ids),
            "point_bundles": point_bundles,
            "skipped_point_ids": skipped_values,
        },
    )
    return run_dir


def _assert_tamper_cases_refused(
    root: Path,
    store: FileStore,
    plans_path: Path,
    stop_file: Path,
    cases: tuple[tuple[JsonObject, str], ...],
) -> None:
    for record, pattern in cases:
        store.create_once_json(stop_file, record)
        with pytest.raises(BenchmarkError, match=pattern) as err_tamper:
            training_report(root, store, plans_path)
        assert err_tamper.value.code == "BENCH_TRAINING_REPORT"
        stop_file.unlink()


def _route_stop_tamper_cases(
    base: JsonObject,
    trig0: JsonObject,
    trig1: JsonObject,
    trig2: JsonObject,
    target_id: str,
) -> tuple[tuple[JsonObject, str], ...]:
    return (
        ({**base, "schema": "kamerton.training-route-stop/v99"}, "identity differs"),
        ({**base, "run_id": "run-forged"}, "identity differs"),
        ({**base, "route_id": "other-route"}, "identity differs"),
        ({**base, "point_id": ORDERED_FOUR_POINTS[2]}, "identity differs"),
        ({**base, "plan_id": "forged-plan"}, "identity differs"),
        ({**base, "plan_sha256": "0" * 64}, "identity differs"),
        ({**base, "outcome": "scored"}, "reason/outcome differs"),
        ({**base, "reason": "skipped manually"}, "reason/outcome differs"),
        ({**base, "triggering_stops": [trig0]}, "exactly two"),
        ({**base, "triggering_stops": [trig0, trig0]}, "duplicate route stop trigger"),
        (
            {**base, "triggering_stops": [trig0, {**trig1, "point_id": target_id}]},
            "must precede",
        ),
        (
            {**base, "triggering_stops": [trig0, {**trig1, "plan_id": "wrong"}]},
            "does not match",
        ),
        (
            {**base, "triggering_stops": [trig0, {**trig1, "plan_sha256": "f" * 64}]},
            "does not match",
        ),
        (
            {**base, "triggering_stops": [{**trig0, "result_bundle": "results/forged"}, trig1]},
            "result_bundle differs",
        ),
        ({**base, "triggering_stops": [trig0, trig2]}, "step_safety_limit"),
    )


def _assert_measured_conflict_refused(
    paths: tuple[Path, FileStore, Path],
    pts: dict[str, JsonObject],
    point_bundles: dict[str, JsonValue],
    base: JsonObject,
) -> None:
    root, store, plans_path = paths
    both_id = ORDERED_FOUR_POINTS[2]
    both_plan = plan_identity(ROUTE_B, both_id)
    both_hash = str(require_object(pts[both_id]["plan"], "plan")["sha256"])
    index_sha256 = str(file_record(root, plans_path)["sha256"])
    run_dir = _write_run_marker(store, index_sha256, point_bundles, [both_id])
    both_file = run_dir / _stop_filename(both_plan, both_hash)
    store.create_once_json(
        both_file,
        {**base, "point_id": both_id, "plan_id": both_plan, "plan_sha256": both_hash},
    )
    with pytest.raises(
        BenchmarkError, match="cannot have both a measured report and a route-stop record"
    ) as err_both:
        training_report(root, store, plans_path)
    assert err_both.value.code == "BENCH_TRAINING_REPORT"
    both_file.unlink()
    (run_dir / f"route-{ROUTE_B}.json").unlink()
    run_dir.rmdir()
    (root / STATE / _STOP_DIR).rmdir()


def _assert_symlink_stop_dir_refused(
    tmp_path: Path,
    root: Path,
    store: FileStore,
    plans_path: Path,
) -> None:
    real_alt = tmp_path / "alt-stops"
    real_alt.mkdir()
    (root / STATE / _STOP_DIR).symlink_to(real_alt)
    with pytest.raises(BenchmarkError, match="regular directory") as err_symlink:
        training_report(root, store, plans_path)
    assert err_symlink.value.code == "BENCH_TRAINING_REPORT"
    (root / STATE / _STOP_DIR).unlink()


def test_should_refuse_tampered_route_stop_records_when_building_training_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a prepared 4-point grid with bundles for points 0/1 (stopped) and 2/3 (scored)
    root = four_point_checkout(tmp_path, monkeypatch)
    index = prepared_index(root, plan_options(root, ROUTE_B))
    plans_path = root / OUTPUT / "training-plans.json"
    index_sha256 = str(file_record(root, plans_path)["sha256"])
    pts = {str(point["point_id"]): point for point in route_points(index)[ROUTE_B]}
    outcomes = {
        plan_identity(ROUTE_B, ORDERED_FOUR_POINTS[0]): "step_limit_partial",
        plan_identity(ROUTE_B, ORDERED_FOUR_POINTS[1]): "step_limit_zero",
        plan_identity(ROUTE_B, ORDERED_FOUR_POINTS[2]): "scored",
        plan_identity(ROUTE_B, ORDERED_FOUR_POINTS[3]): "scored",
    }
    run_point = install_fake_executor(monkeypatch, outcomes, [])
    with closing(FileStore(root / STATE)) as store:
        bundles = [
            str(
                require_array(
                    run_point(
                        root, store, root / str(require_object(pts[pt]["plan"], "plan")["path"])
                    )["result_bundles"],
                    "bundles",
                )[0]
            )
            for pt in ORDERED_FOUR_POINTS[:3]
        ]
        target_id = ORDERED_FOUR_POINTS[3]
        target_plan_id = plan_identity(ROUTE_B, target_id)
        target_hash = str(require_object(pts[target_id]["plan"], "plan")["sha256"])
        point_bundles: dict[str, JsonValue] = {
            ORDERED_FOUR_POINTS[0]: bundles[0],
            ORDERED_FOUR_POINTS[1]: bundles[1],
            ORDERED_FOUR_POINTS[2]: bundles[2],
        }
        run_dir = _write_run_marker(store, index_sha256, point_bundles, [target_id])
        stop_file = run_dir / _stop_filename(target_plan_id, target_hash)
        trig0 = _trigger_entry(ROUTE_B, ORDERED_FOUR_POINTS[0], pts, bundles[0])
        trig1 = _trigger_entry(ROUTE_B, ORDERED_FOUR_POINTS[1], pts, bundles[1])
        trig2 = _trigger_entry(ROUTE_B, ORDERED_FOUR_POINTS[2], pts, bundles[2])
        base: JsonObject = {
            "schema": _STOP_SCHEMA,
            "run_id": _RUN_ID,
            "route_id": ROUTE_B,
            "point_id": target_id,
            "plan_id": target_plan_id,
            "plan_sha256": target_hash,
            "outcome": EXPECTED_UNMEASURABLE,
            "reason": EXPECTED_ROUTE_STOP_REASON,
            "triggering_stops": [trig0, trig1],
        }

        # When: verifying identity, outcome, order, hash, bundle, count, and duplicate defects
        tamper_cases = _route_stop_tamper_cases(base, trig0, trig1, trig2, target_id)
        # Then: every planted defect, measured/stop conflict, and symlink fails closed
        _assert_tamper_cases_refused(root, store, plans_path, stop_file, tamper_cases)
        _assert_measured_conflict_refused((root, store, plans_path), pts, point_bundles, base)
        _assert_symlink_stop_dir_refused(tmp_path, root, store, plans_path)


def _valid_run_summary_envelope(root: Path, plans_path: Path) -> JsonObject:
    return {
        "schema": "kamerton.benchmark-command-envelope/v1",
        "command": "run-training-plans",
        "status": "success",
        "data": {
            "kind": "training_run",
            "run_id": _RUN_ID,
            "label": (
                "ordinary train session completed work, development diagnostic, not for publication"
            ),
            "dry_run": False,
            "training_plans": file_record(root, plans_path),
            "routes": [
                {
                    "route_id": ROUTE_B,
                    "ended_at_second_step_safety_stop": False,
                    "step_safety_stop_count": 0,
                    "points": [
                        {
                            "point_id": ORDERED_FOUR_POINTS[0],
                            "plan_id": plan_identity(ROUTE_B, ORDERED_FOUR_POINTS[0]),
                            "status": "completed",
                            "outcome": "scored",
                            "reason": None,
                            "result_bundle": "results/job-1/plan/result-1",
                            "error_code": None,
                        }
                    ],
                }
            ],
            "executed_count": 1,
            "stopped_at_step_limit_count": 0,
            "skipped_after_route_stop_count": 0,
            "failed_count": 0,
        },
        "errors": [],
    }


def test_should_enforce_closed_status_outcome_schemas_when_validating_reports_and_run_summaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a valid training report and a valid trainingRun command envelope
    root = four_point_checkout(tmp_path, monkeypatch)
    prepared_index(root, plan_options(root, ROUTE_B))
    plans_path = root / OUTPUT / "training-plans.json"
    with closing(FileStore(root / STATE)) as store:
        valid_report = training_report(root, store, plans_path)
    target_id = ORDERED_FOUR_POINTS[2]

    # When: mutating training-report outcome/reason parity or trainingRunPoint status/outcome
    bad_missing_outcome = json.loads(canonical_json_bytes(valid_report))
    for row in bad_missing_outcome["rows"]:
        if row["route_id"] == ROUTE_B and row["point_id"] == target_id:
            row["reason"] = EXPECTED_ROUTE_STOP_REASON
    bad_extra_outcome = json.loads(canonical_json_bytes(valid_report))
    for row in bad_extra_outcome["rows"]:
        if row["route_id"] == ROUTE_B and row["point_id"] == target_id:
            row["outcome"] = EXPECTED_UNMEASURABLE

    # Then: both schemas refuse mismatched status/outcome/reason combinations fail-closed
    with pytest.raises(BenchmarkError, match="outcome") as err_missing:
        validate_public_document(
            REPOSITORY_ROOT, "training-report.schema.json", bad_missing_outcome
        )
    assert err_missing.value.code == "BENCH_PUBLIC_SCHEMA"
    with pytest.raises(BenchmarkError, match="expected") as err_extra:
        validate_public_document(REPOSITORY_ROOT, "training-report.schema.json", bad_extra_outcome)
    assert err_extra.value.code == "BENCH_PUBLIC_SCHEMA"

    valid_run_env = _valid_run_summary_envelope(root, plans_path)
    validate_public_document(REPOSITORY_ROOT, "command-envelope.schema.json", valid_run_env)
    mismatched_points: tuple[JsonObject, ...] = (
        {"status": "planned", "outcome": "scored", "reason": None, "result_bundle": None},
        {"status": "completed", "outcome": None, "reason": None, "result_bundle": "results/x"},
        {
            "status": "stopped_at_step_safety_limit",
            "outcome": "scored",
            "reason": EXPECTED_STEP_LIMIT_REASON,
            "result_bundle": "results/x",
        },
        {
            "status": "skipped_after_route_stop",
            "outcome": "scored",
            "reason": EXPECTED_ROUTE_STOP_REASON,
            "result_bundle": None,
        },
        {
            "status": "failed",
            "outcome": "scored",
            "reason": "boom",
            "result_bundle": None,
            "error_code": "BENCH_ENGINE_EXIT",
        },
    )
    for patch in mismatched_points:
        bad_env = deepcopy(valid_run_env)
        pt = require_object(
            require_array(
                require_object(
                    require_array(require_object(bad_env["data"], "d")["routes"], "r")[0], "rt"
                )["points"],
                "p",
            )[0],
            "pt",
        )
        pt.update(patch)
        with pytest.raises(BenchmarkError, match="command-envelope") as err_pt:
            validate_public_document(REPOSITORY_ROOT, "command-envelope.schema.json", bad_env)
        assert err_pt.value.code == "BENCH_PUBLIC_SCHEMA"
