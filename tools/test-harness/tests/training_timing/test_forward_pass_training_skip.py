"""Boundary, replay-tampering, and unavailable-comparison tests for forward-pass training skips."""

from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path

import pytest
from kamerton_benchmark.forward_session.reference_record import CHECK_SCHEMA, check_path
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    require_array,
    require_object,
    sha256_bytes,
    validate_public_document,
)
from kamerton_benchmark.machine.machine_identity import observe_machine_identity
from kamerton_benchmark.route_runner.summary import SUMMARY_SCHEMA
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.training_timing import NOT_ATTEMPTED_AT_THIS_SIZE, plan_identity
from kamerton_benchmark.training_timing.forward_skip import (
    FORWARD_SKIP_ROW_TEXT,
    FORWARD_SKIP_RULE,
    FORWARD_SKIP_SCHEMA,
    UNAVAILABLE_ANSWER_CHECK,
    UNAVAILABLE_POINT_FAILED,
    UNAVAILABLE_POINT_MISSING,
    UNAVAILABLE_RUN_IDENTITY,
    ForwardSkipIdentity,
    canonical_machine_identity,
    forward_skip_filename,
    verify_persisted_forward_skip,
)
from kamerton_benchmark.training_timing.runner import TrainingRunOptions, run_training_plans
from kamerton_benchmark.training_timing.training_report import training_report

from training_timing.test_training_runner import (
    ORDERED_FOUR_POINTS,
    ROUTE_A,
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

_SIX_HUNDRED_S_NS = 600_000_000_000
_OVER_LIMIT_NS = _SIX_HUNDRED_S_NS + 1
_LIMIT_SECONDS = 600
_TWO_POINTS = 2
_RESULT_IDENTITY = "b" * 64
_STUB_SOURCE_COMMIT = "0" * 40
_OTHER_SOURCE_COMMIT = "f" * 40


def _current_cpu_machine() -> JsonObject:
    machine = canonical_machine_identity(observe_machine_identity(None))
    assert machine is not None
    return machine


def _write_forward_bundle(
    bundle_dir: Path,
    *,
    plan_id: str,
    median_ns: str | None,
    check_outcome: str | None,
    identity: tuple[str | None, JsonObject | None, bool] | None = None,
) -> Path:
    source_commit, machine, include_raw = (
        (_STUB_SOURCE_COMMIT, _current_cpu_machine(), True) if identity is None else identity
    )
    bundle_dir.mkdir(parents=True, exist_ok=True)
    speed: JsonObject = (
        {"status": "observed", "median_ns": median_ns}
        if median_ns is not None
        else {"status": "not_measured", "reason": "did not finish within the 90-minute time budget"}
    )
    report: JsonObject = {
        "schema": "kamerton.benchmark-cell-report/v1",
        "plan_id": plan_id,
        "result_identity": _RESULT_IDENTITY,
        "inference_speed": speed,
    }
    if source_commit is not None:
        report["source_checkout"] = {
            "commit": source_commit,
            "commit_matches_bound_source": True,
        }
    if machine is not None:
        report["machine"] = machine
    report_bytes = canonical_json_bytes(report)
    (bundle_dir / "report.json").write_bytes(report_bytes)
    if include_raw:
        raw: JsonObject = {
            "schema": "kamerton.benchmark-cell-raw/v1",
            "binding": {"source_commit": source_commit} if source_commit is not None else {},
        }
        (bundle_dir / "raw.json").write_bytes(canonical_json_bytes(raw))
    if check_outcome is not None:
        check_doc: JsonObject = {
            "schema": CHECK_SCHEMA,
            "outcome": check_outcome,
            "binding": {
                "result_identity": _RESULT_IDENTITY,
                "report_sha256": sha256_bytes(report_bytes),
            },
        }
        check_path(bundle_dir).write_bytes(canonical_json_bytes(check_doc))
    return bundle_dir


def _write_forward_summary(
    root: Path,
    summary_path: Path,
    *,
    workload_profile: str,
    routes: list[JsonValue],
) -> Path:
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary: JsonObject = {
        "schema": SUMMARY_SCHEMA,
        "kind": "run_routes",
        "dry_run": False,
        "device_filter": "all",
        "tuning_fill": "auto",
        "tuning_store": None,
        "workload_profile": workload_profile,
        "selected_count": len(routes),
        "succeeded_count": sum(
            require_object(row, "row")["status"] == "succeeded" for row in routes
        ),
        "failed_count": sum(require_object(row, "row")["status"] != "succeeded" for row in routes),
        "summary_path": summary_path.relative_to(root).as_posix(),
        "output_path": None,
        "publication_eligible": False,
        "routes": routes,
    }
    summary_path.write_bytes(canonical_json_bytes(summary) + b"\n")
    return summary_path


def _route_entry(
    route_id: str,
    *,
    status: str,
    bundle_rel: str | None,
    median_ns: str | None = None,
    check_outcome: str | None = None,
) -> JsonObject:
    entry: JsonObject = {
        "route_id": route_id,
        "plan_id": f"{route_id}-forward-session",
        "status": status,
        "state_directory": f"build/benchmark/fwd/{route_id}",
        "result_bundle": bundle_rel,
        "median_ns": median_ns,
        "error_code": None if status == "succeeded" else "BENCH_ENGINE_EXIT",
        "error_message": None if status == "succeeded" else "forward failed",
    }
    if check_outcome is not None:
        entry["reference_check"] = {"outcome": check_outcome}
    return entry


def _setup_b1_and_b64_forward_summaries(root: Path) -> tuple[str, Path, Path]:
    summaries: list[Path] = []
    b64_rel = "build/benchmark/fwd-b64/results/bundle-b64"
    for tag, batch, median_ns in (
        ("b1", "batch1", str(_SIX_HUNDRED_S_NS)),
        ("b64", "batch64", str(_OVER_LIMIT_NS)),
    ):
        bundle_rel = f"build/benchmark/fwd-{tag}/results/bundle-{tag}"
        _write_forward_bundle(
            root / bundle_rel,
            plan_id=f"{ROUTE_A}-forward-session-diagnostic_network_1_{batch}_existing_2a_streams",
            median_ns=median_ns,
            check_outcome="within_tolerance",
        )
        summaries.append(
            _write_forward_summary(
                root,
                root / f"build/benchmark/fwd-{tag}/routes-summary.json",
                workload_profile=f"benchmarks/profiles/network-1-{batch}.json",
                routes=[
                    _route_entry(
                        ROUTE_A,
                        status="succeeded",
                        bundle_rel=bundle_rel,
                        median_ns=median_ns,
                        check_outcome="within_tolerance",
                    )
                ],
            )
        )
    return b64_rel, summaries[0], summaries[1]


def _assert_b1_forged_skip_refused(
    root: Path, route_pts: dict[str, JsonObject], summary: JsonObject, skip_path: Path
) -> None:
    original_b64_skip = json.loads(skip_path.read_bytes())
    b1_plan = plan_identity(ROUTE_A, ORDERED_FOUR_POINTS[0])
    b1_sha = str(require_object(route_pts[ORDERED_FOUR_POINTS[0]]["plan"], "p")["sha256"])
    b1_forged_skip: JsonObject = {
        "schema": FORWARD_SKIP_SCHEMA,
        "run_id": str(summary["run_id"]),
        "route_id": ROUTE_A,
        "point_id": ORDERED_FOUR_POINTS[0],
        "plan_id": b1_plan,
        "index_sha256": str(original_b64_skip["index_sha256"]),
        "plan_sha256": b1_sha,
        "reason": FORWARD_SKIP_ROW_TEXT,
        "forward_evidence": original_b64_skip["forward_evidence"],
    }
    with pytest.raises(BenchmarkError, match="differs from hashed training plan condition"):
        verify_persisted_forward_skip(
            root,
            b1_forged_skip,
            expected_identity=ForwardSkipIdentity(
                run_id=str(summary["run_id"]),
                route_id=ROUTE_A,
                point_id=ORDERED_FOUR_POINTS[0],
                plan_id=b1_plan,
                index_sha256=str(original_b64_skip["index_sha256"]),
                plan_sha256=b1_sha,
            ),
            expected_condition=route_pts[ORDERED_FOUR_POINTS[0]]["forward_pass_condition"],
        )


def test_should_enforce_600s_forward_skip_boundary_when_running_training_plans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a checkout with batch 1 (exactly 600 s, answer-checked) and batch 64 (600 s + 1 ns).
    root = four_point_checkout(tmp_path, monkeypatch)
    index = prepared_index(root, plan_options(root, ROUTE_A))
    route_pts = {str(pt["point_id"]): pt for pt in route_points(index)[ROUTE_A]}
    for point_id in ORDERED_FOUR_POINTS:
        cond = require_object(route_pts[point_id]["forward_pass_condition"], "cond")
        assert cond["rule"] == FORWARD_SKIP_RULE
        assert cond["forward_pass_limit_seconds"] == _LIMIT_SECONDS
        assert cond["require_forward_answer_check"] is True
        assert cond["matching_route_id"] == ROUTE_A

    b64_rel, sum_b1, sum_b64 = _setup_b1_and_b64_forward_summaries(root)
    launched: list[str] = []
    outcomes = {plan_identity(ROUTE_A, pt): "scored" for pt in ORDERED_FOUR_POINTS}
    install_fake_executor(monkeypatch, outcomes, launched)
    plans_path = root / OUTPUT / "training-plans.json"
    # When: running training plans with the batch 1 and batch 64 forward summaries.
    with closing(FileStore(root / STATE)) as store:
        summary = run_training_plans(
            root,
            store,
            plans_path,
            TrainingRunOptions(
                routes=(ROUTE_A,),
                retry_when_busy=False,
                dry_run=False,
                output_path=None,
                forward_summaries=(sum_b1, sum_b64),
            ),
        )
        report_doc = training_report(root, store, plans_path)

    # Then: batch 1 runs, batch 64 skips with evidence, and forged or tampered records fail.
    assert launched == [
        plan_identity(ROUTE_A, ORDERED_FOUR_POINTS[0]),
        plan_identity(ROUTE_A, ORDERED_FOUR_POINTS[1]),
    ]
    assert summary["executed_count"] == _TWO_POINTS
    assert summary["not_attempted_at_this_size_count"] == _TWO_POINTS
    assert summary["stopped_at_step_limit_count"] == 0
    validate_public_document(
        REPOSITORY_ROOT,
        "command-envelope.schema.json",
        {
            "schema": "kamerton.benchmark-command-envelope/v1",
            "command": "run-training-plans",
            "status": "success",
            "errors": [],
            "data": summary,
        },
    )
    report_rows = {
        str(require_object(row, "row")["point_id"]): require_object(row, "row")
        for row in require_array(report_doc["rows"], "rows")
        if require_object(row, "row")["route_id"] == ROUTE_A
    }
    for skipped_id in ORDERED_FOUR_POINTS[2:]:
        row = report_rows[skipped_id]
        assert row["status"] == NOT_ATTEMPTED_AT_THIS_SIZE
        assert row["reason"] == FORWARD_SKIP_ROW_TEXT
        ev = require_object(row["forward_evidence"], "forward_evidence")
        assert ev["forward_pass_median_ns"] == str(_OVER_LIMIT_NS)
        assert ev["answer_check_outcome"] == "within_tolerance"
        assert ev["forward_result_bundle"] == b64_rel
    for ran_id in ORDERED_FOUR_POINTS[:2]:
        row = report_rows[ran_id]
        assert row["status"] == "measured"
        assert require_object(row["forward_comparison"], "fc")["status"] == "within_limit"

    skip_plan = plan_identity(ROUTE_A, ORDERED_FOUR_POINTS[2])
    skip_sha = str(require_object(route_pts[ORDERED_FOUR_POINTS[2]]["plan"], "p")["sha256"])
    skip_path = (
        root
        / STATE
        / "training-route-stops"
        / str(summary["run_id"])
        / forward_skip_filename(skip_plan, skip_sha)
    )
    _assert_skip_summary_tampering_refused(root, plans_path, skip_path, (sum_b1, sum_b64))
    _assert_skip_bundle_tampering_refused(root, plans_path, b64_rel)
    _assert_b1_forged_skip_refused(root, route_pts, summary, skip_path)


def _expect_skip_replay_error(
    root: Path, plans_path: Path, skip_path: Path, mutated: JsonObject, match: str
) -> None:
    original_bytes = skip_path.read_bytes()
    skip_path.write_bytes(canonical_json_bytes(mutated))
    try:
        with closing(FileStore(root / STATE)) as store, pytest.raises(BenchmarkError, match=match):
            training_report(root, store, plans_path)
    finally:
        skip_path.write_bytes(original_bytes)


def _assert_skip_summary_tampering_refused(
    root: Path, plans_path: Path, skip_path: Path, summaries: tuple[Path, Path]
) -> None:
    sum_b1, sum_b64 = summaries
    original_skip = json.loads(skip_path.read_bytes())

    bad_sha = json.loads(json.dumps(original_skip))
    bad_sha["forward_evidence"]["forward_report_sha256"] = "0" * 64
    _expect_skip_replay_error(root, plans_path, skip_path, bad_sha, "digest differs")

    missing_summary = json.loads(json.dumps(original_skip))
    missing_summary["forward_evidence"]["forward_summary"] = {
        "path": "nonexistent-summary.json",
        "byte_count": 1,
        "sha256": "0" * 64,
    }
    _expect_skip_replay_error(
        root, plans_path, skip_path, missing_summary, "referenced summary is missing"
    )

    b1_bytes = sum_b1.read_bytes()
    swapped_summary = json.loads(json.dumps(original_skip))
    swapped_summary["forward_evidence"]["forward_summary"] = {
        "path": sum_b1.relative_to(root).as_posix(),
        "byte_count": len(b1_bytes),
        "sha256": sha256_bytes(b1_bytes),
    }
    _expect_skip_replay_error(
        root,
        plans_path,
        skip_path,
        swapped_summary,
        "workload_profile differs from training target",
    )

    original_sum_bytes = sum_b64.read_bytes()
    sum_b64.write_bytes(original_sum_bytes + b" ")
    with (
        closing(FileStore(root / STATE)) as store,
        pytest.raises(BenchmarkError, match="referenced summary is invalid"),
    ):
        training_report(root, store, plans_path)
    sum_b64.write_bytes(original_sum_bytes)

    for mutated_mode in ("null", "omitted"):
        mutated_sum = json.loads(original_sum_bytes)
        if mutated_mode == "null":
            mutated_sum["routes"][0]["median_ns"] = None
        else:
            mutated_sum["routes"][0].pop("median_ns", None)
        mutated_bytes = canonical_json_bytes(mutated_sum) + b"\n"
        sum_b64.write_bytes(mutated_bytes)
        mutated_skip = json.loads(json.dumps(original_skip))
        mutated_skip["forward_evidence"]["forward_summary"] = {
            "path": sum_b64.relative_to(root).as_posix(),
            "byte_count": len(mutated_bytes),
            "sha256": sha256_bytes(mutated_bytes),
        }
        _expect_skip_replay_error(
            root,
            plans_path,
            skip_path,
            mutated_skip,
            "referenced summary median_ns differs from evidence",
        )
    sum_b64.write_bytes(original_sum_bytes)


def _assert_skip_bundle_tampering_refused(root: Path, plans_path: Path, b64_rel: str) -> None:
    raw_file = root / b64_rel / "raw.json"
    original_raw = raw_file.read_bytes()
    bad_raw = json.loads(original_raw)
    bad_raw["binding"]["source_commit"] = _OTHER_SOURCE_COMMIT
    raw_file.write_bytes(canonical_json_bytes(bad_raw))
    with (
        closing(FileStore(root / STATE)) as store,
        pytest.raises(BenchmarkError, match="source commit or machine identity differs"),
    ):
        training_report(root, store, plans_path)
    raw_file.write_bytes(original_raw)

    check_file = check_path(root / b64_rel)
    bad_check = json.loads(check_file.read_bytes())
    bad_check["outcome"] = "outside_tolerance"
    check_file.write_bytes(canonical_json_bytes(bad_check))
    with (
        closing(FileStore(root / STATE)) as store,
        pytest.raises(BenchmarkError, match="passing answer check"),
    ):
        training_report(root, store, plans_path)


def _build_unavailable_forward_routes(root: Path, b64_rel: str, mode: str) -> list[JsonValue]:
    if mode == "missing":
        return []
    if mode == "failed":
        return [_route_entry(ROUTE_A, status="failed", bundle_rel=None)]
    check_outcome = (
        None
        if mode == "no_check"
        else "outside_tolerance"
        if mode == "outside_tolerance"
        else "within_tolerance"
    )
    identity_map: dict[str, tuple[str | None, JsonObject | None, bool]] = {
        "other_commit": (_OTHER_SOURCE_COMMIT, _current_cpu_machine(), True),
        "other_machine": (
            _STUB_SOURCE_COMMIT,
            {**_current_cpu_machine(), "cpu_model_names": ["Other Benchmark CPU"]},
            True,
        ),
        "missing_identity": (None, None, False),
    }
    _write_forward_bundle(
        root / b64_rel,
        plan_id=f"{ROUTE_A}-forward-session-diagnostic_network_1_batch64_existing_2a_streams",
        median_ns=str(_OVER_LIMIT_NS),
        check_outcome=check_outcome,
        identity=identity_map.get(mode),
    )
    summary_median: str | None = (
        "1" if mode == "median_mismatch" else None if mode == "median_null" else str(_OVER_LIMIT_NS)
    )
    entry = _route_entry(
        ROUTE_A,
        status="succeeded",
        bundle_rel=b64_rel,
        median_ns=summary_median,
        check_outcome=check_outcome,
    )
    if mode == "median_omitted":
        entry.pop("median_ns", None)
    return [entry]


@pytest.mark.parametrize(
    ("case_id", "mode", "expected_code"),
    [
        ("missing-route", "missing", UNAVAILABLE_POINT_MISSING),
        ("failed-forward", "failed", UNAVAILABLE_POINT_FAILED),
        ("unchecked-forward-over-600s", "no_check", UNAVAILABLE_ANSWER_CHECK),
        ("wrong-answer-forward-over-600s", "outside_tolerance", UNAVAILABLE_ANSWER_CHECK),
        ("other-commit-over-600s", "other_commit", UNAVAILABLE_RUN_IDENTITY),
        ("other-machine-over-600s", "other_machine", UNAVAILABLE_RUN_IDENTITY),
        ("missing-raw-identity-over-600s", "missing_identity", UNAVAILABLE_RUN_IDENTITY),
        ("summary-median-disagrees-with-report", "median_mismatch", UNAVAILABLE_POINT_FAILED),
        ("summary-median-null", "median_null", UNAVAILABLE_POINT_FAILED),
        ("summary-median-omitted", "median_omitted", UNAVAILABLE_POINT_FAILED),
    ],
    ids=["missing", "failed", "no-chk", "wrong", "commit", "host", "no-id", "diff", "null", "omit"],
)
def test_should_attempt_training_with_unavailable_comparison_when_forward_is_unusable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case_id: str,
    mode: str,
    expected_code: str,
) -> None:
    # Given: a checkout with an unavailable, unchecked, mismatched, or missing forward summary.
    _ = case_id
    root = four_point_checkout(tmp_path, monkeypatch)
    prepared_index(root, plan_options(root, ROUTE_A))
    b64_rel = "build/benchmark/fwd-b64/results/bundle-b64"
    routes = _build_unavailable_forward_routes(root, b64_rel, mode)
    sum_b64 = _write_forward_summary(
        root,
        root / "build/benchmark/fwd-b64/routes-summary.json",
        workload_profile="benchmarks/profiles/network-1-batch64.json",
        routes=routes,
    )
    launched: list[str] = []
    outcomes = {plan_identity(ROUTE_A, pt): "scored" for pt in ORDERED_FOUR_POINTS}
    install_fake_executor(monkeypatch, outcomes, launched)
    plans_path = root / OUTPUT / "training-plans.json"
    # When: running training plans and generating the training report.
    with closing(FileStore(root / STATE)) as store:
        summary = run_training_plans(
            root,
            store,
            plans_path,
            TrainingRunOptions(
                routes=(ROUTE_A,),
                retry_when_busy=False,
                dry_run=False,
                output_path=None,
                forward_summaries=(sum_b64,),
            ),
        )
        report_doc = training_report(root, store, plans_path)
    # Then: all four points run and record the unavailable comparison code without too-slow text.
    assert len(launched) == len(ORDERED_FOUR_POINTS)
    assert "not_attempted_at_this_size_count" not in summary
    assert "too slow" not in (json.dumps(report_doc) + json.dumps(summary)).casefold()
    matched_rows = [
        require_object(item, "row")
        for item in require_array(report_doc["rows"], "rows")
        if require_object(item, "row")["route_id"] == ROUTE_A
        and require_object(item, "row")["point_id"] in ORDERED_FOUR_POINTS[2:]
    ]
    assert {str(row["point_id"]) for row in matched_rows} == set(ORDERED_FOUR_POINTS[2:])
    for row in matched_rows:
        comp = require_object(row["forward_comparison"], "forward_comparison")
        assert row["status"] == "measured" and comp["status"] == "unavailable"
        assert comp["reason_code"] == expected_code
