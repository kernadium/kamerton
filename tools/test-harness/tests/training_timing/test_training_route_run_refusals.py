"""Planted refusal tests for route-run records, directory guards, and same-run bundle custody."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
)
from kamerton_benchmark.preview.preview_results import Cell
from kamerton_benchmark.storage.artifacts import file_record
from kamerton_benchmark.storage.queue_control import control_queue
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.training_timing import plan_identity
from kamerton_benchmark.training_timing.route_stops import (
    ROUTE_RUN_SCHEMA,
    ROUTE_STOP_DIRECTORY,
    ROUTE_STOP_SCHEMA,
    ROUTE_STOPPED_REASON,
    UNMEASURABLE_OUTCOME,
    _verify_trigger_bundle,
    route_run_filename,
    route_stop_filename,
)
from kamerton_benchmark.training_timing.runner import TrainingRunOptions, run_training_plans
from kamerton_benchmark.training_timing.training_report import training_report

from training_timing.test_training_runner import (
    ORDERED_FOUR_POINTS,
    ROUTE_A,
    ROUTE_B,
    four_point_checkout,
    install_fake_executor,
)
from training_timing.training_plan_support import (
    OUTPUT,
    STATE,
    plan_options,
    prepared_index,
    route_points,
)

_RUN_ID = "run-00000000000000000002-abcdef012345"


def _clear_path(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)


def _setup_two_stop_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[
    Path,
    Path,
    str,
    dict[str, JsonObject],
    list[str],
    list[str],
    Callable[[Path, FileStore, Path], JsonObject],
]:
    root = four_point_checkout(tmp_path, monkeypatch)
    index = prepared_index(root, plan_options(root, ROUTE_B))
    plans_path = root / OUTPUT / "training-plans.json"
    index_sha256 = str(file_record(root, plans_path)["sha256"])
    pts = {str(point["point_id"]): point for point in route_points(index)[ROUTE_B]}
    outcomes = {
        plan_identity(ROUTE_B, ORDERED_FOUR_POINTS[0]): "step_limit_partial",
        plan_identity(ROUTE_B, ORDERED_FOUR_POINTS[1]): "step_limit_zero",
    }
    run_point = install_fake_executor(monkeypatch, outcomes, [])
    bundles: list[str] = []
    job_ids: list[str] = []
    with closing(FileStore(root / STATE)) as store:
        for pt in ORDERED_FOUR_POINTS[:2]:
            plan_path = root / str(require_object(pts[pt]["plan"], "plan")["path"])
            attempt = run_point(root, store, plan_path)
            bundles.append(str(require_array(attempt["result_bundles"], "bundles")[0]))
            job_ids.append(str(attempt["job_id"]))
    return root, plans_path, index_sha256, pts, bundles, job_ids, run_point


def _base_run_and_stop(
    index_sha256: str, pts: dict[str, JsonObject], bundles: list[str]
) -> tuple[JsonObject, JsonObject, str]:
    target_id = ORDERED_FOUR_POINTS[2]
    target_plan = plan_identity(ROUTE_B, target_id)
    target_hash = str(require_object(pts[target_id]["plan"], "plan")["sha256"])
    triggers: list[JsonValue] = [
        {
            "point_id": ORDERED_FOUR_POINTS[idx],
            "plan_id": plan_identity(ROUTE_B, ORDERED_FOUR_POINTS[idx]),
            "plan_sha256": str(
                require_object(pts[ORDERED_FOUR_POINTS[idx]]["plan"], "plan")["sha256"]
            ),
            "result_bundle": bundles[idx],
        }
        for idx in (0, 1)
    ]
    run_record: JsonObject = {
        "schema": ROUTE_RUN_SCHEMA,
        "run_id": _RUN_ID,
        "route_id": ROUTE_B,
        "index_sha256": index_sha256,
        "ended_at_second_step_safety_stop": True,
        "point_bundles": {
            ORDERED_FOUR_POINTS[0]: bundles[0],
            ORDERED_FOUR_POINTS[1]: bundles[1],
        },
        "skipped_point_ids": [target_id],
    }
    stop_record: JsonObject = {
        "schema": ROUTE_STOP_SCHEMA,
        "run_id": _RUN_ID,
        "route_id": ROUTE_B,
        "point_id": target_id,
        "plan_id": target_plan,
        "plan_sha256": target_hash,
        "outcome": UNMEASURABLE_OUTCOME,
        "reason": ROUTE_STOPPED_REASON,
        "triggering_stops": triggers,
    }
    return run_record, stop_record, route_stop_filename(target_plan, target_hash)


def test_should_refuse_invalid_route_ids_and_trigger_bundles_when_paths_escape(
    tmp_path: Path,
) -> None:
    # Given: invalid route identifiers and synthetic cells with missing or escaping bundle paths
    outside = tmp_path / "outside/result-1"
    outside.mkdir(parents=True)
    store_root = tmp_path / "state"
    store_root.mkdir()

    # When: validating route_run_filename and _verify_trigger_bundle
    # Then: every invalid route identifier and unverified/escaping trigger bundle refuses
    for bad_route in ("", "a/b", "a\\b", "a..b"):
        with pytest.raises(BenchmarkError, match="invalid route identifier") as err_id:
            route_run_filename(bad_route)
        assert err_id.value.code == "BENCH_TRAINING_REPORT"

    with pytest.raises(BenchmarkError, match="lacks a verified result bundle") as err_none:
        _verify_trigger_bundle(
            Cell({}, None, None, None, bundle=None), "p0", "results/x", store_root
        )
    assert err_none.value.code == "BENCH_TRAINING_REPORT"

    with pytest.raises(BenchmarkError, match="bundle escapes the store") as err_esc:
        _verify_trigger_bundle(
            Cell({}, None, None, None, bundle=outside), "p0", "results/x", store_root
        )
    assert err_esc.value.code == "BENCH_TRAINING_REPORT"


def _assert_non_regular_and_stray_entries_refused(
    tmp_path: Path,
    paths: tuple[Path, FileStore, Path],
    files: tuple[Path, Path],
    base_stop: JsonObject,
) -> None:
    root, store, plans_path = paths
    run_file, stop_file = files
    decoy = tmp_path / "decoy.json"
    decoy.write_bytes(canonical_json_bytes(base_stop))
    for target_path, expected_pattern in (
        (stop_file, "must be a regular file"),
        (run_file, "training route run record must be a regular file"),
    ):
        saved = target_path.read_bytes()
        target_path.unlink()
        target_path.symlink_to(decoy)
        with pytest.raises(BenchmarkError, match=expected_pattern) as err_sym:
            training_report(root, store, plans_path)
        assert err_sym.value.code == "BENCH_TRAINING_REPORT"
        target_path.unlink()
        target_path.mkdir()
        with pytest.raises(BenchmarkError, match=expected_pattern) as err_dir:
            training_report(root, store, plans_path)
        assert err_dir.value.code == "BENCH_TRAINING_REPORT"
        target_path.rmdir()
        target_path.write_bytes(saved)

    stop_root = root / STATE / ROUTE_STOP_DIRECTORY
    stray_file = stop_root / "stray.txt"
    stray_file.write_text("stray", encoding="utf-8")
    with pytest.raises(BenchmarkError, match="only run directories") as err_stray:
        training_report(root, store, plans_path)
    assert err_stray.value.code == "BENCH_TRAINING_REPORT"
    stray_file.unlink()

    alt_dir = tmp_path / "linked-run"
    alt_dir.mkdir()
    stray_link = stop_root / "run-99999999999999999999-linked"
    stray_link.symlink_to(alt_dir)
    with pytest.raises(BenchmarkError, match="only run directories") as err_link_dir:
        training_report(root, store, plans_path)
    assert err_link_dir.value.code == "BENCH_TRAINING_REPORT"
    stray_link.unlink()


def test_should_refuse_planted_route_run_and_directory_defects_when_loading_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a valid two-stop run directory on disk
    root, plans_path, index_sha256, pts, bundles, _job_ids, _run_point = _setup_two_stop_state(
        tmp_path, monkeypatch
    )
    base_run, base_stop, stop_name = _base_run_and_stop(index_sha256, pts, bundles)
    with closing(FileStore(root / STATE)) as store:
        run_dir = store.create_directory(ROUTE_STOP_DIRECTORY / _RUN_ID)
        run_file = run_dir / route_run_filename(ROUTE_B)
        stop_file = run_dir / stop_name
        run_file.write_bytes(canonical_json_bytes(base_run))
        stop_file.write_bytes(canonical_json_bytes(base_stop))
        assert training_report(root, store, plans_path)["schema"] == "kamerton.training-report/v1"

        # When: planting every route-run record, directory, symlink, and stop-set mismatch defect
        # Then: each single defect fails closed with BENCH_TRAINING_REPORT
        run_record_cases: tuple[tuple[JsonObject, str], ...] = (
            (
                {**base_run, "schema": "kamerton.training-route-run/v99"},
                "route run identity differs",
            ),
            ({**base_run, "run_id": "run-other"}, "route run identity differs"),
            ({**base_run, "route_id": "other-route"}, "route run identity differs"),
            ({**base_run, "ended_at_second_step_safety_stop": 1}, "ended flag must be bool"),
            (
                {**base_run, "skipped_point_ids": [ORDERED_FOUR_POINTS[2], ORDERED_FOUR_POINTS[2]]},
                "duplicate skipped point",
            ),
            (
                {**base_run, "ended_at_second_step_safety_stop": False},
                "without ending at 2nd stop",
            ),
            ({**base_run, "skipped_point_ids": ["unadmitted_point"]}, "skipped unadmitted point"),
            (
                {**base_run, "point_bundles": {ORDERED_FOUR_POINTS[0]: bundles[0]}},
                "ended at 2nd stop with only 1 stop cells",
            ),
            (
                {
                    **base_run,
                    "ended_at_second_step_safety_stop": False,
                    "skipped_point_ids": [],
                    "point_bundles": {ORDERED_FOUR_POINTS[0]: bundles[0]},
                },
                "do not match its run record",
            ),
        )
        for mutated_run, pattern in run_record_cases:
            run_file.write_bytes(canonical_json_bytes(mutated_run))
            with pytest.raises(BenchmarkError, match=pattern) as err:
                training_report(root, store, plans_path)
            assert err.value.code == "BENCH_TRAINING_REPORT"
        run_file.write_bytes(canonical_json_bytes(base_run))

        # And: missing stop file or extra stop file for the route refuses
        stop_file.unlink()
        with pytest.raises(BenchmarkError, match="do not match its run record") as err_missing:
            training_report(root, store, plans_path)
        assert err_missing.value.code == "BENCH_TRAINING_REPORT"
        stop_file.write_bytes(canonical_json_bytes(base_stop))
        extra_stop = run_dir / f"{ROUTE_B}-training-extra.json"
        extra_stop.write_bytes(b"{}")
        with pytest.raises(BenchmarkError, match="do not match its run record") as err_extra:
            training_report(root, store, plans_path)
        assert err_extra.value.code == "BENCH_TRAINING_REPORT"
        extra_stop.unlink()

        # And: symlinked/directory stop or run files and stray entries in stop root refuse
        _assert_non_regular_and_stray_entries_refused(
            tmp_path, (root, store, plans_path), (run_file, stop_file), base_stop
        )


def _assert_bundle_filesystem_and_removal_refused(
    tmp_path: Path,
    paths: tuple[Path, FileStore, Path],
    bundle_path: Path,
    job_id: str,
) -> None:
    root, store, plans_path = paths
    report_path = bundle_path / "report.json"
    saved_report = report_path.read_bytes()
    tampered_report = {**load_json(report_path, "report", canonical=True), "job_id": "job-other"}
    report_path.write_bytes(canonical_json_bytes(tampered_report))
    with pytest.raises(BenchmarkError, match="different job or plan") as err_rep:
        training_report(root, store, plans_path)
    assert err_rep.value.code == "BENCH_TRAINING_REPORT"

    ext_report = tmp_path / "ext-report.json"
    ext_report.write_bytes(saved_report)
    report_path.unlink()
    report_path.symlink_to(ext_report)
    with pytest.raises(BenchmarkError, match=r"lacks a regular report\.json") as err_rep_link:
        training_report(root, store, plans_path)
    assert err_rep_link.value.code == "BENCH_TRAINING_REPORT"
    report_path.unlink()
    report_path.write_bytes(saved_report)

    ext_bundle = tmp_path / "ext-bundle"
    shutil.copytree(bundle_path, ext_bundle)
    _clear_path(bundle_path)
    with pytest.raises(BenchmarkError, match="is missing") as err_missing_dir:
        training_report(root, store, plans_path)
    assert err_missing_dir.value.code == "BENCH_TRAINING_REPORT"
    bundle_path.symlink_to(ext_bundle)
    with pytest.raises(BenchmarkError, match="must not traverse a symlink") as err_b_link:
        training_report(root, store, plans_path)
    assert err_b_link.value.code == "BENCH_TRAINING_REPORT"
    bundle_path.unlink()
    shutil.copytree(ext_bundle, bundle_path)

    rev = int(str(store.load_queue()["revision"]))
    control_queue(store, "remove", job_id, rev, "remove-j0")
    with pytest.raises(BenchmarkError, match="no non-removed succeeded job") as err_removed:
        training_report(root, store, plans_path)
    assert err_removed.value.code == "BENCH_TRAINING_REPORT"


def test_should_refuse_planted_point_bundle_custody_defects_when_loading_run_cells(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a valid two-stop run directory plus a newer clean point-0 run so collect_cells passes
    root, plans_path, index_sha256, pts, bundles, job_ids, run_point = _setup_two_stop_state(
        tmp_path, monkeypatch
    )
    base_run, base_stop, stop_name = _base_run_and_stop(index_sha256, pts, bundles)
    with closing(FileStore(root / STATE)) as store:
        run_point(
            root,
            store,
            root / str(require_object(pts[ORDERED_FOUR_POINTS[0]]["plan"], "plan")["path"]),
        )
        run_dir = store.create_directory(ROUTE_STOP_DIRECTORY / _RUN_ID)
        run_file = run_dir / route_run_filename(ROUTE_B)
        stop_file = run_dir / stop_name
        stop_file.write_bytes(canonical_json_bytes(base_stop))

        # When: tampering point_bundles with unadmitted points, escapes, wrong jobs, or symlinks
        bad_bundle_cases: tuple[tuple[dict[str, JsonValue], str], ...] = (
            (
                {"unadmitted_point": bundles[0], ORDERED_FOUR_POINTS[1]: bundles[1]},
                "unadmitted point",
            ),
            (
                {ORDERED_FOUR_POINTS[0]: "../outside/result-1", ORDERED_FOUR_POINTS[1]: bundles[1]},
                "is invalid",
            ),
            (
                {ORDERED_FOUR_POINTS[0]: bundles[1], ORDERED_FOUR_POINTS[1]: bundles[1]},
                "does not match point",
            ),
            (
                {
                    ORDERED_FOUR_POINTS[0]: (
                        f"results/job-missing/{plan_identity(ROUTE_B, ORDERED_FOUR_POINTS[0])}"
                        "/result-1"
                    ),
                    ORDERED_FOUR_POINTS[1]: bundles[1],
                },
                "no non-removed succeeded job",
            ),
        )
        # Then: every point_bundles custody violation fails closed with BENCH_TRAINING_REPORT
        for bad_map, pattern in bad_bundle_cases:
            run_file.write_bytes(canonical_json_bytes({**base_run, "point_bundles": bad_map}))
            with pytest.raises(BenchmarkError, match=pattern) as err_map:
                training_report(root, store, plans_path)
            assert err_map.value.code == "BENCH_TRAINING_REPORT"

        run_file.write_bytes(canonical_json_bytes(base_run))
        # And: report tampering, missing/symlinked bundles, and removed queue jobs fail closed
        _assert_bundle_filesystem_and_removal_refused(
            tmp_path, (root, store, plans_path), root / STATE / bundles[0], job_ids[0]
        )


def test_should_end_run_immediately_when_point_fails_descendant_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a prepared two-route grid where point 0 fails descendant cleanup after stop
    root = four_point_checkout(tmp_path, monkeypatch)
    prepared_index(root, plan_options(root))
    plans_path = root / OUTPUT / "training-plans.json"
    launched: list[str] = []

    def fail_cleanup(
        _root: Path, _store: FileStore, plan_path: Path, *, retry_when_busy: bool = False
    ) -> JsonObject:
        assert retry_when_busy is False
        launched.append(plan_path.stem)
        raise BenchmarkError(
            "BENCH_DESCENDANT_CLEANUP",
            "step safety limit stop did not reap all engine processes; locks kept held and "
            "run ended; a person is needed",
        )

    monkeypatch.setattr(
        "kamerton_benchmark.training_timing.runner.execute_plan_in_store", fail_cleanup
    )
    opts = TrainingRunOptions(
        routes=(ROUTE_A, ROUTE_B), retry_when_busy=False, dry_run=False, output_path=None
    )

    # When: run_training_plans executes across both routes
    with (
        closing(FileStore(root / STATE)) as store,
        pytest.raises(BenchmarkError, match="a person is needed") as err_cleanup,
    ):
        run_training_plans(root, store, plans_path, opts)

    # Then: the run ends immediately without launching later points/routes or writing a run record
    assert err_cleanup.value.code == "BENCH_DESCENDANT_CLEANUP"
    assert len(launched) == 1
    assert not (root / STATE / ROUTE_STOP_DIRECTORY).exists()
