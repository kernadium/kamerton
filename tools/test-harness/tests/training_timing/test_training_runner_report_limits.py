"""Unit tests for aggregate cell-report node bounds in the training route runner."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import (
    MAXIMUM_JSON_NODES,
    BenchmarkError,
    JsonObject,
    load_json,
    require_array,
    require_object,
)
from kamerton_benchmark.models import load_plan
from kamerton_benchmark.storage.store import ATTEMPT_SCHEMA, FileStore
from kamerton_benchmark.training_timing.runner import TrainingRunOptions, run_training_plans

from training_timing.training_plan_support import (
    OUTPUT,
    STATE,
    plan_options,
    prepared_index,
    scored_train_session_report,
    training_checkout,
)

_ROUTE_ID = "dotnet-educational"
_EXPECTED_POINTS = 2


def _write_fake_attempt(
    route_store: FileStore,
    root: Path,
    plan_path: Path,
    call_index: int,
    report_writer: object,
) -> JsonObject:
    plan = load_plan(root, plan_path)
    revision = int(str(route_store.load_queue()["revision"]))
    added, _ = route_store.add_job(
        plan, expected_revision=revision, client_request_id=f"add-{call_index}"
    )
    job_id = str(added["job_id"])
    attempt = route_store.begin_attempt(
        job_id,
        expected_revision=revision + 1,
        client_request_id=f"run-{call_index}",
        retry_abandoned=False,
    )
    route_store.write_attempt(
        attempt,
        {
            "schema": ATTEMPT_SCHEMA,
            "attempt_id": attempt,
            "job_id": job_id,
            "status": "succeeded",
        },
    )
    bundle_rel = Path("results") / job_id / plan.plan_id / f"result-{call_index}"
    bundle = route_store.create_directory(bundle_rel)
    assert callable(report_writer)
    report_writer(route_store, bundle, plan.plan_id, job_id)
    return {
        "attempt_id": attempt,
        "job_id": job_id,
        "result_bundles": [bundle_rel.as_posix()],
    }


def test_should_accept_large_canonical_cell_report_and_refuse_invalid_json_when_training_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a prepared single-route training plan index and a valid aggregate report exceeding
    # MAXIMUM_JSON_NODES plus non-canonical and malformed variants.
    root = training_checkout(tmp_path, monkeypatch)
    prepared_index(root, plan_options(root, _ROUTE_ID))
    plans_path = root / OUTPUT / "training-plans.json"
    opts = TrainingRunOptions(
        routes=(_ROUTE_ID,), retry_when_busy=False, dry_run=False, output_path=None
    )
    written_large: list[Path] = []
    call_index = 0

    def write_large(route_store: FileStore, bundle: Path, plan_id: str, job_id: str) -> None:
        report: JsonObject = {
            **scored_train_session_report(
                estimates=["1000", "1010", "1020", "1030"],
                frozen={"W": 2, "R_warm": 2, "N": 4, "L": 8},
            ),
            "job_id": job_id,
            "plan_id": plan_id,
            "observations": [0] * (MAXIMUM_JSON_NODES + 100),
        }
        report_path = bundle / "report.json"
        route_store.create_once_json(report_path, report, document_kind="report")
        written_large.append(report_path)

    def install_writer(writer: object) -> None:
        def fake_execute(
            repo_root: Path,
            route_store: FileStore,
            plan_path: Path,
            *,
            retry_when_busy: bool = False,
        ) -> JsonObject:
            nonlocal call_index
            assert retry_when_busy is False
            call_index += 1
            return _write_fake_attempt(route_store, repo_root, plan_path, call_index, writer)

        monkeypatch.setattr(
            "kamerton_benchmark.training_timing.runner.execute_plan_in_store", fake_execute
        )

    # When: running training plans with the large canonical report, then non-canonical and corrupt.
    with closing(FileStore(root / STATE)) as store:
        install_writer(write_large)
        summary = run_training_plans(root, store, plans_path, opts)

        with pytest.raises(BenchmarkError) as leaf_cap:
            load_json(written_large[0], "cell report", canonical=True)

        def write_non_canonical(
            _store: FileStore, bundle: Path, _plan_id: str, _job_id: str
        ) -> None:
            (bundle / "report.json").write_text(
                '{\n  "train_session": {"outcome": "scored"}\n}\n', encoding="utf-8"
            )

        install_writer(write_non_canonical)
        with pytest.raises(BenchmarkError) as non_canonical_err:
            run_training_plans(root, store, plans_path, opts)

        def write_malformed(_store: FileStore, bundle: Path, _plan_id: str, _job_id: str) -> None:
            (bundle / "report.json").write_text("{corrupt", encoding="utf-8")

        install_writer(write_malformed)
        with pytest.raises(BenchmarkError) as malformed_err:
            run_training_plans(root, store, plans_path, opts)

    # Then: training runner reads the large canonical aggregate report and refuses invalid JSON.
    assert leaf_cap.value.code == "BENCH_JSON_STRUCTURE"
    assert len(written_large) == _EXPECTED_POINTS
    assert summary["executed_count"] == _EXPECTED_POINTS
    assert summary["failed_count"] == 0
    route_entry = require_object(require_array(summary["routes"], "routes")[0], "route")
    points = [require_object(item, "point") for item in require_array(route_entry["points"], "pts")]
    assert len(points) == _EXPECTED_POINTS
    assert all(pt["status"] == "completed" and pt["outcome"] == "scored" for pt in points)
    assert non_canonical_err.value.code == "BENCH_JSON_CANONICAL"
    assert malformed_err.value.code == "BENCH_JSON_INVALID"
