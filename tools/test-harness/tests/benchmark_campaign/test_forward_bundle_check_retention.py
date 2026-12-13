"""Real-FileStore tests for forward check retention, crash adoption, and training bundle paths."""

from __future__ import annotations

import shutil
from contextlib import closing
from pathlib import Path

import pytest
from forward_session.reference.reference_support import (
    answer_output,
    answer_weights,
    cache_weights,
    compute_answers,
    initialized_weights,
    write_plan,
    write_result,
)
from kamerton_benchmark.benchmark_campaign.forward_support import (
    NO_ANSWER_CODE,
    NO_ANSWER_REASON,
    build_forward_entry_from_bundle,
)
from kamerton_benchmark.benchmark_campaign.recovery import make_adoption_handler
from kamerton_benchmark.benchmark_campaign.selection import select_campaign_routes
from kamerton_benchmark.benchmark_campaign.state import STAGE_FORWARD_B1
from kamerton_benchmark.benchmark_campaign.training_support import (
    build_failed_training_entry_from_attempt,
)
from kamerton_benchmark.forward_session.reference_answer import ANSWER_DIRECTORY
from kamerton_benchmark.forward_session.reference_record import check_path, load_reference_check
from kamerton_benchmark.hardware_limits.campaign_probe_state import atomic_write_canonical_json
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, load_json
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.training_timing.runner_support import training_retry_trigger

from benchmark_campaign.campaign_test_support import create_campaign_fixture_repo

_TINY_OUTPUT_VALUES = 2


def _stage_answered_forward_bundle(
    repo_root: Path, store: FileStore, *, cell: str = "tiny-forward-session"
) -> tuple[str, Path]:
    resolved_store = store.root.resolve(strict=True)
    bundle_dir = write_result(
        resolved_store,
        repo_root,
        [(4, answer_output(repo_root, 0), answer_weights(repo_root))],
        cell=cell,
    )
    report = load_json(bundle_dir / "report.json", "result report")
    report["inference_speed"] = {"status": "observed", "median_ns": "123456"}
    atomic_write_canonical_json(bundle_dir / "report.json", report)
    return bundle_dir.relative_to(resolved_store).as_posix(), bundle_dir


def test_should_retain_reference_check_when_building_forward_entry_from_real_store(
    tmp_path: Path,
) -> None:
    # Given: a real FileStore under a non-default state root with a staged bundle and stored answer.
    repo_root, _head, _sys_root, _blas = create_campaign_fixture_repo(tmp_path)
    plan_rel = write_plan(repo_root, input_count=1, step_count=4, batch_size=1)
    cache_weights(repo_root, initialized_weights(repo_root))
    compute_answers(repo_root, plan_rel)
    route = select_campaign_routes(repo_root, routes=("dotnet-optimized",))[0][0]
    state_root = repo_root / "build/benchmark/run1"

    with closing(FileStore(state_root)) as store:
        bundle_rel, bundle_dir = _stage_answered_forward_bundle(repo_root, store)
        terminal: JsonObject = {
            "job_id": "job-reference",
            "attempt_id": "att-live-1",
            "result_bundles": [bundle_rel],
            "scheduler_wall_duration_ns": 9_000_000,
        }

        # When: build_forward_entry_from_bundle runs through the real reference check and FileStore.
        entry = build_forward_entry_from_bundle(repo_root, store, route, terminal, None)

        # Then: sidecar is retained under store.root, authenticated, and display path is repo-rel.
        assert entry["median_ns"] == "123456"
        assert entry["result_bundle"] == f"build/benchmark/run1/{bundle_rel}"
        assert entry["reference_check"] == {
            "outcome": "not_assessed",
            "reason": "tolerance_no_evidence:unresolved_elementary_function_envelope",
            "compared_value_count": 2,
            "retained": True,
        }
        sidecar = check_path(bundle_dir)
        assert sidecar.is_file() and not sidecar.is_symlink()
        loaded = load_reference_check(bundle_dir)
        assert loaded is not None and loaded["compared_value_count"] == _TINY_OUTPUT_VALUES


def test_should_reuse_identical_check_and_refuse_conflict_when_adopting_forward_bundle(
    tmp_path: Path,
) -> None:
    # Given: a real FileStore with a succeeded bundle whose check sidecar may already be retained.
    repo_root, _head, _sys_root, _blas = create_campaign_fixture_repo(tmp_path)
    plan_rel = write_plan(repo_root, input_count=1, step_count=4, batch_size=1)
    cache_weights(repo_root, initialized_weights(repo_root))
    compute_answers(repo_root, plan_rel)
    route = select_campaign_routes(repo_root, routes=("dotnet-optimized",))[0][0]
    state_root = repo_root / "build/benchmark/run1"

    with closing(FileStore(state_root)) as store:
        bundle_rel, bundle_dir = _stage_answered_forward_bundle(repo_root, store)
        terminal: JsonObject = {
            "status": "succeeded",
            "job_id": "job-reference",
            "attempt_id": "att-adopt-1",
            "result_bundles": [bundle_rel],
            "scheduler_wall_duration_ns": 7_000_000,
        }
        adopt_fn = make_adoption_handler(
            repo_root, store, {route.route_id: route}, state_root / "tuning"
        )
        sidecar = check_path(bundle_dir)

        # When: adoption runs with absent sidecar, identical retained sidecar, and tampered sidecar.
        first_entry, first_trigger = adopt_fn(
            STAGE_FORWARD_B1, route.route_id, 1, terminal, bundle_dir
        )
        retained_bytes = sidecar.read_bytes()
        replay_entry, replay_trigger = adopt_fn(
            STAGE_FORWARD_B1, route.route_id, 1, terminal, bundle_dir
        )
        sidecar.write_bytes(b'{"tampered":true}\n')
        with pytest.raises(BenchmarkError) as conflict_exc:
            adopt_fn(STAGE_FORWARD_B1, route.route_id, 1, terminal, bundle_dir)

        # Then: absent and identical replay retain without altering bytes, while conflict refuses.
        expected_check = {
            "outcome": "not_assessed",
            "reason": "tolerance_no_evidence:unresolved_elementary_function_envelope",
            "compared_value_count": 2,
            "retained": True,
        }
        assert first_entry["reference_check"] == expected_check and first_trigger is None
        assert replay_entry["reference_check"] == expected_check and replay_trigger is None
        assert retained_bytes
        assert conflict_exc.value.code == "BENCH_FILE_CREATE"


def test_should_keep_store_relative_bundle_when_adopting_failed_training_attempt(
    tmp_path: Path,
) -> None:
    # Given: a real FileStore with a failed training bundle whose report blocks crash retry.
    repo_root, _head, _sys_root, _blas = create_campaign_fixture_repo(tmp_path)
    state_root = repo_root / "build/benchmark/run1"
    bundle_rel = "results/job-train-1/cell-train-1/result-failed"

    with closing(FileStore(state_root)) as store:
        resolved_store = store.root.resolve(strict=True)
        bundle_dir = resolved_store / bundle_rel
        atomic_write_canonical_json(
            bundle_dir / "report.json",
            {
                "schema": "kamerton.benchmark-cell-report/v1",
                "reason": "wrong_answer",
            },
        )
        terminal: JsonObject = {
            "status": "failed",
            "job_id": "job-train-1",
            "attempt_id": "att-train-1",
            "error_code": "BENCH_ENGINE_EXIT",
            "error_message": "engine exited with status 1",
            "exit_status": 1,
            "result_bundles": [bundle_rel],
            "scheduler_wall_duration_ns": 3_000_000,
        }

        # When: build_failed_training_entry_from_attempt builds the adopted entry and classifies it.
        entry = build_failed_training_entry_from_attempt("dotnet-optimized", terminal)
        trigger = training_retry_trigger(store, entry)
        without_bundle_trigger = training_retry_trigger(
            store, {key: val for key, val in entry.items() if key != "refused_result_bundle"}
        )

        # Then: result_bundle stays None (never exported), refused_result_bundle stays
        # store-relative, and training_retry_trigger reads its report.json to block crash retry.
        assert entry["result_bundle"] is None
        assert entry["refused_result_bundle"] == bundle_rel
        assert trigger is None
        assert without_bundle_trigger == "crash"


def test_should_refuse_adoption_when_sidecar_exists_but_reassessment_has_no_evidence(
    tmp_path: Path,
) -> None:
    # Given: an adopted bundle whose retained check exists, then stored answers become unavailable.
    repo_root, _head, _sys_root, _blas = create_campaign_fixture_repo(tmp_path)
    plan_rel = write_plan(repo_root, input_count=1, step_count=4, batch_size=1)
    cache_weights(repo_root, initialized_weights(repo_root))
    compute_answers(repo_root, plan_rel)
    route = select_campaign_routes(repo_root, routes=("dotnet-optimized",))[0][0]
    state_root = repo_root / "build/benchmark/run1"

    with closing(FileStore(state_root)) as store:
        bundle_rel, bundle_dir = _stage_answered_forward_bundle(repo_root, store)
        terminal: JsonObject = {
            "status": "succeeded",
            "job_id": "job-reference",
            "attempt_id": "att-adopt-no-ev-1",
            "result_bundles": [bundle_rel],
            "scheduler_wall_duration_ns": 6_000_000,
        }
        adopt_fn = make_adoption_handler(
            repo_root, store, {route.route_id: route}, state_root / "tuning"
        )
        sidecar = check_path(bundle_dir)
        adopt_fn(STAGE_FORWARD_B1, route.route_id, 1, terminal, bundle_dir)
        retained_bytes = sidecar.read_bytes()
        shutil.rmtree(repo_root / ANSWER_DIRECTORY)

        # When: adoption reassesses the same terminal attempt with no stored answer available.
        with pytest.raises(BenchmarkError) as exc_info:
            adopt_fn(STAGE_FORWARD_B1, route.route_id, 1, terminal, bundle_dir)

        # Then: adoption stops for inconsistent evidence and preserves the existing sidecar intact.
        assert exc_info.value.code == "BENCH_REFERENCE_CHECK"
        assert sidecar.is_file() and sidecar.read_bytes() == retained_bytes


def test_should_return_no_evidence_when_adopting_cold_bundle_with_absent_sidecar(
    tmp_path: Path,
) -> None:
    # Given: a cold bundle in a real FileStore with no stored answer and no retained sidecar.
    repo_root, _head, _sys_root, _blas = create_campaign_fixture_repo(tmp_path)
    plan_rel = write_plan(repo_root, input_count=1, step_count=4, batch_size=1)
    cache_weights(repo_root, initialized_weights(repo_root))
    compute_answers(repo_root, plan_rel)
    route = select_campaign_routes(repo_root, routes=("dotnet-optimized",))[0][0]
    state_root = repo_root / "build/benchmark/run1"

    with closing(FileStore(state_root)) as store:
        bundle_rel, bundle_dir = _stage_answered_forward_bundle(repo_root, store)
        shutil.rmtree(repo_root / ANSWER_DIRECTORY)
        terminal: JsonObject = {
            "status": "succeeded",
            "job_id": "job-reference",
            "attempt_id": "att-adopt-cold-1",
            "result_bundles": [bundle_rel],
            "scheduler_wall_duration_ns": 6_000_000,
        }
        adopt_fn = make_adoption_handler(
            repo_root, store, {route.route_id: route}, state_root / "tuning"
        )
        sidecar = check_path(bundle_dir)

        # When: adoption runs on the cold bundle with no pre-existing check sidecar.
        entry, trigger = adopt_fn(STAGE_FORWARD_B1, route.route_id, 1, terminal, bundle_dir)

        # Then: ordinary missing-answer no-evidence result is returned and no sidecar is created.
        assert entry["status"] == "failed"
        assert entry["error_code"] == NO_ANSWER_CODE
        assert entry["reference_check"] == {
            "outcome": "no_evidence",
            "reason": NO_ANSWER_REASON,
            "compared_value_count": 0,
            "retained": False,
        }
        assert trigger is None
        assert not sidecar.exists() and not sidecar.is_symlink()
