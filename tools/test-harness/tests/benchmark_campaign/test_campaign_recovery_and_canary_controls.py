"""Negative controls for campaign-owned recovery, coordinator locking, exit evidence, and canary."""

from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path

import pytest
from kamerton_benchmark.benchmark_campaign.coordinator import (
    CampaignHooks,
    CampaignOptions,
    run_benchmark_campaign,
)
from kamerton_benchmark.benchmark_campaign.forward_stage import (
    NO_ANSWER_CODE,
    NO_ANSWER_REASON,
    ForwardStageHooks,
    classify_forward_retry,
)
from kamerton_benchmark.benchmark_campaign.recovery import (
    campaign_coordinator_lock,
    expected_point_plan_id,
    make_adoption_handler,
    recover_running_state,
)
from kamerton_benchmark.benchmark_campaign.selection import CampaignRoute, select_campaign_routes
from kamerton_benchmark.benchmark_campaign.state import (
    CAMPAIGN_STATE_FILENAME,
    STAGE_FORWARD_B1,
    STAGE_FORWARD_B16K,
    STAGE_TRAIN_B16K,
    bind_running_attempt,
    load_or_init_campaign_state,
    mark_attempt_running,
)
from kamerton_benchmark.benchmark_campaign.training_stage import TrainingStageHooks
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, require_object
from kamerton_benchmark.results.execution import fail_attempt
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.training_timing.runner_support import training_retry_trigger

from benchmark_campaign.campaign_test_support import (
    create_campaign_fixture_repo,
    create_store_job_and_attempt,
    make_campaign_hooks,
    make_forward_entry,
    make_training_entry,
    stage_bundle_report,
)


def test_should_ignore_unrelated_jobs_when_recovering_running_campaign_state(
    tmp_path: Path,
) -> None:
    # Given: a campaign state running dotnet-optimized alongside unrelated Kokkos store jobs.
    repo_root, _head, _sys_root, _blas = create_campaign_fixture_repo(tmp_path)
    state_root = repo_root / "build/state-isolated-recovery"
    selected, _devs = select_campaign_routes(repo_root, routes=("dotnet-optimized", "cpp-kokkos"))
    routes_by_id = {route.route_id: route for route in selected}
    dn_plan = expected_point_plan_id(STAGE_FORWARD_B1, routes_by_id["dotnet-optimized"])
    kokkos_plan = expected_point_plan_id(STAGE_FORWARD_B1, routes_by_id["cpp-kokkos"])

    with closing(FileStore(state_root)) as store:
        resolved_store = store.root.resolve(strict=True)
        handle, _resumed = load_or_init_campaign_state(
            repo_root, resolved_store / CAMPAIGN_STATE_FILENAME
        )
        # Mark dotnet-optimized running before dispatch, then finish ONLY a separate Kokkos job.
        mark_attempt_running(handle, (STAGE_FORWARD_B1, "dotnet-optimized", 1), (dn_plan, None))
        stage_bundle_report(store, "bundles/kokkos-other", median_ns=1_000_000)
        create_store_job_and_attempt(
            store, kokkos_plan, terminal_status="succeeded", bundle_rel="bundles/kokkos-other"
        )
        adopt_fn = make_adoption_handler(repo_root, store, routes_by_id, resolved_store / "tuning")
        # When: recover_running_state runs with finished and unfinished unrelated Kokkos jobs.
        adopted, interrupted = recover_running_state(store, handle, routes_by_id, adopt_fn=adopt_fn)
        # Then: unrelated finished jobs are ignored and unfinished jobs remain non-terminal.
        assert adopted == []
        assert interrupted == [f"{STAGE_FORWARD_B1}:dotnet-optimized"]

        # With no campaign point running, an unrelated unfinished Kokkos attempt stays untouched.
        kokkos_b16k_plan = expected_point_plan_id(STAGE_FORWARD_B16K, routes_by_id["cpp-kokkos"])
        _kokkos_job2, kokkos_att2 = create_store_job_and_attempt(store, kokkos_b16k_plan)
        adopted2, interrupted2 = recover_running_state(
            store, handle, routes_by_id, adopt_fn=adopt_fn
        )
        assert adopted2 == [] and interrupted2 == []
        assert not store.attempt_is_terminal(kokkos_att2)


def test_should_refuse_second_coordinator_when_coordinator_lock_is_held(tmp_path: Path) -> None:
    # Given: a campaign store whose coordinator lock is already held.
    repo_root, _head, sys_root, blas = create_campaign_fixture_repo(tmp_path)
    state_root = repo_root / "build/state-lock-race"
    options = CampaignOptions(
        lock_path=tmp_path / "common.lock",
        routes=("dotnet-optimized",),
        sys_root=sys_root,
    )
    with closing(FileStore(state_root)) as store:
        resolved_store = store.root.resolve(strict=True)
        with campaign_coordinator_lock(resolved_store):
            # When: a second run_benchmark_campaign call starts against the locked store.
            with pytest.raises(BenchmarkError) as exc_info:
                run_benchmark_campaign(
                    repo_root,
                    store,
                    options,
                    hooks=make_campaign_hooks(repo_root, blas, []),
                )
            # Then: the second coordinator fails closed with BENCH_RUNNER_ACTIVE.
            assert exc_info.value.code == "BENCH_RUNNER_ACTIVE"


def _run_exit1_adoption_case(
    repo_root: Path,
    store: FileStore,
    routes_by_id: dict[str, CampaignRoute],
    *,
    stage_id: str,
    has_valid_failed_report: bool,
) -> tuple[str | None, str]:
    resolved_store = store.root.resolve(strict=True)
    handle, _resumed = load_or_init_campaign_state(
        repo_root, resolved_store / CAMPAIGN_STATE_FILENAME
    )
    route = routes_by_id["dotnet-optimized"]
    plan_id = expected_point_plan_id(stage_id, route)
    job_id, att_id = create_store_job_and_attempt(store, plan_id)
    job_doc = next(item for item in store.jobs() if item["job_id"] == job_id)
    mark_attempt_running(handle, (stage_id, route.route_id, 1), (plan_id, None))
    bind_running_attempt(
        handle,
        (stage_id, route.route_id),
        (job_id, att_id, plan_id, str(job_doc["plan_sha256"])),
    )
    # Use real production results/execution.py:fail_attempt to write the terminal attempt record.
    fail_attempt(
        store,
        job_id,
        att_id,
        BenchmarkError(
            "BENCH_ENGINE_EXIT",
            "engine exited with status 1",
            exit_status=1,
            has_valid_failed_report=has_valid_failed_report,
        ),
        [],
    )
    adopt_fn = make_adoption_handler(repo_root, store, routes_by_id, resolved_store / "tuning")
    adopted, interrupted = recover_running_state(store, handle, routes_by_id, adopt_fn=adopt_fn)
    assert adopted == [f"{stage_id}:dotnet-optimized"] and interrupted == []
    stage_rec = require_object(
        require_object(
            require_object(handle.state["stages"], "stages")[stage_id],
            stage_id,
        )["routes"],
        "routes",
    )["dotnet-optimized"]
    rec = require_object(stage_rec, "route rec")
    raw_trigger = rec.get("retry_trigger")
    return (raw_trigger if isinstance(raw_trigger, str) else None), str(rec["status"])


def test_should_match_live_retry_verdict_when_adopting_exit1_attempts(tmp_path: Path) -> None:
    # Given: fixture routes for forward and training exit-1 attempts with and without reports.
    repo_root, _head, _sys_root, _blas = create_campaign_fixture_repo(tmp_path)
    selected, _devs = select_campaign_routes(repo_root, routes=("dotnet-optimized",))
    routes_by_id = {route.route_id: route for route in selected}
    route = routes_by_id["dotnet-optimized"]

    # When: live retry classification is compared against crash adoption across all three cases.
    # 1. Forward exit-1 WITHOUT valid protocol failed report -> crash retry (live == adopted)
    with closing(FileStore(repo_root / "build/state-exit1-fwd-crash")) as store:
        live_entry = make_forward_entry(
            route,
            store,
            status="failed",
            details={"error_code": "BENCH_ENGINE_EXIT", "exit_status": 1},
        )
        live_trigger = classify_forward_retry(
            repo_root, store.root.resolve(strict=True), live_entry
        )
        adopted_trigger, adopted_status = _run_exit1_adoption_case(
            repo_root,
            store,
            routes_by_id,
            stage_id=STAGE_FORWARD_B16K,
            has_valid_failed_report=False,
        )
        assert live_trigger == "crash"
        assert adopted_trigger == live_trigger and adopted_status == "awaiting_retry"

    # 2. Forward exit-1 WITH valid protocol failed report -> no retry (live == adopted)
    with closing(FileStore(repo_root / "build/state-exit1-fwd-valid")) as store:
        live_valid = make_forward_entry(
            route,
            store,
            status="failed",
            details={
                "error_code": "BENCH_ENGINE_EXIT",
                "exit_status": 1,
                "has_valid_failed_report": True,
            },
        )
        live_trigger = classify_forward_retry(
            repo_root, store.root.resolve(strict=True), live_valid
        )
        adopted_trigger, adopted_status = _run_exit1_adoption_case(
            repo_root,
            store,
            routes_by_id,
            stage_id=STAGE_FORWARD_B16K,
            has_valid_failed_report=True,
        )
        assert live_trigger is None
        assert adopted_trigger is None and adopted_status == "finished"

    # 3. Training exit-1 WITHOUT valid protocol failed report -> crash retry (live == adopted)
    with closing(FileStore(repo_root / "build/state-exit1-train-crash")) as store:
        live_train = make_training_entry(
            route.route_id,
            store,
            status="failed",
            details={"error_code": "BENCH_ENGINE_EXIT", "exit_status": 1},
        )
        live_trigger = training_retry_trigger(store, live_train)
        adopted_trigger, adopted_status = _run_exit1_adoption_case(
            repo_root,
            store,
            routes_by_id,
            stage_id=STAGE_TRAIN_B16K,
            has_valid_failed_report=False,
        )
        # Then: adopted retry triggers and statuses match live verdicts in every exit-1 case.
        assert live_trigger == "crash"
        assert adopted_trigger == live_trigger and adopted_status == "awaiting_retry"


def test_should_halt_campaign_and_restart_when_cold_canary_fails_recheck(tmp_path: Path) -> None:
    # Given: a cold batch-1 canary that triggers answer generation and mismatches on recheck.
    repo_root, _head, sys_root, blas = create_campaign_fixture_repo(tmp_path)
    state_root = repo_root / "build/state-canary-wrong"
    options = CampaignOptions(
        lock_path=tmp_path / "common.lock",
        routes=("dotnet-optimized", "rust-burn-cpu"),
        sys_root=sys_root,
    )
    fwd_calls: list[str] = []
    train_calls: list[str] = []
    answer_calls: list[Path] = []

    with closing(FileStore(state_root)) as store:

        def _fwd(route: CampaignRoute, _attempt: int) -> JsonObject:
            fwd_calls.append(route.route_id)
            if len(fwd_calls) == 1:
                stage_bundle_report(store, "b/canary-cold", plan_doc={"plan_id": "cold"})
                return make_forward_entry(
                    route,
                    store,
                    status="failed",
                    details={
                        "result_bundle": "b/canary-cold",
                        "error_code": NO_ANSWER_CODE,
                        "reference_check": {
                            "outcome": "unverified",
                            "reason": NO_ANSWER_REASON,
                            "compared_value_count": 0,
                            "retained": False,
                        },
                    },
                )
            return make_forward_entry(
                route,
                store,
                status="failed",
                bundle_rel="b/canary-wrong",
                details={
                    "error_code": "BENCH_REFERENCE_MISMATCH",
                    "reference_check": {
                        "outcome": "outside_tolerance",
                        "reason": "value_mismatch",
                        "compared_value_count": 1,
                        "retained": True,
                    },
                },
            )

        def _record_answer(
            _root: Path, plan: Path, _weights_dir: Path, _selected: str | None
        ) -> JsonObject:
            answer_calls.append(plan)
            return {"kind": "reference_answer"}

        def _record_train(route: CampaignRoute, _plan: Path, _attempt: int) -> JsonObject:
            train_calls.append(route.route_id)
            return make_training_entry(route.route_id, store, bundle_rel="t/nope")

        hooks = CampaignHooks(
            probe_hooks=make_campaign_hooks(repo_root, blas, []).probe_hooks,
            forward_hooks=ForwardStageHooks(execute_attempt=_fwd, compute_answers=_record_answer),
            training_hooks=TrainingStageHooks(execute_plan=_record_train),
        )
        # When: the campaign runs initially and is restarted against the same persisted state.
        with pytest.raises(BenchmarkError) as exc1:
            run_benchmark_campaign(repo_root, store, options, hooks=hooks)
        # Then: both runs halt with BENCH_BATCH1_CANARY without running subsequent points.
        assert exc1.value.code == "BENCH_BATCH1_CANARY"
        assert fwd_calls == ["dotnet-optimized", "dotnet-optimized"]
        assert len(answer_calls) == 1 and train_calls == []
        state_doc = json.loads((state_root / CAMPAIGN_STATE_FILENAME).read_text(encoding="utf-8"))
        assert state_doc["batch1_answer_generated"] is True
        assert state_doc["batch1_canary_verified"] is False

        # Restarting against the same state MUST STILL refuse with zero subsequent points!
        with pytest.raises(BenchmarkError) as exc2:
            run_benchmark_campaign(repo_root, store, options, hooks=hooks)
        assert exc2.value.code == "BENCH_BATCH1_CANARY"
        assert fwd_calls == ["dotnet-optimized", "dotnet-optimized"]
        assert len(answer_calls) == 1 and train_calls == []


def test_should_refuse_fail_closed_when_warm_canary_checks_sixteen_values(tmp_path: Path) -> None:
    # Given: a warm batch-1 canary whose reference check reports 16 compared values.
    repo_root, _head, sys_root, blas = create_campaign_fixture_repo(tmp_path)
    state_root = repo_root / "build/state-canary-16"
    options = CampaignOptions(
        lock_path=tmp_path / "common.lock",
        routes=("dotnet-optimized", "rust-burn-cpu"),
        sys_root=sys_root,
    )
    fwd_calls: list[str] = []
    train_calls: list[str] = []

    with closing(FileStore(state_root)) as store:

        def _fwd(route: CampaignRoute, _attempt: int) -> JsonObject:
            fwd_calls.append(route.route_id)
            return make_forward_entry(
                route,
                store,
                bundle_rel="b/canary-16",
                details={
                    "reference_check": {
                        "outcome": "within_tolerance",
                        "reason": None,
                        "compared_value_count": 16,
                        "retained": True,
                    }
                },
            )

        def _record_train(route: CampaignRoute, _plan: Path, _attempt: int) -> JsonObject:
            train_calls.append(route.route_id)
            return make_training_entry(route.route_id, store, bundle_rel="t/nope")

        hooks = make_campaign_hooks(
            repo_root,
            blas,
            [],
            forward_exec=_fwd,
            training_hooks=TrainingStageHooks(execute_plan=_record_train),
        )
        # When: run_benchmark_campaign validates the warm batch-1 canary output.
        with pytest.raises(BenchmarkError) as exc_info:
            run_benchmark_campaign(repo_root, store, options, hooks=hooks)
        # Then: the campaign halts with BENCH_BATCH1_CANARY and marks the canary unverified.
        assert exc_info.value.code == "BENCH_BATCH1_CANARY"
        assert fwd_calls == ["dotnet-optimized"] and train_calls == []
        state_doc = json.loads((state_root / CAMPAIGN_STATE_FILENAME).read_text(encoding="utf-8"))
        assert state_doc["batch1_canary_verified"] is False
