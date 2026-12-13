"""Controls for stale stage summary rebuilds and adopted cold batch-1 canary recovery."""

from __future__ import annotations

import json
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
from kamerton_benchmark.benchmark_campaign.coordinator import (
    CampaignOptions,
    run_benchmark_campaign,
)
from kamerton_benchmark.benchmark_campaign.forward_stage import (
    NO_ANSWER_CODE,
    NO_ANSWER_REASON,
    ForwardStageHooks,
)
from kamerton_benchmark.benchmark_campaign.recovery import expected_point_plan_id
from kamerton_benchmark.benchmark_campaign.selection import CampaignRoute, select_campaign_routes
from kamerton_benchmark.benchmark_campaign.state import (
    CAMPAIGN_STATE_FILENAME,
    CANARY_RECHECK_NEEDED,
    STAGE_FORWARD_B1,
    STAGE_ORDER,
    STAGE_TRAIN_B16K,
    bind_running_attempt,
    load_or_init_campaign_state,
    mark_attempt_running,
)
from kamerton_benchmark.benchmark_campaign.training_stage import TrainingStageHooks
from kamerton_benchmark.benchmark_campaign.training_support import TRAINING_ROUTE_SUMMARIES_DIR
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.storage.store import FileStore

from benchmark_campaign.campaign_test_support import (
    create_campaign_fixture_repo,
    create_store_job_and_attempt,
    make_campaign_hooks,
    make_forward_entry,
    make_training_entry,
    stage_bundle_report,
)


def _stage_cold_canary_terminal_attempt(
    repo_root: Path, store: FileStore, route: CampaignRoute
) -> Path:
    resolved_store = store.root.resolve(strict=True)
    handle, _resumed = load_or_init_campaign_state(
        repo_root, resolved_store / CAMPAIGN_STATE_FILENAME
    )
    plan_id = expected_point_plan_id(STAGE_FORWARD_B1, route)
    mark_attempt_running(handle, (STAGE_FORWARD_B1, route.route_id, 1), (plan_id, None))
    bundle_dir = stage_bundle_report(store, "bundles/cold-canary-adopted", median_ns=1_000_000)
    (bundle_dir / "plan.json").write_text(json.dumps({"plan_id": plan_id}) + "\n", encoding="utf-8")
    job_id, att_id = create_store_job_and_attempt(
        store, plan_id, terminal_status="succeeded", bundle_rel="bundles/cold-canary-adopted"
    )
    plan_sha = sha256_bytes(canonical_json_bytes({"plan_id": plan_id}))
    bind_running_attempt(
        handle, (STAGE_FORWARD_B1, route.route_id), (job_id, att_id, plan_id, plan_sha)
    )
    return bundle_dir


def _missing_answer_verdict(
    _root: Path, _store: FileStore, _bundle: Path, *, allow_identical_replay: bool = False
) -> tuple[JsonObject, BenchmarkError]:
    del allow_identical_replay
    return (
        {
            "outcome": "not_checked",
            "reason": NO_ANSWER_REASON,
            "compared_value_count": 0,
            "retained": True,
        },
        BenchmarkError(NO_ANSWER_CODE, "no reference answer for this plan"),
    )


def _summary_route_ids(summary_path: Path) -> list[str]:
    doc = load_json(summary_path, summary_path.name, canonical=True)
    return sorted(
        str(require_object(row, "row")["route_id"])
        for row in require_array(doc["routes"], "routes")
    )


def test_should_rebuild_stale_summaries_when_resuming_with_zero_work(tmp_path: Path) -> None:
    # Given: a two-route campaign interrupted before writing forward and training summaries.
    repo_root, _head, sys_root, blas = create_campaign_fixture_repo(tmp_path)
    state_root = repo_root / "build/state-stale-summary"
    seq = [0]

    with closing(FileStore(state_root)) as store:
        resolved_store = store.root.resolve(strict=True)

        def _fwd(route: CampaignRoute, _attempt: int) -> JsonObject:
            seq[0] += 1
            return make_forward_entry(route, store, bundle_rel=f"b/{route.route_id}-{seq[0]}")

        def _train(route: CampaignRoute, _plan: Path, attempt: int) -> JsonObject:
            return make_training_entry(
                route.route_id, store, bundle_rel=f"t/{route.route_id}-{attempt}"
            )

        hooks = make_campaign_hooks(
            repo_root,
            blas,
            [],
            forward_exec=_fwd,
            training_hooks=TrainingStageHooks(execute_plan=_train),
        )
        opts_one = CampaignOptions(
            lock_path=tmp_path / "common.lock", routes=("dotnet-optimized",), sys_root=sys_root
        )
        call1 = run_benchmark_campaign(repo_root, store, opts_one, hooks=hooks)
        sum1 = require_object(call1["summaries"], "initial_stage_summaries")
        b1_run_id = load_json(
            Path(str(sum1[STAGE_FORWARD_B1])), "forward_batch1_summary", canonical=True
        )["run_id"]
        tr_run_id = load_json(
            Path(str(sum1[STAGE_TRAIN_B16K])), "training_batch16384_summary", canonical=True
        )["run_id"]

        opts_two = CampaignOptions(
            lock_path=tmp_path / "common.lock",
            routes=("dotnet-optimized", "rust-burn-cpu"),
            sys_root=sys_root,
        )
        with (
            patch(
                "kamerton_benchmark.benchmark_campaign.forward_stage.write_forward_stage_summary",
                side_effect=KeyboardInterrupt,
            ),
            pytest.raises(KeyboardInterrupt),
        ):
            run_benchmark_campaign(repo_root, store, opts_two, hooks=hooks)
        assert _summary_route_ids(resolved_store / "routes-summary-batch1.json") == [
            "dotnet-optimized"
        ]

        with (
            patch(
                "kamerton_benchmark.benchmark_campaign.training_stage.write_training_stage_summary",
                side_effect=KeyboardInterrupt,
            ),
            pytest.raises(KeyboardInterrupt),
        ):
            run_benchmark_campaign(repo_root, store, opts_two, hooks=hooks)

        # When: resuming the two-route campaign with no pending attempts.
        resumed = run_benchmark_campaign(repo_root, store, opts_two, hooks=hooks)
        # Then: stale summaries rebuild with preserved run IDs and stay identical on replay.
        assert resumed["executed_attempts"] == 0
        summaries = require_object(resumed["summaries"], "resumed summaries")
        b1_path = Path(str(summaries[STAGE_FORWARD_B1]))
        tr_path = Path(str(summaries[STAGE_TRAIN_B16K]))
        assert _summary_route_ids(b1_path) == ["dotnet-optimized", "rust-burn-cpu"]
        assert _summary_route_ids(tr_path) == ["dotnet-optimized", "rust-burn-cpu"]
        assert load_json(b1_path, "forward_batch1_summary", canonical=True)["run_id"] == b1_run_id
        assert (
            load_json(tr_path, "training_batch16384_summary", canonical=True)["run_id"] == tr_run_id
        )
        assert (resolved_store / TRAINING_ROUTE_SUMMARIES_DIR / "rust-burn-cpu.json").is_file()

        before_bytes = {
            stage_id: Path(str(summaries[stage_id])).read_bytes() for stage_id in STAGE_ORDER
        }
        noop = run_benchmark_campaign(repo_root, store, opts_two, hooks=hooks)
        assert noop["executed_attempts"] == 0
        for stage_id in STAGE_ORDER:
            assert Path(str(summaries[stage_id])).read_bytes() == before_bytes[stage_id]


def test_should_bootstrap_and_recheck_once_when_cold_canary_stops_midway(tmp_path: Path) -> None:
    # Given: an adopted cold batch-1 canary missing reference answers and stopped on recheck.
    repo_root, _head, sys_root, blas = create_campaign_fixture_repo(tmp_path)
    state_root = repo_root / "build/state-adopted-cold-canary"
    selected, _devs = select_campaign_routes(
        repo_root, routes=("dotnet-optimized", "rust-burn-cpu")
    )
    compute_calls: list[Path] = []
    exec_calls: list[tuple[str, int]] = []
    interrupt_recheck = [True]

    with closing(FileStore(state_root)) as store:
        _stage_cold_canary_terminal_attempt(repo_root, store, selected[0])

        def _compute(_root: Path, plan: Path, _weights: Path, _sel: str | None) -> JsonObject:
            compute_calls.append(plan)
            return {"plan": str(plan), "generated": True}

        def _fwd(route: CampaignRoute, attempt: int) -> JsonObject:
            if interrupt_recheck[0]:
                interrupt_recheck[0] = False
                raise KeyboardInterrupt
            exec_calls.append((route.route_id, attempt))
            return make_forward_entry(
                route, store, bundle_rel=f"b/{route.route_id}-{len(exec_calls)}"
            )

        base_hooks = make_campaign_hooks(repo_root, blas, [])
        hooks = replace(
            base_hooks,
            forward_hooks=ForwardStageHooks(execute_attempt=_fwd, compute_answers=_compute),
        )
        opts = CampaignOptions(
            lock_path=tmp_path / "common.lock",
            routes=("dotnet-optimized", "rust-burn-cpu"),
            sys_root=sys_root,
        )
        # When: stopping during the canary recheck and then resuming the campaign.
        with patch(
            "kamerton_benchmark.benchmark_campaign.forward_support._run_reference_check",
            side_effect=_missing_answer_verdict,
        ):
            stopped = run_benchmark_campaign(repo_root, store, opts, hooks=hooks)
        # Then: answers bootstrap once, mid-stop keeps recheck state, and resume verifies.
        assert stopped["stopped_by_operator"] is True
        assert stopped["adopted_running_points"] == [f"{STAGE_FORWARD_B1}:dotnet-optimized"]
        assert len(compute_calls) == 1
        mid_state = load_json(store.root / CAMPAIGN_STATE_FILENAME, "mid", canonical=True)
        b1_routes = require_object(
            require_object(
                require_object(mid_state["stages"], "stages")[STAGE_FORWARD_B1],
                "forward_batch1_stage",
            )["routes"],
            "routes",
        )
        assert (
            require_object(b1_routes["dotnet-optimized"], "dn")["status"] == CANARY_RECHECK_NEEDED
        )

        resumed = run_benchmark_campaign(repo_root, store, opts, hooks=hooks)
        assert resumed["stopped_by_operator"] is False
        assert len(compute_calls) == 1
        assert exec_calls[0] == ("dotnet-optimized", 1)
        assert ("rust-burn-cpu", 1) in exec_calls
        final_state = load_json(store.root / CAMPAIGN_STATE_FILENAME, "final", canonical=True)
        assert final_state["batch1_canary_recheck_done"] is True
        assert final_state["batch1_canary_verified"] is True


def test_should_halt_without_retry_when_adopted_canary_recheck_fails(tmp_path: Path) -> None:
    # Given: an adopted cold canary whose recheck returns BENCH_REFERENCE_MISMATCH.
    repo_root, _head, sys_root, blas = create_campaign_fixture_repo(tmp_path)
    state_root = repo_root / "build/state-adopted-cold-wrong"
    selected, _devs = select_campaign_routes(
        repo_root, routes=("dotnet-optimized", "rust-burn-cpu")
    )
    compute_calls: list[Path] = []
    exec_calls: list[str] = []

    with closing(FileStore(state_root)) as store:
        _stage_cold_canary_terminal_attempt(repo_root, store, selected[0])

        def _compute(_root: Path, plan: Path, _weights: Path, _sel: str | None) -> JsonObject:
            compute_calls.append(plan)
            return {"generated": True}

        def _wrong_recheck(route: CampaignRoute, _attempt: int) -> JsonObject:
            exec_calls.append(route.route_id)
            return make_forward_entry(
                route,
                store,
                bundle_rel=f"b/wrong-{route.route_id}-{len(exec_calls)}",
                status="failed",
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

        base_hooks = make_campaign_hooks(repo_root, blas, [])
        hooks = replace(
            base_hooks,
            forward_hooks=ForwardStageHooks(
                execute_attempt=_wrong_recheck, compute_answers=_compute
            ),
        )
        opts = CampaignOptions(
            lock_path=tmp_path / "common.lock",
            routes=("dotnet-optimized", "rust-burn-cpu"),
            sys_root=sys_root,
        )
        # When: running the campaign and repeating it after the failed canary recheck.
        with (
            patch(
                "kamerton_benchmark.benchmark_campaign.forward_support._run_reference_check",
                side_effect=_missing_answer_verdict,
            ),
            pytest.raises(BenchmarkError) as first_exc,
        ):
            run_benchmark_campaign(repo_root, store, opts, hooks=hooks)
        # Then: both runs fail closed with BENCH_BATCH1_CANARY and skip later routes.
        assert first_exc.value.code == "BENCH_BATCH1_CANARY"
        assert len(compute_calls) == 1 and exec_calls == ["dotnet-optimized"]

        with pytest.raises(BenchmarkError) as second_exc:
            run_benchmark_campaign(repo_root, store, opts, hooks=hooks)
        assert second_exc.value.code == "BENCH_BATCH1_CANARY"
        assert len(compute_calls) == 1 and exec_calls == ["dotnet-optimized"]


def test_should_block_canary_hijack_when_routes_are_omitted_or_reordered(tmp_path: Path) -> None:
    # Given: a campaign stopped with dotnet-optimized awaiting a pending batch-1 canary.
    repo_root, _head, sys_root, blas = create_campaign_fixture_repo(tmp_path)
    state_root = repo_root / "build/state-pending-canary-ownership"
    selected, _devs = select_campaign_routes(
        repo_root, routes=("dotnet-optimized", "rust-burn-cpu")
    )
    exec_calls: list[str] = []
    train_calls: list[str] = []
    interrupt_recheck = [True]

    with closing(FileStore(state_root)) as store:
        _stage_cold_canary_terminal_attempt(repo_root, store, selected[0])

        def _fwd(route: CampaignRoute, _attempt: int) -> JsonObject:
            if interrupt_recheck[0]:
                interrupt_recheck[0] = False
                raise KeyboardInterrupt
            exec_calls.append(route.route_id)
            if route.route_id == "dotnet-optimized":
                return make_forward_entry(
                    route,
                    store,
                    bundle_rel=f"b/conformance-{len(exec_calls)}",
                    status="failed",
                    details={
                        "error_code": "BENCH_CONFORMANCE",
                        "reference_check": {
                            "outcome": "outside_tolerance",
                            "reason": "value_mismatch",
                            "compared_value_count": 1,
                            "retained": True,
                        },
                    },
                )
            return make_forward_entry(route, store, bundle_rel=f"b/rust-{len(exec_calls)}")

        def _train(route: CampaignRoute, _plan: Path, attempt: int) -> JsonObject:
            train_calls.append(route.route_id)
            return make_training_entry(
                route.route_id, store, bundle_rel=f"t/{route.route_id}-{attempt}"
            )

        base_hooks = make_campaign_hooks(
            repo_root, blas, [], training_hooks=TrainingStageHooks(execute_plan=_train)
        )
        hooks = replace(
            base_hooks,
            forward_hooks=ForwardStageHooks(
                execute_attempt=_fwd,
                compute_answers=lambda _r, _p, _w, _s: {"generated": True},
            ),
        )
        opts_forward = CampaignOptions(
            lock_path=tmp_path / "common.lock",
            routes=("dotnet-optimized", "rust-burn-cpu"),
            sys_root=sys_root,
        )
        # When: stopping before recheck and resuming with omitted or reordered routes.
        with patch(
            "kamerton_benchmark.benchmark_campaign.forward_support._run_reference_check",
            side_effect=_missing_answer_verdict,
        ):
            stopped = run_benchmark_campaign(repo_root, store, opts_forward, hooks=hooks)
        # Then: omitting fails closed and reordering still runs the pending canary first.
        assert stopped["stopped_by_operator"] is True

        # Omitting pending canary dotnet-optimized must fail closed before running Rust.
        opts_rust_only = CampaignOptions(
            lock_path=tmp_path / "common.lock", routes=("rust-burn-cpu",), sys_root=sys_root
        )
        with pytest.raises(BenchmarkError) as exc_omitted:
            run_benchmark_campaign(repo_root, store, opts_rust_only, hooks=hooks)
        assert exc_omitted.value.code == "BENCH_BATCH1_CANARY"
        assert exec_calls == [] and train_calls == []

        # Reversing order to [Rust, .NET] runs .NET first; BENCH_CONFORMANCE halts both routes.
        opts_reversed = CampaignOptions(
            lock_path=tmp_path / "common.lock",
            routes=("rust-burn-cpu", "dotnet-optimized"),
            sys_root=sys_root,
        )
        with pytest.raises(BenchmarkError) as exc_rev:
            run_benchmark_campaign(repo_root, store, opts_reversed, hooks=hooks)
        assert exc_rev.value.code == "BENCH_BATCH1_CANARY"
        assert exec_calls == ["dotnet-optimized"]
        assert train_calls == []
