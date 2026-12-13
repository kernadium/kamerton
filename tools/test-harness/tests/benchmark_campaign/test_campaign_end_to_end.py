"""Stand-in-engine end-to-end tests for Pass 1/2 resume, Clause 9 export, and route splits."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path

import pytest
from hardware_limits.campaign_probes_test_support import advance_git_commit
from kamerton_benchmark.benchmark_campaign.coordinator import (
    CampaignHooks,
    CampaignOptions,
    run_benchmark_campaign,
)
from kamerton_benchmark.benchmark_campaign.forward_stage import ForwardStageHooks
from kamerton_benchmark.benchmark_campaign.selection import CampaignRoute
from kamerton_benchmark.benchmark_campaign.training_stage import (
    TRAIN_POINT_ID,
    TrainingStageHooks,
)
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_object,
)
from kamerton_benchmark.storage.store import FileStore

from benchmark_campaign.campaign_test_support import make_forward_entry, make_training_plan_prep
from benchmark_campaign.e2e_bundle_support import (
    FWD_B1_PROFILE,
    FWD_B16K_PROFILE,
    ExportableBundleSpec,
    entry_for_staged_forward,
    entry_for_staged_training,
    git_tree_id,
    install_e2e_bundle_verifier,
    make_verified_cpu_probe_hooks,
    stage_exportable_bundle,
)

_TWO_ROUTES_ROW_COUNT = 6
_ONE_ROUTE_ROW_COUNT = 3
_STAGE_DURATION_COUNT = 3
_PASS2_ATTEMPT = 2


def _make_standard_stage_executors(
    repo_root: Path, store: FileStore, commit: str, tree: str, power_policy: JsonObject
) -> tuple[
    dict[str, int],
    ForwardStageHooks,
    TrainingStageHooks,
]:
    fwd_stage_counts: dict[str, int] = {}

    def _fwd(route: CampaignRoute, attempt: int) -> JsonObject:
        stage_num = fwd_stage_counts.get(route.route_id, 0) + 1
        fwd_stage_counts[route.route_id] = stage_num
        profile = FWD_B1_PROFILE if stage_num == 1 else FWD_B16K_PROFILE
        bundle_rel = f"bundles/fwd-{route.route_id}-{stage_num}-a{attempt}"
        stage_exportable_bundle(
            repo_root,
            store,
            ExportableBundleSpec(
                route, bundle_rel, profile, "forward", commit, tree, power_policy=power_policy
            ),
        )
        return entry_for_staged_forward(route, store, bundle_rel)

    def _train(route: CampaignRoute, _plan: Path, attempt: int) -> JsonObject:
        bundle_rel = f"bundles/train-{route.route_id}-a{attempt}"
        stage_exportable_bundle(
            repo_root,
            store,
            ExportableBundleSpec(
                route,
                bundle_rel,
                TRAIN_POINT_ID,
                "ordinary_train_session_completed_work_v1",
                commit,
                tree,
                power_policy=power_policy,
            ),
        )
        return entry_for_staged_training(route.route_id, store, bundle_rel)

    return (
        fwd_stage_counts,
        ForwardStageHooks(execute_attempt=_fwd),
        TrainingStageHooks(prepare_plans=make_training_plan_prep(), execute_plan=_train),
    )


def _make_interrupted_pass12_hooks(
    repo_root: Path, store: FileStore, head: str, tree: str, power: JsonObject
) -> tuple[ForwardStageHooks, TrainingStageHooks]:
    interrupt_flags = {"pass1": True, "pass2": True}
    fwd_count: dict[str, int] = {}

    def _fwd(route: CampaignRoute, attempt: int) -> JsonObject:
        if route.route_id == "rust-burn-cpu" and attempt == 1 and fwd_count.get("rb", 0) == 0:
            fwd_count["rb"] = 1
            return make_forward_entry(
                route,
                store,
                status="failed",
                details={"error_code": "BENCH_ENGINE_EXIT", "exit_status": -9},
            )
        if (
            route.route_id == "rust-burn-cpu"
            and attempt == _PASS2_ATTEMPT
            and interrupt_flags["pass2"]
        ):
            interrupt_flags["pass2"] = False
            raise KeyboardInterrupt()
        key = f"{route.route_id}-ok"
        stage_num = fwd_count.get(key, 0) + 1
        if (
            route.route_id == "dotnet-optimized"
            and stage_num == _PASS2_ATTEMPT
            and interrupt_flags["pass1"]
        ):
            interrupt_flags["pass1"] = False
            raise KeyboardInterrupt()
        fwd_count[key] = stage_num
        profile = FWD_B1_PROFILE if stage_num == 1 else FWD_B16K_PROFILE
        bundle_rel = f"bundles/fwd-{route.route_id}-{stage_num}-a{attempt}"
        stage_exportable_bundle(
            repo_root,
            store,
            ExportableBundleSpec(
                route, bundle_rel, profile, "forward", head, tree, power_policy=power
            ),
        )
        return entry_for_staged_forward(route, store, bundle_rel)

    def _train(route: CampaignRoute, _plan: Path, attempt: int) -> JsonObject:
        bundle_rel = f"bundles/train-{route.route_id}-a{attempt}"
        stage_exportable_bundle(
            repo_root,
            store,
            ExportableBundleSpec(
                route,
                bundle_rel,
                TRAIN_POINT_ID,
                "ordinary_train_session_completed_work_v1",
                head,
                tree,
                power_policy=power,
            ),
        )
        return entry_for_staged_training(route.route_id, store, bundle_rel)

    return (
        ForwardStageHooks(execute_attempt=_fwd),
        TrainingStageHooks(prepare_plans=make_training_plan_prep(), execute_plan=_train),
    )


def test_should_resume_and_export_prior_attempt_when_stopped_in_pass1_and_pass2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a two-route CPU campaign configured to stop once in Pass 1 and once in Pass 2.
    install_e2e_bundle_verifier(monkeypatch)
    repo_root, head, sys_root, power, probe_hooks = make_verified_cpu_probe_hooks(tmp_path)
    tree = git_tree_id(repo_root)
    state_root = repo_root / "build/e2e-stop-pass1-pass2"
    export_dir = tmp_path / "out-pass12"
    opts = CampaignOptions(
        lock_path=tmp_path / "common.lock",
        routes=("dotnet-optimized", "rust-burn-cpu"),
        output_directory=export_dir,
        machine_class="laptop",
        power_mode="performance",
        sys_root=sys_root,
    )

    with closing(FileStore(state_root)) as store:
        fwd_hooks, train_hooks = _make_interrupted_pass12_hooks(repo_root, store, head, tree, power)
        hooks = CampaignHooks(
            probe_hooks=probe_hooks, forward_hooks=fwd_hooks, training_hooks=train_hooks
        )
        # When: the campaign runs through both stops, resumes to completion, and reruns once more.
        run1 = run_benchmark_campaign(repo_root, store, opts, hooks=hooks)
        assert run1["stopped_by_operator"] is True and run1["exports"] is None
        run2 = run_benchmark_campaign(repo_root, store, opts, hooks=hooks)
        assert run2["stopped_by_operator"] is True and run2["exports"] is None
        run3 = run_benchmark_campaign(repo_root, store, opts, hooks=hooks)
        assert run3["stopped_by_operator"] is False
        exports = require_object(run3["exports"], "exports")
        # Then: prior_attempt exports under clause 9 and the fourth run executes zero work.
        assert exports["exported_rows"] == _TWO_ROUTES_ROW_COUNT
        assert exports["exported_run_durations"] == _STAGE_DURATION_COUNT

        rows = [load_json(path, "row") for path in sorted((export_dir / "results").glob("*.json"))]
        assert len(rows) == _TWO_ROUTES_ROW_COUNT
        rb_b1 = next(
            row
            for row in rows
            if require_object(row["route"], "r")["plan_id"] == "rust-burn-cpu-forward-session"
            and row["profile_id"] == FWD_B1_PROFILE
        )
        assert rb_b1["prior_attempt"] == {
            "retry_trigger": "crash",
            "cause": "stopped by signal 9",
        }

        run4 = run_benchmark_campaign(repo_root, store, opts, hooks=hooks)
        assert run4["executed_probe_attempts"] == 0 and run4["executed_attempts"] == 0
        exp4 = require_object(run4["exports"], "exports")
        assert exp4["exported_rows"] == 0 and exp4["reused_rows"] == _TWO_ROUTES_ROW_COUNT
        assert (
            exp4["exported_run_durations"] == 0
            and exp4["reused_run_durations"] == _STAGE_DURATION_COUNT
        )


def test_should_handle_split_reuse_and_refuse_tampering_when_running_e2e_campaign(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a verified CPU campaign fixture staged for one-route then two-route split export.
    install_e2e_bundle_verifier(monkeypatch)
    repo_root, head, sys_root, power, probe_hooks = make_verified_cpu_probe_hooks(tmp_path)
    tree = git_tree_id(repo_root)
    state_root = repo_root / "build/e2e-split"
    export_dir = tmp_path / "out-split"

    with closing(FileStore(state_root)) as store:
        _counts, fwd_hooks, train_hooks = _make_standard_stage_executors(
            repo_root, store, head, tree, power
        )
        hooks = CampaignHooks(
            probe_hooks=probe_hooks,
            forward_hooks=fwd_hooks,
            training_hooks=train_hooks,
        )
        opts_a = CampaignOptions(
            lock_path=tmp_path / "common.lock",
            routes=("dotnet-optimized",),
            output_directory=export_dir,
            machine_class="laptop",
            power_mode="performance",
            sys_root=sys_root,
        )
        # When: the campaign runs split calls, an idempotent rerun, and tampered binding checks.
        call1 = run_benchmark_campaign(repo_root, store, opts_a, hooks=hooks)
        exp1 = require_object(call1["exports"], "exports1")
        # Then: split calls reuse prior rows, rerun does zero work, and every tamper fails closed.
        assert exp1["exported_rows"] == _ONE_ROUTE_ROW_COUNT
        assert len(list((export_dir / "run-durations").glob("*.json"))) == _STAGE_DURATION_COUNT

        opts_ab = CampaignOptions(
            lock_path=tmp_path / "common.lock",
            routes=("dotnet-optimized", "rust-burn-cpu"),
            output_directory=export_dir,
            machine_class="laptop",
            power_mode="performance",
            sys_root=sys_root,
        )
        call2 = run_benchmark_campaign(repo_root, store, opts_ab, hooks=hooks)
        assert call2["executed_probe_attempts"] == 0
        exp2 = require_object(call2["exports"], "exports2")
        assert exp2["exported_rows"] == _ONE_ROUTE_ROW_COUNT
        assert exp2["reused_rows"] == _ONE_ROUTE_ROW_COUNT
        assert len(list((export_dir / "results").glob("*.json"))) == _TWO_ROUTES_ROW_COUNT
        assert len(list((export_dir / "run-durations").glob("*.json"))) == _STAGE_DURATION_COUNT

        # Finished re-run performs zero work and creates zero duplicates
        call3 = run_benchmark_campaign(repo_root, store, opts_ab, hooks=hooks)
        assert call3["executed_attempts"] == 0 and call3["executed_probe_attempts"] == 0
        exp3 = require_object(call3["exports"], "exports3")
        assert exp3["exported_rows"] == 0 and exp3["reused_rows"] == _TWO_ROUTES_ROW_COUNT
        assert (
            exp3["exported_run_durations"] == 0
            and exp3["reused_run_durations"] == _STAGE_DURATION_COUNT
        )

        # Conflicting exported row in results/ fails closed
        first_row_path = sorted((export_dir / "results").glob("*.json"))[0]
        original_row = first_row_path.read_bytes()
        tampered = load_json(first_row_path, "row")
        tampered["kamerton_version"] = "0.0.0-stale"
        first_row_path.write_bytes(canonical_json_bytes(tampered))
        with pytest.raises(BenchmarkError, match="conflicting exported public result"):
            run_benchmark_campaign(repo_root, store, opts_ab, hooks=hooks)
        first_row_path.write_bytes(original_row)

        # Changed plan_fingerprint refuses
        profile_path = repo_root / "benchmarks/profiles/network-2-batch1.json"
        original_profile = profile_path.read_bytes()
        profile_path.write_bytes(original_profile + b"\n")
        with pytest.raises(BenchmarkError, match="plan_fingerprint"):
            run_benchmark_campaign(repo_root, store, opts_ab, hooks=hooks)
        profile_path.write_bytes(original_profile)

        # Changed source_commit refuses
        advance_git_commit(repo_root, "changed.txt")
        with pytest.raises(BenchmarkError, match="source_commit"):
            run_benchmark_campaign(repo_root, store, opts_ab, hooks=hooks)
