"""Controls for structured plan_writer NOT_ADMITTED evidence and Pass-2 setup retries."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest
from kamerton_benchmark.benchmark_campaign.coordinator import (
    CampaignOptions,
    run_benchmark_campaign,
)
from kamerton_benchmark.benchmark_campaign.selection import CampaignRoute
from kamerton_benchmark.benchmark_campaign.state import STAGE_TRAIN_B16K
from kamerton_benchmark.benchmark_campaign.training_plans import TRAIN_POINT_ID
from kamerton_benchmark.benchmark_campaign.training_stage import TrainingStageHooks
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.learning.route_cells import PlanPreparationOptions
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.training_timing import INDEX_NAME, INDEX_SCHEMA, NOT_ADMITTED
from kamerton_benchmark.training_timing.plan_writer import (
    TrainingPlanOptions,
    prepare_training_plans,
)
from training_timing.training_plan_support import training_checkout

from benchmark_campaign.campaign_test_support import (
    create_campaign_fixture_repo,
    make_campaign_hooks,
    make_forward_entry,
    make_training_entry,
    make_training_plan_prep,
)

_BUILD_EXIT_CODE = 2
_SECOND_ATTEMPT = 2


def _write_not_admitted_index(
    root: Path, options: TrainingPlanOptions, route_id: str, point_row: JsonObject
) -> JsonObject:
    out_dir = options.output_directory
    out_dir.mkdir(parents=True)
    index: JsonObject = {
        "schema": INDEX_SCHEMA,
        "label": "ordinary-train-session-completed-work",
        "measurement_basis": "train",
        "decision_digests": {},
        "profiles": [
            {
                "point_id": TRAIN_POINT_ID,
                "network_id": "network_2",
                "batch_size": 16384,
                "optimizer_variant": "adamw_fp32",
            }
        ],
        "routes": [{"route_id": route_id, "points": [point_row]}],
        "admitted_count": 0,
        "not_admitted_count": 1,
    }
    index_path = out_dir / INDEX_NAME
    payload = canonical_json_bytes(index)
    index_path.write_bytes(payload)
    rel = (
        index_path.relative_to(root).as_posix()
        if index_path.is_relative_to(root)
        else str(index_path)
    )
    return {"path": rel, "sha256": sha256_bytes(payload)}


def test_should_emit_structured_error_code_and_exit_status_when_plan_writer_build_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a training checkout where build_route_binding raises a build BenchmarkError.
    repo_root = training_checkout(tmp_path, monkeypatch)
    state_root = repo_root / "build/state-real-plan-writer"
    with closing(FileStore(state_root)) as store:
        err = BenchmarkError(
            "BENCH_ENGINE_BUILD", "transient build crash", exit_status=_BUILD_EXIT_CODE
        )
        # When: prepare_training_plans runs under the failing build_route_binding patch.
        with patch(
            "kamerton_benchmark.training_timing.plan_writer.build_route_binding",
            side_effect=err,
        ):
            prepared = prepare_training_plans(
                repo_root,
                store,
                TrainingPlanOptions(
                    output_directory=state_root / "plan-out",
                    binding=PlanPreparationOptions(
                        route_selector="dotnet-optimized",
                        lock_path=tmp_path / "common.lock",
                        observe_runtime=False,
                    ),
                ),
            )
        index = load_json(repo_root / str(prepared["path"]), "index", canonical=True)
        routes = {
            require_object(row, "row")["route_id"]: require_object(row, "row")
            for row in require_array(index["routes"], "routes")
        }
        point = require_object(
            require_array(routes["dotnet-optimized"]["points"], "points")[0], "point"
        )
        # Then: the index records NOT_ADMITTED with error_code, exit_status, and prefixed reason.
        assert point["status"] == NOT_ADMITTED
        assert point["error_code"] == "BENCH_ENGINE_BUILD"
        assert point["exit_status"] == _BUILD_EXIT_CODE
        assert str(point["reason"]).startswith("BENCH_ENGINE_BUILD:")


def test_should_rerun_training_plan_preparation_on_pass2_when_setup_fails_transiently(
    tmp_path: Path,
) -> None:
    # Given: a two-route campaign where dotnet-optimized training setup fails transiently once.
    repo_root, _head, sys_root, blas = create_campaign_fixture_repo(tmp_path)
    state_root = repo_root / "build/state-not-admitted-retry"
    prep_calls: list[tuple[str, Path]] = []
    train_calls: list[tuple[str, int]] = []
    real_prep = make_training_plan_prep()

    with closing(FileStore(state_root)) as store:

        def _prep(root: Path, plan_store: FileStore, options: TrainingPlanOptions) -> JsonObject:
            selector = options.binding.route_selector or ""
            prep_calls.append((selector, options.output_directory))
            if (
                selector == "dotnet-optimized"
                and sum(route_id == selector for route_id, _dir in prep_calls) == 1
            ):
                return _write_not_admitted_index(
                    root,
                    options,
                    selector,
                    {
                        "point_id": TRAIN_POINT_ID,
                        "status": NOT_ADMITTED,
                        "reason": "BENCH_ENGINE_BUILD: transient compiler timeout",
                        "plan": None,
                    },
                )
            return real_prep(root, plan_store, options)

        def _train(route: CampaignRoute, _plan: Path, attempt: int) -> JsonObject:
            train_calls.append((route.route_id, attempt))
            return make_training_entry(
                route.route_id, store, bundle_rel=f"t/{route.route_id}-{attempt}"
            )

        fwd_seq = [0]

        def _fwd(route: CampaignRoute, _attempt: int) -> JsonObject:
            fwd_seq[0] += 1
            return make_forward_entry(route, store, bundle_rel=f"b/{route.route_id}-{fwd_seq[0]}")

        hooks = make_campaign_hooks(
            repo_root,
            blas,
            [],
            forward_exec=_fwd,
            training_hooks=TrainingStageHooks(prepare_plans=_prep, execute_plan=_train),
        )
        opts = CampaignOptions(
            lock_path=tmp_path / "common.lock",
            routes=("dotnet-optimized", "rust-burn-cpu"),
            sys_root=sys_root,
        )
        # When: run_benchmark_campaign executes both routes across Pass 1 and Pass 2.
        result = run_benchmark_campaign(repo_root, store, opts, hooks=hooks)
        # Then: dotnet-optimized re-prepares in a fresh directory and completes on attempt 2.
        dn_preps = [out_dir for route_id, out_dir in prep_calls if route_id == "dotnet-optimized"]
        assert len(dn_preps) == _SECOND_ATTEMPT and dn_preps[0] != dn_preps[1]
        assert train_calls == [("rust-burn-cpu", 1), ("dotnet-optimized", _SECOND_ATTEMPT)]
        tr_points = require_object(
            require_object(result["points"], "points")[STAGE_TRAIN_B16K], STAGE_TRAIN_B16K
        )
        dotnet_proj = require_object(
            require_object(tr_points["routes"], "routes")["dotnet-optimized"], "dotnet"
        )
        assert dotnet_proj["retry_trigger"] == "failed_setup"
        assert dotnet_proj["authoritative_attempt"] == _SECOND_ATTEMPT
        assert dotnet_proj["final_status"] == "completed"


def test_should_abort_on_fatal_integrity_and_skip_retry_when_training_prep_not_admitted(
    tmp_path: Path,
) -> None:
    # Given: fixture stores with fatal integrity and unsupported training not-admitted plans.
    repo_root, _head, sys_root, blas = create_campaign_fixture_repo(tmp_path)
    opts = CampaignOptions(
        lock_path=tmp_path / "common.lock", routes=("dotnet-optimized",), sys_root=sys_root
    )
    with closing(FileStore(repo_root / "build/state-not-admitted-fatal")) as store:
        fatal_row: JsonObject = {
            "point_id": TRAIN_POINT_ID,
            "status": NOT_ADMITTED,
            "reason": "BENCH_DESCENDANT_CLEANUP: leaked child process",
            "error_code": "BENCH_DESCENDANT_CLEANUP",
            "plan": None,
        }
        fatal_seq = [0]

        def _fatal_fwd(route: CampaignRoute, _attempt: int) -> JsonObject:
            fatal_seq[0] += 1
            return make_forward_entry(route, store, bundle_rel=f"b/{route.route_id}-{fatal_seq[0]}")

        hooks = make_campaign_hooks(
            repo_root,
            blas,
            [],
            forward_exec=_fatal_fwd,
            training_hooks=TrainingStageHooks(
                prepare_plans=lambda root, _st, opt: _write_not_admitted_index(
                    root, opt, opt.binding.route_selector or "", fatal_row
                )
            ),
        )
        # When: run_benchmark_campaign runs against the fatal error and then the unsupported plan.
        with pytest.raises(BenchmarkError) as exc_info:
            run_benchmark_campaign(repo_root, store, opts, hooks=hooks)
        assert exc_info.value.code == "BENCH_DESCENDANT_CLEANUP"

    unsup_preps: list[str] = []
    with closing(FileStore(repo_root / "build/state-not-admitted-unsupported")) as store:

        def _unsup_prep(root: Path, _store: FileStore, options: TrainingPlanOptions) -> JsonObject:
            selector = options.binding.route_selector or ""
            unsup_preps.append(selector)
            return _write_not_admitted_index(
                root,
                options,
                selector,
                {
                    "point_id": TRAIN_POINT_ID,
                    "status": NOT_ADMITTED,
                    "reason": "BENCH_ENGINE_UNSUPPORTED: no training mode",
                    "error_code": "BENCH_ENGINE_UNSUPPORTED",
                    "plan": None,
                },
            )

        unsup_seq = [0]

        def _unsup_fwd(route: CampaignRoute, _attempt: int) -> JsonObject:
            unsup_seq[0] += 1
            return make_forward_entry(route, store, bundle_rel=f"b/{route.route_id}-{unsup_seq[0]}")

        res_unsup = run_benchmark_campaign(
            repo_root,
            store,
            opts,
            hooks=make_campaign_hooks(
                repo_root,
                blas,
                [],
                forward_exec=_unsup_fwd,
                training_hooks=TrainingStageHooks(prepare_plans=_unsup_prep),
            ),
        )
        # Then: fatal integrity aborts immediately and unsupported finishes without retrying.
        assert unsup_preps == ["dotnet-optimized"]
        tr_pts = require_object(
            require_object(res_unsup["points"], "points")[STAGE_TRAIN_B16K], STAGE_TRAIN_B16K
        )
        dotnet_rec = require_object(
            require_object(tr_pts["routes"], "routes")["dotnet-optimized"], "dotnet"
        )
        assert dotnet_rec["retry_trigger"] is None and dotnet_rec["final_status"] == "failed"
        assert dotnet_rec["authoritative_attempt"] == 1


def test_should_never_cache_cancelled_prep_and_rerun_when_campaign_resumes(
    tmp_path: Path,
) -> None:
    # Given: a campaign fixture whose first training plan preparation reports BENCH_CANCELLED.
    repo_root, _head, sys_root, blas = create_campaign_fixture_repo(tmp_path)
    state_root = repo_root / "build/state-not-admitted-cancelled"
    prep_calls: list[Path] = []
    train_calls: list[tuple[str, int]] = []
    real_prep = make_training_plan_prep()

    with closing(FileStore(state_root)) as store:
        fwd_seq = [0]

        def _fwd(route: CampaignRoute, _attempt: int) -> JsonObject:
            fwd_seq[0] += 1
            return make_forward_entry(route, store, bundle_rel=f"b/{route.route_id}-{fwd_seq[0]}")

        def _prep(root: Path, plan_store: FileStore, options: TrainingPlanOptions) -> JsonObject:
            prep_calls.append(options.output_directory)
            if len(prep_calls) == 1:
                return _write_not_admitted_index(
                    root,
                    options,
                    options.binding.route_selector or "",
                    {
                        "point_id": TRAIN_POINT_ID,
                        "status": NOT_ADMITTED,
                        "reason": "BENCH_CANCELLED: operator SIGTERM during route binding",
                        "error_code": "BENCH_CANCELLED",
                        "plan": None,
                    },
                )
            return real_prep(root, plan_store, options)

        def _train(route: CampaignRoute, _plan: Path, attempt: int) -> JsonObject:
            train_calls.append((route.route_id, attempt))
            return make_training_entry(
                route.route_id, store, bundle_rel=f"t/{route.route_id}-{attempt}"
            )

        hooks = make_campaign_hooks(
            repo_root,
            blas,
            [],
            forward_exec=_fwd,
            training_hooks=TrainingStageHooks(prepare_plans=_prep, execute_plan=_train),
        )
        opts = CampaignOptions(
            lock_path=tmp_path / "common.lock", routes=("dotnet-optimized",), sys_root=sys_root
        )
        # When: the campaign stops on cancellation and then resumes with real preparation.
        stopped = run_benchmark_campaign(repo_root, store, opts, hooks=hooks)
        assert stopped["stopped_by_operator"] is True
        assert len(prep_calls) == 1 and train_calls == []

        resumed = run_benchmark_campaign(repo_root, store, opts, hooks=hooks)
        # Then: resume re-prepares in a fresh directory and completes training on attempt 1.
        assert resumed["stopped_by_operator"] is False
        assert len(prep_calls) == _SECOND_ATTEMPT and prep_calls[0] != prep_calls[1]
        assert train_calls == [("dotnet-optimized", 1)]
        tr_pts = require_object(
            require_object(resumed["points"], "points")[STAGE_TRAIN_B16K], STAGE_TRAIN_B16K
        )
        dn = require_object(require_object(tr_pts["routes"], "routes")["dotnet-optimized"], "dn")
        assert dn["final_status"] == "completed" and dn["authoritative_attempt"] == 1
