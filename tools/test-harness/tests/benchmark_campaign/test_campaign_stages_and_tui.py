"""Batch-1 bootstrap, training tuning env, Clause 4b, export-run-durations, and TUI watch tests."""

from __future__ import annotations

import importlib
import json
import os
from contextlib import closing
from pathlib import Path
from typing import Protocol, cast

import pytest
from hardware_limits.campaign_probes_test_support import default_probe_hooks
from kamerton_benchmark.benchmark_campaign.coordinator import (
    CampaignHooks,
    CampaignOptions,
    run_benchmark_campaign,
)
from kamerton_benchmark.benchmark_campaign.forward_stage import (
    NO_ANSWER_CODE,
    NO_ANSWER_REASON,
    ForwardStageHooks,
)
from kamerton_benchmark.benchmark_campaign.recovery import (
    expected_point_plan_id,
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
from kamerton_benchmark.benchmark_campaign.training_stage import (
    TRAIN_POINT_ID,
    TrainingStageHooks,
)
from kamerton_benchmark.jsonio import JsonObject, load_json, validate_public_document
from kamerton_benchmark.publication.run_duration_export import sanitize_run_duration_summary
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.storage.watch import WatchCursor, watch_events
from kamerton_benchmark.training_timing import NOT_ATTEMPTED_AT_THIS_SIZE

from benchmark_campaign.campaign_test_support import (
    create_campaign_fixture_repo,
    create_store_job_and_attempt,
    make_campaign_hooks,
    make_forward_entry,
    make_training_entry,
    make_training_plan_prep,
    stage_bundle_report,
    stage_clause4b_forward_bundle,
)

_REPO_ROOT = Path(__file__).resolve().parents[4]
_SLOW_MEDIAN_NS = 700_000_000_000
_FAST_MEDIAN_NS = 5_000_000_000
_EXPECTED_WEIGHTS_SHA = "e" * 64
_SECOND_STAGE_CALL = 2
_EXPECTED_BOOTSTRAP_ATTEMPTS = 4


class _RunningAttemptLike(Protocol):
    attempt_id: str
    execution_state: str


class _WatchSnapshotLike(Protocol):
    running: tuple[_RunningAttemptLike, ...]

    def disposition_of(self, attempt_id: str) -> str | None: ...


class _WatchAssemblerLike(Protocol):
    def feed(self, line: str) -> _WatchSnapshotLike | None: ...

    def finish(self) -> None: ...


def test_should_bootstrap_and_recheck_canary_once_when_batch1_answer_is_missing(
    tmp_path: Path,
) -> None:
    # Given: a campaign whose first batch-1 canary fails with a missing reference answer.
    repo_root, _head, sys_root, blas = create_campaign_fixture_repo(tmp_path)
    state_root = repo_root / "build/state-b1-bootstrap"
    bootstrap_calls: list[tuple[Path, str | None]] = []
    canary_calls = [0]

    with closing(FileStore(state_root)) as store:

        def _fwd(route: CampaignRoute, attempt: int) -> JsonObject:
            if route.route_id == "dotnet-optimized" and canary_calls[0] == 0:
                canary_calls[0] += 1
                stage_bundle_report(
                    store,
                    "b/canary-cold",
                    plan_doc={"plan_id": "canary-b1"},
                    weights_sha256=_EXPECTED_WEIGHTS_SHA,
                )
                return make_forward_entry(
                    route,
                    store,
                    status="failed",
                    details={
                        "result_bundle": "b/canary-cold",
                        "error_code": NO_ANSWER_CODE,
                        "error_message": "no reference answer",
                        "reference_check": {
                            "outcome": "unverified",
                            "reason": NO_ANSWER_REASON,
                            "compared_value_count": 0,
                            "retained": False,
                        },
                    },
                )
            canary_calls[0] += 1
            return make_forward_entry(
                route, store, bundle_rel=f"b/{route.route_id}-{canary_calls[0]}-{attempt}"
            )

        def _compute_answers(
            _root: Path, plan_path: Path, _weights_dir: Path, selected: str | None
        ) -> JsonObject:
            bootstrap_calls.append((plan_path, selected))
            return {"kind": "reference_answer", "weights_sha256": selected}

        hooks = CampaignHooks(
            probe_hooks=default_probe_hooks(repo_root, blas, []),
            forward_hooks=ForwardStageHooks(execute_attempt=_fwd, compute_answers=_compute_answers),
            training_hooks=TrainingStageHooks(
                prepare_plans=make_training_plan_prep(),
                execute_plan=lambda route, _plan, attempt: make_training_entry(
                    route.route_id, store, bundle_rel=f"t/{route.route_id}-{attempt}"
                ),
            ),
        )
        opts = CampaignOptions(
            lock_path=tmp_path / "common.lock", routes=("dotnet-optimized",), sys_root=sys_root
        )
        # When: running the campaign and then resuming the completed state.
        first = run_benchmark_campaign(repo_root, store, opts, hooks=hooks)
        # Then: answers bootstrap once, canary rechecks, and resume does not re-bootstrap.
        assert len(bootstrap_calls) == 1
        assert bootstrap_calls[0][1] == _EXPECTED_WEIGHTS_SHA
        state_doc = json.loads((state_root / CAMPAIGN_STATE_FILENAME).read_text(encoding="utf-8"))
        assert state_doc["batch1_answer_generated"] is True
        assert state_doc["batch1_canary_verified"] is True
        b1_dn = state_doc["stages"][STAGE_FORWARD_B1]["routes"]["dotnet-optimized"]
        assert b1_dn["attempt_1"]["status"] == "succeeded"
        assert "bootstrap_initial_attempt" in b1_dn["attempt_1"]
        assert first["executed_attempts"] == _EXPECTED_BOOTSTRAP_ATTEMPTS

        # Resume does NOT re-bootstrap
        second = run_benchmark_campaign(repo_root, store, opts, hooks=hooks)
        assert len(bootstrap_calls) == 1 and second["executed_attempts"] == 0


def test_should_set_per_route_tuning_env_when_running_training_stage(tmp_path: Path) -> None:
    # Given: selected CPU and GPU routes with distinct tuning store and phase declarations.
    repo_root, _head, sys_root, blas = create_campaign_fixture_repo(tmp_path)
    state_root = repo_root / "build/state-tuning-env"
    selected = (
        "dotnet-optimized",
        "pytorch_cpu_bf16",
        "julia-gpu",
        "python-jax-gpu",
        "rust-burn-rocm",
        "rust-cubecl-hip",
        "python-triton-gpu",
    )
    observed_env: dict[str, tuple[str | None, str | None]] = {}

    with closing(FileStore(state_root)) as store:

        def _train(route: CampaignRoute, _plan: Path, attempt: int) -> JsonObject:
            observed_env[route.route_id] = (
                os.environ.get("KAMERTON_TUNING_STORE"),
                os.environ.get("KAMERTON_TUNING_PHASE"),
            )
            return make_training_entry(
                route.route_id, store, bundle_rel=f"t/{route.route_id}-{attempt}"
            )

        # When: executing the campaign through the training stage.
        run_benchmark_campaign(
            repo_root,
            store,
            CampaignOptions(lock_path=tmp_path / "common.lock", routes=selected, sys_root=sys_root),
            hooks=make_campaign_hooks(
                repo_root,
                blas,
                [],
                forward_exec=lambda route, attempt: make_forward_entry(
                    route, store, bundle_rel=f"b/{route.route_id}-{attempt}-{id(route)}"
                ),
                training_hooks=TrainingStageHooks(execute_plan=_train),
            ),
        )
        expected_store = str(store.root.resolve(strict=True) / "tuning")
        # Then: each route sees its declared KAMERTON_TUNING_STORE and KAMERTON_TUNING_PHASE.
        assert observed_env["julia-gpu"] == (expected_store, "replay")
        assert observed_env["python-jax-gpu"] == (expected_store, "replay")
        assert observed_env["python-triton-gpu"] == (expected_store, None)
        for untuned_route in (
            "dotnet-optimized",
            "pytorch_cpu_bf16",
            "rust-burn-rocm",
            "rust-cubecl-hip",
        ):
            assert observed_env[untuned_route] == (None, None)


def test_should_skip_slow_route_and_sanitize_summaries_when_clause_4b_triggers(
    tmp_path: Path,
) -> None:
    # Given: a two-route campaign where dotnet-optimized batch-16384 forward exceeds threshold.
    repo_root, head, sys_root, blas = create_campaign_fixture_repo(tmp_path)
    state_root = repo_root / "build/state-clause4b"
    fwd_counts: dict[str, int] = {}
    trained_routes: list[str] = []

    with closing(FileStore(state_root)) as store:

        def _fwd(route: CampaignRoute, attempt: int) -> JsonObject:
            count = fwd_counts.get(route.route_id, 0) + 1
            fwd_counts[route.route_id] = count
            median = (
                _SLOW_MEDIAN_NS
                if (count == _SECOND_STAGE_CALL and route.route_id == "dotnet-optimized")
                else _FAST_MEDIAN_NS
            )
            bundle_rel = f"b/{route.route_id}-{count}-{attempt}"
            entry = make_forward_entry(
                route,
                store,
                bundle_rel=bundle_rel,
                details={"median_ns": str(median)},
            )
            stage_clause4b_forward_bundle(store, bundle_rel, route.route_id, head, median)
            return entry

        def _train(route: CampaignRoute, _plan: Path, attempt: int) -> JsonObject:
            trained_routes.append(route.route_id)
            return make_training_entry(
                route.route_id, store, bundle_rel=f"t/{route.route_id}-{attempt}"
            )

        # When: running all three campaign stages with the Clause 4b threshold active.
        result = run_benchmark_campaign(
            repo_root,
            store,
            CampaignOptions(
                lock_path=tmp_path / "common.lock",
                routes=("dotnet-optimized", "rust-burn-cpu"),
                sys_root=sys_root,
            ),
            hooks=make_campaign_hooks(
                repo_root,
                blas,
                [],
                forward_exec=_fwd,
                training_hooks=TrainingStageHooks(
                    prepare_plans=make_training_plan_prep(
                        forward_pass_threshold_seconds=600, source_commit=head
                    ),
                    execute_plan=_train,
                ),
            ),
        )
        # Then: the slow route skips training and all summaries pass run-duration export.
        assert trained_routes == ["rust-burn-cpu"]
        train_routes = json.loads(
            (state_root / CAMPAIGN_STATE_FILENAME).read_text(encoding="utf-8")
        )["stages"][STAGE_TRAIN_B16K]["routes"]
        assert (
            train_routes["dotnet-optimized"]["final_outcome"]["status"]
            == "skipped_forward_clause_4b"
        )
        skip_entry = train_routes["dotnet-optimized"]["clause_4b_skip_entry"]
        assert skip_entry["status"] == NOT_ATTEMPTED_AT_THIS_SIZE
        assert "forward_evidence" in skip_entry

        skip_dir = store.root.resolve(strict=True) / "training-route-stops"
        assert any(skip_dir.rglob(f"forward-skip-*{TRAIN_POINT_ID}*.json"))

        # ALL THREE canonical stage summaries pass real export-run-durations sanitization!
        summaries = cast(JsonObject, result["summaries"])
        for stage_key in (STAGE_FORWARD_B1, STAGE_FORWARD_B16K, STAGE_TRAIN_B16K):
            summary_path = Path(str(summaries[stage_key]))
            assert summary_path.is_file()
            sanitized = sanitize_run_duration_summary(load_json(summary_path, "stage summary"))
            assert sanitized["source_commit"] == head
            assert int(str(sanitized["wall_duration_ns"])) > 0


def _bind_owned_forward_orphan(
    repo_root: Path, store: FileStore, dn_plan: str, job_id: str, att_id: str
) -> dict[str, CampaignRoute]:
    selected, _devs = select_campaign_routes(repo_root, routes=("dotnet-optimized",))
    routes_by_id = {route.route_id: route for route in selected}
    handle, _resumed = load_or_init_campaign_state(
        repo_root, store.root.resolve(strict=True) / CAMPAIGN_STATE_FILENAME
    )
    mark_attempt_running(handle, (STAGE_FORWARD_B1, "dotnet-optimized", 1), (dn_plan, None))
    job_doc = next(item for item in store.jobs() if item["job_id"] == job_id)
    bind_running_attempt(
        handle,
        (STAGE_FORWARD_B1, "dotnet-optimized"),
        (job_id, att_id, dn_plan, str(job_doc["plan_sha256"])),
    )
    recover_running_state(store, handle, routes_by_id)
    return routes_by_id


def test_should_track_live_orphan_and_terminal_attempts_when_feeding_watch_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a fixture store, WatchCursor, readiness payload, and TUI WatchSnapshotAssembler.
    repo_root, _head, _sys_root, _blas = create_campaign_fixture_repo(tmp_path)
    state_root = repo_root / "build/state-watch-tui"
    tui_src = str(_REPO_ROOT / "tools/benchmark-tui/src")
    monkeypatch.syspath_prepend(tui_src)
    tui_events = importlib.import_module("kamerton_benchmark_tui.machine_interface.events")
    assembler = cast(_WatchAssemblerLike, tui_events.WatchSnapshotAssembler())
    cursor = WatchCursor()
    readiness: JsonObject = {
        "schema": "kamerton.benchmark-readiness/v1",
        "benchmark_fitness_claim": "none",
        "development_execution_allowed": True,
        "logical_cpu_count": 8,
        "orchestration_only": True,
        "predicate_status": "development_observation_using_recorded_candidates",
        "publication_eligible": False,
        "resource_expectation_status": "not_authenticated_development_plan_hint_diagnostic_only",
        "run_mode": "development",
        "observations": {
            "competing_client_names": [],
            "load": {"load_average_1m_milli": 250, "status": "observed"},
            "mains": {
                "exact_mains_count": 1,
                "online_exact_mains_count": 1,
                "status": "online",
            },
            "memory": {
                "estimated_memory_bytes": None,
                "expectation_status": "not_authenticated_development_plan_hint_diagnostic_only",
                "mem_available_bytes": 16 << 30,
                "status": "sufficient",
            },
            "temperature": {
                "maximum_millicelsius": 50000,
                "status": "observed",
                "zone_count": 1,
            },
        },
        "warnings": [],
    }

    def _poll_snapshot(store: FileStore) -> _WatchSnapshotLike:
        events = cursor.changed_events(watch_events(store, repo_root, readiness))
        assert events
        snapshot: _WatchSnapshotLike | None = None
        for event in events:
            validate_public_document(repo_root, "event.schema.json", event)
            snapshot = assembler.feed(json.dumps(event))
        assert snapshot is not None
        return snapshot

    selected, _devs = select_campaign_routes(repo_root, routes=("dotnet-optimized",))
    dn_plan = expected_point_plan_id(STAGE_FORWARD_B1, selected[0])

    with closing(FileStore(state_root)) as store:
        # When: starting a live attempt, recovering it as an orphan, and finishing a second one.
        job1, att1 = create_store_job_and_attempt(store, dn_plan)
        snap1 = _poll_snapshot(store)
        # Then: watch events and assembled TUI snapshots reflect running, cancelled, and succeeded.
        assert len(snap1.running) == 1 and snap1.running[0].attempt_id == att1
        assert snap1.running[0].execution_state == "interrupted"

        # 2. Recover via campaign state recovery -> owned orphaned cell settled as cancelled!
        _bind_owned_forward_orphan(repo_root, store, dn_plan, job1, att1)
        snap2 = _poll_snapshot(store)
        assert snap2.running == ()
        assert snap2.disposition_of(att1) == "cancelled"

        # 3. Complete a subsequent attempt -> watch emits attempt_terminal succeeded
        stage_bundle_report(store, "bundles/live-2")
        _job2, att2 = create_store_job_and_attempt(
            store, "plan-live-2", terminal_status="succeeded", bundle_rel="bundles/live-2"
        )
        snap3 = _poll_snapshot(store)
        assert snap3.disposition_of(att2) == "succeeded" and job1 != ""
        assembler.finish()
