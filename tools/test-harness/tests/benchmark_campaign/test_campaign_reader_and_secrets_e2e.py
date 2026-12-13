"""Real results-page reader, hardware-probe-evidence, secret-stripping, and TUI watch E2E tests."""

from __future__ import annotations

import importlib
import json
import shutil
from contextlib import closing
from pathlib import Path
from typing import Protocol, cast

import pytest
from hardware_limits.hardware_limits_e2e_support import STRIX_CPU
from kamerton_benchmark.benchmark_campaign.coordinator import (
    CampaignHooks,
    CampaignOptions,
    run_benchmark_campaign,
)
from kamerton_benchmark.benchmark_campaign.export_helpers import HARDWARE_PROBE_EVIDENCE_FILENAME
from kamerton_benchmark.benchmark_campaign.forward_stage import ForwardStageHooks
from kamerton_benchmark.benchmark_campaign.recovery import expected_point_plan_id
from kamerton_benchmark.benchmark_campaign.selection import CampaignRoute, select_campaign_routes
from kamerton_benchmark.benchmark_campaign.state import (
    CAMPAIGN_STATE_FILENAME,
    STAGE_TRAIN_B16K,
    bind_running_attempt,
    load_or_init_campaign_state,
    mark_attempt_running,
    save_campaign_state,
)
from kamerton_benchmark.benchmark_campaign.training_stage import (
    TRAIN_POINT_ID,
    TrainingStageHooks,
)
from kamerton_benchmark.hardware_limits.campaign_probes import CampaignProbeHooks
from kamerton_benchmark.jsonio import JsonObject, require_object
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.storage.watch import WatchCursor, watch_events
from kamerton_quality.docs_site.results import ResultsPin, read_preview_results
from kamerton_quality.docs_site.results.hardware_binding import load_results_hardware_context
from publication.publication_cli_support import build_real_bundle_with_planted_secrets

from benchmark_campaign.campaign_test_support import (
    TEST_MACHINE_IDENTITY,
    create_store_job_and_attempt,
    make_forward_entry,
    make_training_entry,
    make_training_plan_prep,
)
from benchmark_campaign.e2e_bundle_support import (
    FWD_B1_PROFILE,
    FWD_B16K_PROFILE,
    ExportableBundleSpec,
    commit_results_checkout,
    entry_for_staged_forward,
    entry_for_staged_training,
    git_tree_id,
    install_e2e_bundle_verifier,
    make_verified_cpu_probe_hooks,
    stage_exportable_bundle,
)

_REPO_ROOT = Path(__file__).resolve().parents[4]
_SLOW_MEDIAN_NS = 700_000_000_000
_FOUR_ROUTE_ROW_COUNT = 12
_BATCH16K_STAGE_NUM = 2
_UNAUTH_EXPECTATION = "not_authenticated_development_plan_hint_diagnostic_only"


class _TuiSnapshotLike(Protocol):
    running: tuple[object, ...]

    def disposition_of(self, attempt_id: str) -> str | None: ...


class _TuiAssemblerLike(Protocol):
    def feed(self, line: str) -> _TuiSnapshotLike | None: ...

    def finish(self) -> None: ...


def _mixed_train_entry(
    repo_root: Path,
    store: FileStore,
    route: CampaignRoute,
    attempt: int,
    binding: tuple[str, str, JsonObject],
) -> JsonObject:
    head, tree, power_policy = binding
    if route.route_id == "rust-burn-cpu":
        return make_training_entry(
            route.route_id,
            store,
            status="failed",
            details={"error_code": "BENCH_ENGINE_OUT_OF_MEMORY"},
        )
    if route.route_id == "pytorch_cpu_bf16":
        return make_training_entry(
            route.route_id,
            store,
            status="failed",
            details={"error_code": "BENCH_ENGINE_FAILED"},
        )
    bundle_rel = f"bundles/mixed-train-{route.route_id}-a{attempt}"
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
            power_policy=power_policy,
        ),
    )
    return entry_for_staged_training(route.route_id, store, bundle_rel)


def _build_mixed_outcome_hooks(
    repo_root: Path, store: FileStore, head: str, tree: str, power_policy: JsonObject
) -> tuple[ForwardStageHooks, TrainingStageHooks]:
    fwd_stage: dict[str, int] = {}
    rust_crashed = [False]

    def _fwd(route: CampaignRoute, attempt: int) -> JsonObject:
        if route.route_id == "rust-burn-cpu" and attempt == 1 and not rust_crashed[0]:
            rust_crashed[0] = True
            return make_forward_entry(
                route,
                store,
                status="failed",
                details={"error_code": "BENCH_ENGINE_EXIT", "exit_status": -9},
            )
        stage_num = fwd_stage.get(route.route_id, 0) + 1
        fwd_stage[route.route_id] = stage_num
        profile = FWD_B1_PROFILE if stage_num == 1 else FWD_B16K_PROFILE
        median = (
            _SLOW_MEDIAN_NS
            if (route.route_id == "dotnet-optimized" and stage_num == _BATCH16K_STAGE_NUM)
            else 3_456_000
        )
        failed_fit = route.route_id == "dotnet-educational" and stage_num == 1
        bundle_rel = f"bundles/mixed-fwd-{route.route_id}-{stage_num}-a{attempt}"
        stage_exportable_bundle(
            repo_root,
            store,
            ExportableBundleSpec(
                route,
                bundle_rel,
                profile,
                "forward",
                head,
                tree,
                median_ns=median,
                failed_fitness=failed_fit,
                torch_version="2.7.0+rocm10.2.0" if route.route_id == "pytorch_cpu_bf16" else None,
                power_policy=power_policy,
            ),
        )
        return entry_for_staged_forward(route, store, bundle_rel, median_ns=median)

    return (
        ForwardStageHooks(execute_attempt=_fwd),
        TrainingStageHooks(
            prepare_plans=make_training_plan_prep(
                forward_pass_threshold_seconds=600,
                source_commit=head,
                machine_identity={**TEST_MACHINE_IDENTITY, "cpu_model_names": [STRIX_CPU]},
                use_public_plan_id=True,
            ),
            execute_plan=lambda route, _plan, attempt: _mixed_train_entry(
                repo_root, store, route, attempt, (head, tree, power_policy)
            ),
        ),
    )


def _assert_mixed_preview_rows(
    repo_root: Path,
    export_dir: Path,
    results_commit: str,
    head: str,
    evidence_path: Path,
) -> None:
    hw_ctx = load_results_hardware_context(
        repo_root,
        expected_revision=results_commit,
        hardware_device_id="strix-halo",
        hardware_limits_path=evidence_path,
    )
    assert hw_ctx.device_id == "strix-halo" and hw_ctx.target_cache_bytes is not None
    assert hw_ctx.target_cache_bytes["CPU"] is not None
    preview = read_preview_results(
        repo_root,
        ResultsPin(
            checkout=export_dir,
            revision=results_commit,
            public_source_revision=head,
            hardware_device_id="strix-halo",
            hardware_limits_path=evidence_path,
        ),
        requirement="partial",
    )
    by_route_profile = {
        (row.reproduction.route, row.identity.profile_id): row for row in preview.rows
    }
    assert by_route_profile[("dotnet-optimized", FWD_B1_PROFILE)].status == "preview"
    assert by_route_profile[("dotnet-optimized", TRAIN_POINT_ID)].status == "did_not_run"
    assert (
        "not attempted at this size"
        in by_route_profile[("dotnet-optimized", TRAIN_POINT_ID)].display
    )
    assert by_route_profile[("rust-burn-cpu", FWD_B1_PROFILE)].status == "preview"
    assert by_route_profile[("rust-burn-cpu", TRAIN_POINT_ID)].status == "did_not_run"
    assert "out of memory" in by_route_profile[("rust-burn-cpu", TRAIN_POINT_ID)].display.casefold()
    assert by_route_profile[("dotnet-educational", FWD_B1_PROFILE)].status == "ran_unusable"
    assert by_route_profile[("dotnet-educational", TRAIN_POINT_ID)].status == "preview"
    pt_b1 = by_route_profile[("pytorch_cpu_bf16", FWD_B1_PROFILE)]
    assert pt_b1.status == "preview" and pt_b1.reproduction.runtime == "PyTorch 2.7.0 (eager)"
    pt_train = by_route_profile[("pytorch_cpu_bf16", TRAIN_POINT_ID)]
    assert pt_train.status == "did_not_run" and pt_train.reproduction.runtime is None
    assert preview.run_durations is not None
    assert {entry.route_id for entry in preview.run_durations.engine_durations} == {
        "dotnet-optimized",
        "rust-burn-cpu",
        "dotnet-educational",
        "pytorch_cpu_bf16",
    }


def test_should_read_mixed_outcomes_durations_and_probe_evidence_when_exporting_e2e(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a four-route CPU campaign fixture producing mixed outcomes and probe evidence.
    install_e2e_bundle_verifier(monkeypatch)
    repo_root, head, sys_root, power, probe_hooks = make_verified_cpu_probe_hooks(tmp_path)
    tree = git_tree_id(repo_root)
    state_root = repo_root / "build/e2e-reader"
    export_dir = tmp_path / "results-repo"
    device_spec = repo_root / "benchmarks/hardware/devices/strix-halo.json"
    selected = ("dotnet-optimized", "rust-burn-cpu", "dotnet-educational", "pytorch_cpu_bf16")

    with closing(FileStore(state_root)) as store:
        fwd_hooks, train_hooks = _build_mixed_outcome_hooks(repo_root, store, head, tree, power)
        hooks = CampaignHooks(
            probe_hooks=probe_hooks, forward_hooks=fwd_hooks, training_hooks=train_hooks
        )
        base_opts = CampaignOptions(
            lock_path=tmp_path / "common.lock",
            routes=selected,
            hardware_device=device_spec,
            output_directory=export_dir,
            machine_class="laptop",
            power_mode="performance",
            sys_root=sys_root,
        )
        # When: the campaign exports, commits results, and re-runs with --results-commit.
        first = run_benchmark_campaign(repo_root, store, base_opts, hooks=hooks)
        assert first["stopped_by_operator"] is False
        assert require_object(first["exports"], "exports")["exported_rows"] == _FOUR_ROUTE_ROW_COUNT
        results_commit = commit_results_checkout(export_dir)
        # Re-run with --results-commit emits portable hardware-probe-evidence.json (zero work).
        ev_opts = CampaignOptions(
            lock_path=tmp_path / "common.lock",
            routes=selected,
            hardware_device=device_spec,
            output_directory=export_dir,
            machine_class="laptop",
            power_mode="performance",
            results_commit=results_commit,
            sys_root=sys_root,
        )
        second = run_benchmark_campaign(repo_root, store, ev_opts, hooks=hooks)
        assert second["executed_attempts"] == 0 and second["executed_probe_attempts"] == 0
        evidence_path = Path(
            str(require_object(second["exports"], "exports2")["hardware_probe_evidence_path"])
        )
        # Then: portable probe evidence is emitted and the real preview reader validates all rows.
        assert evidence_path.name == HARDWARE_PROBE_EVIDENCE_FILENAME and evidence_path.is_file()

    _assert_mixed_preview_rows(repo_root, export_dir, results_commit, head, evidence_path)


def _sample_readiness() -> JsonObject:
    return {
        "schema": "kamerton.benchmark-readiness/v1",
        "benchmark_fitness_claim": "none",
        "development_execution_allowed": True,
        "logical_cpu_count": 8,
        "orchestration_only": True,
        "predicate_status": "development_observation_using_recorded_candidates",
        "publication_eligible": False,
        "resource_expectation_status": _UNAUTH_EXPECTATION,
        "run_mode": "development",
        "observations": {
            "competing_client_names": [],
            "load": {"load_average_1m_milli": 100, "status": "observed"},
            "mains": {"exact_mains_count": 1, "online_exact_mains_count": 1, "status": "online"},
            "memory": {
                "estimated_memory_bytes": None,
                "expectation_status": _UNAUTH_EXPECTATION,
                "mem_available_bytes": 16 << 30,
                "status": "sufficient",
            },
            "temperature": {"maximum_millicelsius": 45000, "status": "observed", "zone_count": 1},
        },
        "warnings": [],
    }


def _assert_zero_secrets_and_preview_train(
    repo_root: Path, export_dir: Path, secrets: tuple[str, ...], head: str
) -> None:
    exported_texts = [
        path.read_text(encoding="utf-8")
        for subdir in ("results", "run-durations")
        for path in sorted((export_dir / subdir).glob("*.json"))
    ]
    assert exported_texts
    for secret in secrets:
        assert all(secret not in text for text in exported_texts)
    results_commit = commit_results_checkout(export_dir)
    preview = read_preview_results(
        repo_root,
        ResultsPin(checkout=export_dir, revision=results_commit, public_source_revision=head),
        requirement="partial",
    )
    train_row = next(
        row
        for row in preview.rows
        if row.reproduction.route == "dotnet-educational"
        and row.identity.profile_id == TRAIN_POINT_ID
    )
    assert train_row.status == "preview" and train_row.median_ns is not None


def _seed_owned_training_orphan(repo_root: Path, store: FileStore) -> str:
    selected_ed, _devs = select_campaign_routes(repo_root, routes=("dotnet-educational",))
    ed_train_plan = expected_point_plan_id(STAGE_TRAIN_B16K, selected_ed[0])
    job_id, att_id = create_store_job_and_attempt(store, ed_train_plan)
    job_doc = next(item for item in store.jobs() if item["job_id"] == job_id)
    handle, _resumed = load_or_init_campaign_state(
        repo_root, store.root.resolve(strict=True) / CAMPAIGN_STATE_FILENAME
    )
    handle.state["batch1_canary_verified"] = True
    handle.state["batch1_canary_route_id"] = "dotnet-optimized"
    save_campaign_state(handle.path, handle.state)
    mark_attempt_running(handle, (STAGE_TRAIN_B16K, "dotnet-educational", 1), (ed_train_plan, None))
    bind_running_attempt(
        handle,
        (STAGE_TRAIN_B16K, "dotnet-educational"),
        (job_id, att_id, ed_train_plan, str(job_doc["plan_sha256"])),
    )
    return att_id


def test_should_strip_secrets_and_update_tui_watch_when_exporting_real_standin_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a real stand-in bundle containing planted secrets and a seeded running orphan.
    standin_root = tmp_path / "real-standin"
    standin_root.mkdir()
    repo_root, real_bundle, secrets, head, _tree = build_real_bundle_with_planted_secrets(
        standin_root, monkeypatch
    )
    shutil.copy2(
        _REPO_ROOT / "spec/julia-package-layout.json",
        repo_root / "spec/julia-package-layout.json",
    )
    sys_root = tmp_path / "empty-sys"
    sys_root.mkdir()
    export_dir = tmp_path / "real-out"
    state_root = repo_root / "build/benchmark"
    rel_bundle = real_bundle.relative_to(state_root).as_posix()

    monkeypatch.syspath_prepend(str(_REPO_ROOT / "tools/benchmark-tui/src"))
    tui_events = importlib.import_module("kamerton_benchmark_tui.machine_interface.events")
    assembler = cast(_TuiAssemblerLike, tui_events.WatchSnapshotAssembler())
    cursor = WatchCursor()
    readiness = _sample_readiness()

    with closing(FileStore(state_root)) as store:
        att_id = _seed_owned_training_orphan(repo_root, store)
        snap1: _TuiSnapshotLike | None = None
        for event in cursor.changed_events(watch_events(store, repo_root, readiness)):
            snap1 = assembler.feed(json.dumps(event))
        assert snap1 is not None and len(snap1.running) == 1

        # When: the campaign runs zero-mock export of the real stand-in training bundle.
        result = run_benchmark_campaign(
            repo_root,
            store,
            CampaignOptions(
                lock_path=tmp_path / "common.lock",
                routes=("dotnet-educational",),
                output_directory=export_dir,
                machine_class="laptop",
                power_mode="performance",
                sys_root=sys_root,
            ),
            hooks=CampaignHooks(
                probe_hooks=CampaignProbeHooks(blas_search_paths=()),
                forward_hooks=ForwardStageHooks(
                    execute_attempt=lambda route, _attempt: make_forward_entry(
                        route,
                        store,
                        status="failed",
                        details={"error_code": "BENCH_ENGINE_UNSUPPORTED"},
                    )
                ),
                training_hooks=TrainingStageHooks(
                    prepare_plans=make_training_plan_prep(),
                    execute_plan=lambda route, _plan, _attempt: {
                        "point_id": TRAIN_POINT_ID,
                        "plan_id": f"{route.route_id}-training-{TRAIN_POINT_ID}",
                        "status": "completed",
                        "outcome": "reached_target_accuracy",
                        "reason": None,
                        "result_bundle": rel_bundle,
                        "error_code": None,
                        "wall_duration_ns": 300_000_000,
                    },
                ),
            ),
        )
        # Then: the orphan settles as cancelled, secrets are stripped, and preview reads the row.
        assert result["stopped_by_operator"] is False
        snap2: _TuiSnapshotLike | None = None
        for event in cursor.changed_events(watch_events(store, repo_root, readiness)):
            snap2 = assembler.feed(json.dumps(event))
        assert (
            snap2 is not None
            and snap2.running == ()
            and snap2.disposition_of(att_id) == "cancelled"
        )
        assembler.finish()

    _assert_zero_secrets_and_preview_train(repo_root, export_dir, secrets, head)
