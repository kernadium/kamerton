"""Durable resume, Pass-1-before-Pass-2 Clause 9, stop boundaries, and binding tests."""

from __future__ import annotations

import json
import os
import signal
import subprocess
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path
from typing import cast

import pytest
from hardware_limits.campaign_probes_test_support import (
    make_fake_builder,
    make_fake_gnu_cxx,
    noop_verify,
)
from kamerton_benchmark.benchmark_campaign.coordinator import (
    CampaignHooks,
    CampaignOptions,
    run_benchmark_campaign,
)
from kamerton_benchmark.benchmark_campaign.forward_stage import ForwardStageHooks
from kamerton_benchmark.benchmark_campaign.recovery import expected_point_plan_id
from kamerton_benchmark.benchmark_campaign.selection import (
    CampaignRoute,
    select_campaign_routes,
)
from kamerton_benchmark.benchmark_campaign.state import (
    CAMPAIGN_STATE_FILENAME,
    STAGE_FORWARD_B1,
    STAGE_FORWARD_B16K,
    STAGE_TRAIN_B16K,
)
from kamerton_benchmark.benchmark_campaign.training_stage import TrainingStageHooks
from kamerton_benchmark.hardware_limits.acquisition import Acquisition
from kamerton_benchmark.hardware_limits.campaign_probe_state import atomic_write_canonical_json
from kamerton_benchmark.hardware_limits.campaign_probes import CampaignProbeHooks
from kamerton_benchmark.hardware_limits.errors import AcquisitionError
from kamerton_benchmark.jsonio import JsonObject, require_object
from kamerton_benchmark.storage.store import FileStore

from benchmark_campaign.campaign_test_support import (
    create_campaign_fixture_repo,
    create_store_job_and_attempt,
    make_campaign_hooks,
    make_forward_entry,
    make_training_entry,
    make_training_plan_prep,
    stage_bundle_report,
)

_EXPECTED_TWO_PASS_CALLS = 2


def test_should_resume_pass1_before_pass2_when_operator_interrupts_pass1(tmp_path: Path) -> None:
    # Given: a three-route campaign where route 2 fails Pass 1 and route 3 interrupts Pass 1.
    repo_root, _head, sys_root, blas = create_campaign_fixture_repo(tmp_path)
    state_root = repo_root / "build/state-pass1-interrupt"
    options = CampaignOptions(
        lock_path=tmp_path / "common.lock",
        routes=("dotnet-optimized", "rust-burn-cpu", "pytorch_cpu_bf16"),
        sys_root=sys_root,
    )
    events: list[tuple[str, int]] = []
    interrupt_once = [True]

    with closing(FileStore(state_root)) as store:

        def _fwd(route: CampaignRoute, attempt: int) -> JsonObject:
            events.append((route.route_id, attempt))
            if (
                route.route_id == "rust-burn-cpu"
                and attempt == 1
                and len(events) == _EXPECTED_TWO_PASS_CALLS
            ):
                return make_forward_entry(
                    route,
                    store,
                    status="failed",
                    details={"error_code": "BENCH_ENGINE_EXIT", "exit_status": -9},
                )
            if route.route_id == "pytorch_cpu_bf16" and interrupt_once[0]:
                interrupt_once[0] = False
                raise KeyboardInterrupt()
            return make_forward_entry(
                route, store, bundle_rel=f"b/{route.route_id}-{len(events)}-{attempt}"
            )

        def _train(route: CampaignRoute, _plan: Path, attempt: int) -> JsonObject:
            return make_training_entry(
                route.route_id, store, bundle_rel=f"t/{route.route_id}-{attempt}"
            )

        # When: the campaign stops on Pass 1 interruption and then resumes.
        first = run_benchmark_campaign(
            repo_root,
            store,
            options,
            hooks=make_campaign_hooks(
                repo_root,
                blas,
                [],
                forward_exec=_fwd,
                training_hooks=TrainingStageHooks(execute_plan=_train),
            ),
        )
        assert first["stopped_by_operator"] is True
        assert events == [("dotnet-optimized", 1), ("rust-burn-cpu", 1), ("pytorch_cpu_bf16", 1)]
        b1_routes = require_object(
            require_object(require_object(first["points"], "points")[STAGE_FORWARD_B1], "b1")[
                "routes"
            ],
            "b1 routes",
        )
        # Operator-interrupted point is NEVER marked failed; Pass 2 has not started yet
        assert (
            require_object(b1_routes["pytorch_cpu_bf16"], "pt")["status"] == "interrupted_pending"
        )
        assert require_object(b1_routes["rust-burn-cpu"], "rb")["status"] == "awaiting_retry"

        # Resume completes interrupted Pass 1 route BEFORE running Pass 2 retry for rust-burn-cpu
        events.clear()
        second = run_benchmark_campaign(
            repo_root,
            store,
            options,
            hooks=make_campaign_hooks(
                repo_root,
                blas,
                [],
                forward_exec=_fwd,
                training_hooks=TrainingStageHooks(execute_plan=_train),
            ),
        )
        # Then: resume finishes the interrupted Pass 1 route before running the Pass 2 retry.
        assert second["stopped_by_operator"] is False
        assert events[:2] == [("pytorch_cpu_bf16", 1), ("rust-burn-cpu", 2)]
        summaries = require_object(second["summaries"], "summaries")
        assert summaries[STAGE_FORWARD_B1] is not None
        assert summaries[STAGE_FORWARD_B16K] is not None
        assert summaries[STAGE_TRAIN_B16K] is not None


def test_should_never_grant_third_attempt_when_stopped_after_pass1_and_during_pass2(
    tmp_path: Path,
) -> None:
    # Given: a campaign with SIGTERM after Pass 1 completion and KeyboardInterrupt in Pass 2.
    repo_root, _head, sys_root, blas = create_campaign_fixture_repo(tmp_path)
    state_root = repo_root / "build/state-pass2-stop"
    options = CampaignOptions(
        lock_path=tmp_path / "common.lock",
        routes=("dotnet-optimized", "rust-burn-cpu", "pytorch_cpu_bf16"),
        sys_root=sys_root,
    )
    calls: list[tuple[str, int]] = []
    sigterm_once = [True]
    interrupt_pass2_once = [True]

    with closing(FileStore(state_root)) as store:

        def _fwd(route: CampaignRoute, attempt: int) -> JsonObject:
            calls.append((route.route_id, attempt))
            if attempt == 1 and route.route_id == "rust-burn-cpu":
                return make_forward_entry(
                    route,
                    store,
                    status="failed",
                    details={"error_code": "BENCH_ENGINE_EXIT", "exit_status": -9},
                )
            if attempt == 1 and route.route_id == "pytorch_cpu_bf16" and sigterm_once[0]:
                # Completed Attempt 1 + SIGTERM stops BEFORE Pass 2 begins
                sigterm_once[0] = False
                os.kill(os.getpid(), signal.SIGTERM)
                return make_forward_entry(
                    route, store, bundle_rel=f"b/{route.route_id}-{len(calls)}"
                )
            if attempt == _EXPECTED_TWO_PASS_CALLS and interrupt_pass2_once[0]:
                interrupt_pass2_once[0] = False
                raise KeyboardInterrupt()
            if attempt == _EXPECTED_TWO_PASS_CALLS and route.route_id == "rust-burn-cpu":
                return make_forward_entry(
                    route,
                    store,
                    status="failed",
                    details={"error_code": "BENCH_ENGINE_EXIT", "exit_status": -9},
                )
            return make_forward_entry(route, store, bundle_rel=f"b/{route.route_id}-{len(calls)}")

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
        # When: the campaign runs through Pass 1 stop, Pass 2 interruption, and final resume.
        # Run 1: Pass 1 completes pytorch_cpu_bf16, admits it, then halts BEFORE Pass 2
        run1 = run_benchmark_campaign(repo_root, store, options, hooks=hooks)
        assert run1["stopped_by_operator"] is True
        assert calls == [("dotnet-optimized", 1), ("rust-burn-cpu", 1), ("pytorch_cpu_bf16", 1)]

        # Run 2: Skips Pass 1 completely, starts Pass 2 for rust-burn-cpu, interrupted mid-Pass 2
        calls.clear()
        run2 = run_benchmark_campaign(repo_root, store, options, hooks=hooks)
        assert run2["stopped_by_operator"] is True
        assert calls == [("rust-burn-cpu", 2)]

        # Run 3: Restarts ONLY rust-burn-cpu Attempt 2 (still crashes -> finished, NO 3rd!)
        calls.clear()
        run3 = run_benchmark_campaign(repo_root, store, options, hooks=hooks)
        # Then: resume restarts only attempt 2 and finishes without granting a third attempt.
        assert calls[:1] == [("rust-burn-cpu", 2)]
        state_doc = json.loads((state_root / CAMPAIGN_STATE_FILENAME).read_text(encoding="utf-8"))
        rb_b1 = state_doc["stages"][STAGE_FORWARD_B1]["routes"]["rust-burn-cpu"]
        assert rb_b1["status"] == "finished"
        assert rb_b1["final_outcome"]["authoritative_attempt"] == _EXPECTED_TWO_PASS_CALLS
        assert len(rb_b1["interrupted_attempts"]) == 1
        assert run3["stopped_by_operator"] is False


def _seed_crash_window_store_and_state(
    repo_root: Path,
    store: FileStore,
    options: CampaignOptions,
    blas: Path,
) -> tuple[Path, str]:
    selected_routes, _devs = select_campaign_routes(repo_root, routes=options.routes)
    by_id = {route.route_id: route for route in selected_routes}
    stage_bundle_report(store, "bundles/cpp-ok", median_ns=1_234_567)
    dn_plan = expected_point_plan_id(STAGE_FORWARD_B1, by_id["dotnet-optimized"])
    rb_plan = expected_point_plan_id(STAGE_FORWARD_B1, by_id["rust-burn-cpu"])
    pt_plan = expected_point_plan_id(STAGE_FORWARD_B1, by_id["pytorch_cpu_bf16"])
    job_ok, att_ok = create_store_job_and_attempt(
        store, dn_plan, terminal_status="succeeded", bundle_rel="bundles/cpp-ok"
    )
    job_oom, att_oom = create_store_job_and_attempt(
        store,
        rb_plan,
        terminal_status="failed",
        error_code="BENCH_ENGINE_OUT_OF_MEMORY",
    )
    job_orphan, att_orphan = create_store_job_and_attempt(store, pt_plan)
    run_benchmark_campaign(
        repo_root,
        store,
        options,
        hooks=make_campaign_hooks(
            repo_root,
            blas,
            [],
            forward_exec=lambda _r, _a: (_ for _ in ()).throw(KeyboardInterrupt()),
        ),
    )
    state_path = store.root.resolve(strict=True) / CAMPAIGN_STATE_FILENAME
    state_doc = json.loads(state_path.read_text(encoding="utf-8"))
    b1_routes = state_doc["stages"][STAGE_FORWARD_B1]["routes"]
    for rid, jid, aid, pid in (
        ("dotnet-optimized", job_ok, att_ok, dn_plan),
        ("rust-burn-cpu", job_oom, att_oom, rb_plan),
        ("pytorch_cpu_bf16", job_orphan, att_orphan, pt_plan),
    ):
        b1_routes[rid] = {
            "route_id": rid,
            "status": "running",
            "attempt_1": None,
            "attempt_2": None,
            "interrupted_attempts": [],
            "final_outcome": None,
            "active_attempt": {
                "attempt_number": 1,
                "stage_id": STAGE_FORWARD_B1,
                "route_id": rid,
                "plan_id": pid,
                "job_id": jid,
                "attempt_id": aid,
            },
        }
    atomic_write_canonical_json(state_path, state_doc)
    return state_path, att_orphan


def test_should_adopt_terminal_attempts_and_settle_orphans_when_resuming_crash_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a crashed campaign state with succeeded, OOM-failed, and orphan running attempts.
    repo_root, _head, sys_root, blas = create_campaign_fixture_repo(tmp_path)
    state_root = repo_root / "build/state-crash-adopt"
    options = CampaignOptions(
        lock_path=tmp_path / "common.lock",
        routes=("dotnet-optimized", "rust-burn-cpu", "pytorch_cpu_bf16"),
        sys_root=sys_root,
    )

    def _checked_adoption(
        _root: Path, _store: FileStore, _bundle: Path, *, allow_identical_replay: bool = False
    ) -> tuple[JsonObject, None]:
        assert allow_identical_replay is True
        return (
            {
                "outcome": "within_tolerance",
                "reason": None,
                "compared_value_count": 1,
                "retained": True,
            },
            None,
        )

    monkeypatch.setattr(
        "kamerton_benchmark.benchmark_campaign.forward_support._run_reference_check",
        _checked_adoption,
    )
    with closing(FileStore(state_root)) as store:
        state_path, att_orphan = _seed_crash_window_store_and_state(repo_root, store, options, blas)
        calls: list[str] = []

        def _fwd(route: CampaignRoute, attempt: int) -> JsonObject:
            calls.append(f"{route.route_id}:{attempt}")
            return make_forward_entry(route, store, bundle_rel=f"b/{route.route_id}-{len(calls)}")

        # When: run_benchmark_campaign resumes and recovers the crash-window store state.
        resumed = run_benchmark_campaign(
            repo_root,
            store,
            options,
            hooks=make_campaign_hooks(
                repo_root,
                blas,
                [],
                forward_exec=_fwd,
                training_hooks=TrainingStageHooks(
                    execute_plan=lambda route, _plan, attempt: make_training_entry(
                        route.route_id, store, bundle_rel=f"t/{route.route_id}-{attempt}"
                    )
                ),
            ),
        )
        # Then: terminal attempts are adopted, orphan settles and restarts, and OOM skips retry.
        assert sorted(cast(list[str], resumed["adopted_running_points"])) == [
            f"{STAGE_FORWARD_B1}:dotnet-optimized",
            f"{STAGE_FORWARD_B1}:rust-burn-cpu",
        ]
        assert resumed["interrupted_restarted_points"] == [f"{STAGE_FORWARD_B1}:pytorch_cpu_bf16"]
        assert store.attempt_is_terminal(att_orphan)
        assert calls[0] == "pytorch_cpu_bf16:1"
        after = json.loads(state_path.read_text(encoding="utf-8"))["stages"][STAGE_FORWARD_B1][
            "routes"
        ]
        assert after["rust-burn-cpu"]["status"] == "finished"
        assert after["rust-burn-cpu"]["attempt_1"]["error_code"] == "BENCH_ENGINE_OUT_OF_MEMORY"
        assert after["rust-burn-cpu"]["attempt_2"] is None


def test_should_halt_before_gpu_check_and_workloads_when_stage1_probe_is_cancelled(
    tmp_path: Path,
) -> None:
    # Given: campaign hooks whose stage-1 probe raises a cancelled AcquisitionError.
    repo_root, _head, sys_root, blas = create_campaign_fixture_repo(tmp_path)
    state_root = repo_root / "build/state-probe-stop"
    gpu_mem_calls: list[str] = []
    fwd_calls: list[str] = []

    def _cancel_probe(_plan: Acquisition, _lock: Path | None) -> JsonObject:
        raise AcquisitionError(
            "cancelled",
            receipt={
                "status": "failed",
                "outcome": "cancelled",
                "guard_failure": None,
                "exit_code": -int(signal.SIGTERM),
                "publication_eligible": False,
            },
        )

    def _unexpected_gpu_mem(argv: Sequence[str], _cwd: Path) -> subprocess.CompletedProcess[str]:
        gpu_mem_calls.append("called")
        return subprocess.CompletedProcess(tuple(argv), 0, "", "")

    def _unexpected_forward(route: CampaignRoute, _attempt: int) -> JsonObject:
        fwd_calls.append(route.route_id)
        return {}

    hooks = CampaignHooks(
        probe_hooks=CampaignProbeHooks(
            command_runner=make_fake_builder(repo_root, []),
            acquire_fn=_cancel_probe,
            verify_rung_fn=noop_verify,
            blas_search_paths=(blas,),
            gnu_cxx_compiler=make_fake_gnu_cxx(tmp_path),
            cpu_runtime_verifier=lambda _b, _p: None,
        ),
        gpu_memory_runner=_unexpected_gpu_mem,
        forward_hooks=ForwardStageHooks(execute_attempt=_unexpected_forward),
        training_hooks=TrainingStageHooks(prepare_plans=make_training_plan_prep()),
    )
    # When: run_benchmark_campaign executes stage 1 with the cancelled probe.
    with closing(FileStore(state_root)) as store:
        result = run_benchmark_campaign(
            repo_root,
            store,
            CampaignOptions(
                lock_path=tmp_path / "common.lock",
                routes=("dotnet-optimized", "cpp-hip"),
                sys_root=sys_root,
            ),
            hooks=hooks,
        )
    # Then: the campaign stops cleanly with zero attempts and skips GPU check and workloads.
    assert result["stopped_by_operator"] is True
    assert result["executed_attempts"] == 0
    assert gpu_mem_calls == [] and fwd_calls == []
