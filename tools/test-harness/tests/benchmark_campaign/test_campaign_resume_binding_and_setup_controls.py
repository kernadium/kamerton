"""Negative controls for no-op summary identity, input drift, probe retries, and setup isolation."""

from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path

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
from kamerton_benchmark.benchmark_campaign.selection import CampaignRoute
from kamerton_benchmark.benchmark_campaign.state import (
    CAMPAIGN_STATE_FILENAME,
    STAGE_ORDER,
    STAGE_TRAIN_B16K,
)
from kamerton_benchmark.benchmark_campaign.training_stage import TrainingStageHooks
from kamerton_benchmark.hardware_limits.acquisition import Acquisition
from kamerton_benchmark.hardware_limits.campaign_probes import CampaignProbeHooks
from kamerton_benchmark.hardware_limits.errors import AcquisitionError
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, load_json, require_object
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.training_timing.plan_writer import TrainingPlanOptions

from benchmark_campaign.campaign_test_support import (
    create_campaign_fixture_repo,
    make_campaign_hooks,
    make_forward_entry,
    make_training_entry,
    make_training_plan_prep,
)

_MAX_RUNG_ATTEMPTS = 3
_MAX_RUNG_RETRIES = 2
_FAILING_RUNG_SIZE = 2048


def test_should_preserve_summary_bytes_and_run_ids_when_resuming_with_zero_work(
    tmp_path: Path,
) -> None:
    # Given: a completed single-route campaign with baseline summary bytes and run IDs.
    repo_root, _head, sys_root, blas = create_campaign_fixture_repo(tmp_path)
    state_root = repo_root / "build/state-summary-identity"
    seq = [0]

    with closing(FileStore(state_root)) as store:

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
            lock_path=tmp_path / "common.lock",
            routes=("dotnet-optimized",),
            sys_root=sys_root,
        )
        call1 = run_benchmark_campaign(repo_root, store, opts_one, hooks=hooks)
        summaries1 = require_object(call1["summaries"], "summaries1")
        before_bytes: dict[str, bytes] = {}
        before_docs: dict[str, JsonObject] = {}
        for stage_id in STAGE_ORDER:
            path = Path(str(summaries1[stage_id]))
            before_bytes[stage_id] = path.read_bytes()
            doc = load_json(path, stage_id, canonical=True)
            before_docs[stage_id] = doc
            assert isinstance(doc.get("started_at_utc"), str)
            assert isinstance(doc.get("finished_at_utc"), str)
            assert isinstance(doc.get("run_id"), str) and doc["run_id"]

        # When: re-running the completed single-route campaign with no pending work.
        call2 = run_benchmark_campaign(repo_root, store, opts_one, hooks=hooks)
        # Then: summary bytes stay identical and adding a second route preserves run_id.
        assert call2["executed_attempts"] == 0 and call2["executed_probe_attempts"] == 0
        summaries2 = require_object(call2["summaries"], "summaries2")
        for stage_id in STAGE_ORDER:
            path = Path(str(summaries2[stage_id]))
            assert path.read_bytes() == before_bytes[stage_id]

        # Adding a second route preserves run_id, route 1 wall duration, and monotonic stage wall.
        opts_two = CampaignOptions(
            lock_path=tmp_path / "common.lock",
            routes=("dotnet-optimized", "rust-burn-cpu"),
            sys_root=sys_root,
        )
        call3 = run_benchmark_campaign(repo_root, store, opts_two, hooks=hooks)
        summaries3 = require_object(call3["summaries"], "summaries3")
        for stage_id in STAGE_ORDER:
            doc3 = load_json(Path(str(summaries3[stage_id])), stage_id, canonical=True)
            assert doc3["run_id"] == before_docs[stage_id]["run_id"]
            assert int(str(doc3["wall_duration_ns"])) >= int(
                str(before_docs[stage_id]["wall_duration_ns"])
            )


def test_should_refuse_modified_tracked_inputs_when_resuming_campaign(
    tmp_path: Path,
) -> None:
    # Given: a completed single-route campaign in a clean fixture repository.
    repo_root, _head, sys_root, blas = create_campaign_fixture_repo(tmp_path)
    state_root = repo_root / "build/state-plan-dirty"
    opts = CampaignOptions(
        lock_path=tmp_path / "common.lock",
        routes=("dotnet-optimized",),
        sys_root=sys_root,
    )
    seq = [0]

    with closing(FileStore(state_root)) as store:

        def _fwd(route: CampaignRoute, _attempt: int) -> JsonObject:
            seq[0] += 1
            return make_forward_entry(route, store, bundle_rel=f"b/{route.route_id}-{seq[0]}")

        hooks = make_campaign_hooks(
            repo_root,
            blas,
            [],
            forward_exec=_fwd,
            training_hooks=TrainingStageHooks(
                execute_plan=lambda route, _plan, attempt: make_training_entry(
                    route.route_id, store, bundle_rel=f"t/{route.route_id}-{attempt}"
                )
            ),
        )
        run_benchmark_campaign(repo_root, store, opts, hooks=hooks)

        # When: resuming with untracked logs and then with modified tracked plan or fixture files.
        (repo_root / "unrelated-operator-notes.log").write_text("temp log\n", encoding="utf-8")
        (repo_root / "build/extra-output.log").write_text("generated\n", encoding="utf-8")
        clean_resume = run_benchmark_campaign(repo_root, store, opts, hooks=hooks)
        # Then: untracked logs resume with zero work while modified tracked files fail closed.
        assert clean_resume["executed_attempts"] == 0
        assert clean_resume["executed_probe_attempts"] == 0

        # Modifying tracked route template without moving HEAD MUST refuse.
        plan_template = repo_root / "benchmarks/plans/dotnet-optimized-forward-session.json"
        original_template = plan_template.read_bytes()
        plan_template.write_bytes(original_template + b"\n")
        with pytest.raises(BenchmarkError, match="plan_fingerprint"):
            run_benchmark_campaign(repo_root, store, opts, hooks=hooks)
        plan_template.write_bytes(original_template)

        # Modifying another tracked file outside plan_fingerprint without moving HEAD MUST refuse.
        tracked_file = repo_root / "fixture-ready.txt"
        original_tracked = tracked_file.read_bytes()
        tracked_file.write_bytes(original_tracked + b"dirty\n")
        with pytest.raises(BenchmarkError, match="uncommitted tracked changes"):
            run_benchmark_campaign(repo_root, store, opts, hooks=hooks)
        tracked_file.write_bytes(original_tracked)


def _make_failing_2048_probe_hooks(
    tmp_path: Path, repo_root: Path, blas: Path, rung_attempts: dict[str, int]
) -> CampaignProbeHooks:
    def _acquire(plan: Acquisition, _lock: Path | None) -> JsonObject:
        size = int(plan.native_arguments[plan.native_arguments.index("--matrix-rows") + 1])
        tag = f"cpu-fp32-{size}"
        rung_attempts[tag] = rung_attempts.get(tag, 0) + 1
        if size == _FAILING_RUNG_SIZE:
            raise AcquisitionError(
                "persistent synthetic failure",
                receipt={
                    "status": "failed",
                    "outcome": "failed",
                    "guard_failure": None,
                    "exit_code": 2,
                    "publication_eligible": False,
                },
            )
        plan.report.parent.mkdir(parents=True, exist_ok=True)
        plan.report.write_text('{"schema":"stub"}\n', encoding="utf-8")
        return {"status": "success", "exit_code": 0, "publication_eligible": False}

    return CampaignProbeHooks(
        command_runner=make_fake_builder(repo_root, []),
        acquire_fn=_acquire,
        verify_rung_fn=noop_verify,
        blas_search_paths=(blas,),
        gnu_cxx_compiler=make_fake_gnu_cxx(tmp_path),
        cpu_runtime_verifier=lambda _b, _p: None,
    )


def test_should_exhaust_probe_retries_once_when_cpu_rung_persistently_fails(
    tmp_path: Path,
) -> None:
    # Given: a fixture repo whose cpu-fp32-2048 hardware probe persistently fails.
    repo_root, _head, sys_root, blas = create_campaign_fixture_repo(tmp_path)
    state_root = repo_root / "build/state-probe-retries"
    rung_attempts: dict[str, int] = {}
    probe_hooks = _make_failing_2048_probe_hooks(tmp_path, repo_root, blas, rung_attempts)
    opts = CampaignOptions(
        lock_path=tmp_path / "common.lock",
        routes=("dotnet-optimized",),
        sys_root=sys_root,
    )
    seq = [0]

    with closing(FileStore(state_root)) as store:

        def _fwd(route: CampaignRoute, _attempt: int) -> JsonObject:
            seq[0] += 1
            return make_forward_entry(route, store, bundle_rel=f"b/{route.route_id}-{seq[0]}")

        hooks = CampaignHooks(
            probe_hooks=probe_hooks,
            forward_hooks=ForwardStageHooks(execute_attempt=_fwd),
            training_hooks=TrainingStageHooks(
                prepare_plans=make_training_plan_prep(),
                execute_plan=lambda route, _plan, attempt: make_training_entry(
                    route.route_id, store, bundle_rel=f"t/{route.route_id}-{attempt}"
                ),
            ),
        )
        # When: running the campaign and repeating the completed command.
        first = run_benchmark_campaign(repo_root, store, opts, hooks=hooks)
        # Then: cpu-fp32-2048 exhausts both retries once and replay spends zero attempts.
        assert first["stopped_by_operator"] is False
        assert rung_attempts == {
            "cpu-fp32-1024": 1,
            "cpu-fp32-2048": _MAX_RUNG_ATTEMPTS,
            "cpu-fp32-4096": 1,
        }
        probe_state = load_json(
            state_root / "hardware-limits/probes-state.json", "probe state", canonical=True
        )
        rung_2048 = require_object(
            require_object(probe_state["rungs"], "rungs")["cpu-fp32-2048"], "2048"
        )
        assert rung_2048["attempts"] == _MAX_RUNG_ATTEMPTS
        assert rung_2048["retry_count"] == _MAX_RUNG_RETRIES

        # Repeating the completed command MUST spend ZERO additional probes and ZERO attempts!
        second = run_benchmark_campaign(repo_root, store, opts, hooks=hooks)
        assert second["executed_probe_attempts"] == 0
        assert second["executed_attempts"] == 0
        assert rung_attempts["cpu-fp32-2048"] == _MAX_RUNG_ATTEMPTS


def _sequential_forward_exec(store: FileStore) -> ForwardStageHooks:
    seq = [0]

    def _fwd(route: CampaignRoute, _attempt: int) -> JsonObject:
        seq[0] += 1
        return make_forward_entry(route, store, bundle_rel=f"b/{route.route_id}-{seq[0]}")

    return ForwardStageHooks(execute_attempt=_fwd)


def test_should_isolate_and_retry_route_in_pass2_when_training_setup_crashes(
    tmp_path: Path,
) -> None:
    # Given: a two-route campaign where route 1 training setup crashes on pass 1 only.
    repo_root, _head, sys_root, blas = create_campaign_fixture_repo(tmp_path)
    base_prep = make_training_plan_prep()
    opts = CampaignOptions(
        lock_path=tmp_path / "common.lock",
        routes=("dotnet-optimized", "rust-burn-cpu"),
        sys_root=sys_root,
    )
    events: list[str] = []
    dn_prep_calls = [0]
    with closing(FileStore(repo_root / "build/state-setup-retry")) as store:

        def _prep_retry(root: Path, st: FileStore, options: TrainingPlanOptions) -> JsonObject:
            rid = str(options.binding.route_selector)
            if rid == "dotnet-optimized":
                dn_prep_calls[0] += 1
                if dn_prep_calls[0] == 1:
                    events.append("prep-fail:dotnet-optimized")
                    raise BenchmarkError("BENCH_ENGINE_EXIT", "setup crash", exit_status=-11)
                events.append("prep-ok:dotnet-optimized")
            return base_prep(root, st, options)

        def _train(route: CampaignRoute, _plan: Path, attempt: int) -> JsonObject:
            events.append(f"train:{route.route_id}:{attempt}")
            return make_training_entry(
                route.route_id, store, bundle_rel=f"t/{route.route_id}-{attempt}"
            )

        hooks = make_campaign_hooks(
            repo_root,
            blas,
            [],
            forward_exec=_sequential_forward_exec(store).execute_attempt,
            training_hooks=TrainingStageHooks(prepare_plans=_prep_retry, execute_plan=_train),
        )
        # When: running the benchmark campaign across both routes.
        res = run_benchmark_campaign(repo_root, store, opts, hooks=hooks)
        # Then: route 2 trains in pass 1 and route 1 recovers cleanly in pass 2.
        assert res["stopped_by_operator"] is False
        assert events == [
            "prep-fail:dotnet-optimized",
            "train:rust-burn-cpu:1",
            "prep-ok:dotnet-optimized",
            "train:dotnet-optimized:2",
        ]
        state_a = json.loads(
            (repo_root / "build/state-setup-retry" / CAMPAIGN_STATE_FILENAME).read_text("utf-8")
        )
        dn_train = state_a["stages"][STAGE_TRAIN_B16K]["routes"]["dotnet-optimized"]
        assert dn_train["status"] == "finished"
        assert dn_train["attempt_1"]["error_code"] == "BENCH_ENGINE_EXIT"
        assert dn_train["attempt_2"]["status"] == "completed"


def test_should_skip_retry_or_abort_when_training_setup_reports_unsupported_or_fatal(
    tmp_path: Path,
) -> None:
    # Given: a two-route fixture repo with unsupported and fatal training setup hooks.
    repo_root, _head, sys_root, blas = create_campaign_fixture_repo(tmp_path)
    base_prep = make_training_plan_prep()
    opts = CampaignOptions(
        lock_path=tmp_path / "common.lock",
        routes=("dotnet-optimized", "rust-burn-cpu"),
        sys_root=sys_root,
    )
    # BENCH_ENGINE_UNSUPPORTED on route 1 setup -> NO Pass 2 retry, route 2 still trains in Pass 1.
    prep_calls: list[str] = []
    train_calls: list[str] = []
    with closing(FileStore(repo_root / "build/state-setup-unsup")) as store:

        def _prep_unsup(root: Path, st: FileStore, options: TrainingPlanOptions) -> JsonObject:
            rid = str(options.binding.route_selector)
            prep_calls.append(rid)
            if rid == "dotnet-optimized":
                raise BenchmarkError("BENCH_ENGINE_UNSUPPORTED", "unsupported training setup")
            return base_prep(root, st, options)

        def _train_b(route: CampaignRoute, _plan: Path, attempt: int) -> JsonObject:
            train_calls.append(route.route_id)
            return make_training_entry(
                route.route_id, store, bundle_rel=f"t/{route.route_id}-{attempt}"
            )

        hooks_b = make_campaign_hooks(
            repo_root,
            blas,
            [],
            forward_exec=_sequential_forward_exec(store).execute_attempt,
            training_hooks=TrainingStageHooks(prepare_plans=_prep_unsup, execute_plan=_train_b),
        )
        # When: running setup with BENCH_ENGINE_UNSUPPORTED and BENCH_DESCENDANT_CLEANUP.
        run_benchmark_campaign(repo_root, store, opts, hooks=hooks_b)
        # Then: unsupported skips pass 2 retry while fatal cleanup aborts before route 2.
        assert prep_calls == ["dotnet-optimized", "rust-burn-cpu"]
        assert train_calls == ["rust-burn-cpu"]
        state_b = json.loads(
            (repo_root / "build/state-setup-unsup" / CAMPAIGN_STATE_FILENAME).read_text("utf-8")
        )
        dn_b = state_b["stages"][STAGE_TRAIN_B16K]["routes"]["dotnet-optimized"]
        assert dn_b["status"] == "finished" and dn_b["attempt_2"] is None

    # Fatal BENCH_DESCENDANT_CLEANUP aborts immediately without running route 2.
    train_calls_c: list[str] = []
    with closing(FileStore(repo_root / "build/state-setup-fatal")) as store:

        def _prep_fatal(root: Path, st: FileStore, options: TrainingPlanOptions) -> JsonObject:
            if options.binding.route_selector == "dotnet-optimized":
                raise BenchmarkError("BENCH_DESCENDANT_CLEANUP", "leaked child process")
            return base_prep(root, st, options)

        def _train_c(route: CampaignRoute, _plan: Path, attempt: int) -> JsonObject:
            train_calls_c.append(route.route_id)
            return make_training_entry(
                route.route_id, store, bundle_rel=f"t/{route.route_id}-{attempt}"
            )

        hooks_c = make_campaign_hooks(
            repo_root,
            blas,
            [],
            forward_exec=_sequential_forward_exec(store).execute_attempt,
            training_hooks=TrainingStageHooks(prepare_plans=_prep_fatal, execute_plan=_train_c),
        )
        with pytest.raises(BenchmarkError) as exc_c:
            run_benchmark_campaign(repo_root, store, opts, hooks=hooks_c)
        assert exc_c.value.code == "BENCH_DESCENDANT_CLEANUP"
        assert train_calls_c == []
