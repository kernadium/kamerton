"""Two-call route splits, zero-work idempotency, and strict source/plan/bundle binding tests."""

from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path

import pytest
from hardware_limits.campaign_probes_test_support import advance_git_commit
from kamerton_benchmark.benchmark_campaign.coordinator import (
    CampaignOptions,
    run_benchmark_campaign,
)
from kamerton_benchmark.benchmark_campaign.selection import CampaignRoute
from kamerton_benchmark.benchmark_campaign.state import (
    CAMPAIGN_STATE_FILENAME,
    STAGE_FORWARD_B1,
)
from kamerton_benchmark.benchmark_campaign.training_stage import TrainingStageHooks
from kamerton_benchmark.hardware_limits.acquisition import Acquisition
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject
from kamerton_benchmark.storage.store import FileStore

from benchmark_campaign.campaign_test_support import (
    create_campaign_fixture_repo,
    make_campaign_hooks,
    make_forward_entry,
    make_training_entry,
)

_EXPECTED_ONE_ROUTE_ATTEMPTS = 3


def test_should_reuse_completed_routes_and_be_idempotent_when_split_across_calls(
    tmp_path: Path,
) -> None:
    # Given: a fixture repository with hooks tracking probe and forward route executions.
    repo_root, _head, sys_root, blas = create_campaign_fixture_repo(tmp_path)
    state_root = repo_root / "build/state-split-idempotent"
    probe_calls: list[tuple[Acquisition, Path | None]] = []
    fwd_seen: list[str] = []

    with closing(FileStore(state_root)) as store:

        def _fwd(route: CampaignRoute, attempt: int) -> JsonObject:
            fwd_seen.append(route.route_id)
            return make_forward_entry(
                route, store, bundle_rel=f"b/{route.route_id}-{len(fwd_seen)}-{attempt}"
            )

        def _train(route: CampaignRoute, _plan: Path, attempt: int) -> JsonObject:
            return make_training_entry(
                route.route_id, store, bundle_rel=f"t/{route.route_id}-{attempt}"
            )

        hooks = make_campaign_hooks(
            repo_root,
            blas,
            probe_calls,
            forward_exec=_fwd,
            training_hooks=TrainingStageHooks(execute_plan=_train),
        )
        # When: the campaign runs for one route, expands to two routes, and reruns both routes.
        call1 = run_benchmark_campaign(
            repo_root,
            store,
            CampaignOptions(
                lock_path=tmp_path / "common.lock", routes=("dotnet-optimized",), sys_root=sys_root
            ),
            hooks=hooks,
        )
        assert call1["executed_attempts"] == _EXPECTED_ONE_ROUTE_ATTEMPTS

        fwd_seen.clear()
        call2 = run_benchmark_campaign(
            repo_root,
            store,
            CampaignOptions(
                lock_path=tmp_path / "common.lock",
                routes=("dotnet-optimized", "pytorch_cpu_bf16"),
                sys_root=sys_root,
            ),
            hooks=hooks,
        )
        assert fwd_seen == ["pytorch_cpu_bf16", "pytorch_cpu_bf16"]
        assert call2["executed_probe_attempts"] == 0

        call3 = run_benchmark_campaign(
            repo_root,
            store,
            CampaignOptions(
                lock_path=tmp_path / "common.lock",
                routes=("dotnet-optimized", "pytorch_cpu_bf16"),
                sys_root=sys_root,
            ),
            hooks=hooks,
        )
        # Then: the final rerun performs zero work after the split call skipped completed routes.
        assert call3["executed_attempts"] == 0 and call3["executed_probe_attempts"] == 0


def test_should_refuse_campaign_when_bundle_plan_commit_or_checkout_is_invalid(
    tmp_path: Path,
) -> None:
    # Given: a completed campaign state in a Git fixture repository.
    repo_root, _head, sys_root, blas = create_campaign_fixture_repo(tmp_path)
    state_root = repo_root / "build/state-bind-refuse"
    opts = CampaignOptions(
        lock_path=tmp_path / "common.lock", routes=("dotnet-optimized",), sys_root=sys_root
    )

    with closing(FileStore(state_root)) as store:
        hooks = make_campaign_hooks(
            repo_root,
            blas,
            [],
            forward_exec=lambda route, attempt: make_forward_entry(
                route, store, bundle_rel=f"b/{route.route_id}-{attempt}"
            ),
            training_hooks=TrainingStageHooks(
                execute_plan=lambda route, _plan, attempt: make_training_entry(
                    route.route_id, store, bundle_rel=f"t/{route.route_id}-{attempt}"
                )
            ),
        )
        run_benchmark_campaign(repo_root, store, opts, hooks=hooks)

        # When: saved report bytes, plan inputs, source commit, and checkout status are violated.
        state_doc = json.loads((state_root / CAMPAIGN_STATE_FILENAME).read_text(encoding="utf-8"))
        bundle_rel = state_doc["stages"][STAGE_FORWARD_B1]["routes"]["dotnet-optimized"][
            "attempt_1"
        ]["result_bundle"]
        report_file = store.root.resolve(strict=True) / bundle_rel / "report.json"
        original_report = report_file.read_bytes()
        report_file.write_text('{"tampered": true}\n', encoding="utf-8")
        # Then: tampered bundle, plan fingerprint, source commit, and non-Git runs fail closed.
        with pytest.raises(BenchmarkError, match="digest differs"):
            run_benchmark_campaign(repo_root, store, opts, hooks=hooks)
        report_file.write_bytes(original_report)

        profile_path = repo_root / "benchmarks/profiles/network-2-batch1.json"
        original_profile = profile_path.read_bytes()
        profile_path.write_text(original_profile.decode("utf-8") + "\n", encoding="utf-8")
        with pytest.raises(BenchmarkError, match="plan_fingerprint"):
            run_benchmark_campaign(repo_root, store, opts, hooks=hooks)
        profile_path.write_bytes(original_profile)

        advance_git_commit(repo_root, "extra.txt")
        with pytest.raises(BenchmarkError, match="source_commit"):
            run_benchmark_campaign(repo_root, store, opts, hooks=hooks)

    non_git = tmp_path / "non-git"
    non_git.mkdir()
    with (
        closing(FileStore(tmp_path / "non-git-state")) as non_git_store,
        pytest.raises(BenchmarkError, match="verifiable Git checkout"),
    ):
        run_benchmark_campaign(
            non_git,
            non_git_store,
            CampaignOptions(lock_path=tmp_path / "common.lock", routes=("dotnet-optimized",)),
        )
