"""Tests for untimed workload-specific training tuning fills and correctness-plan derivation."""

from __future__ import annotations

import json
import os
from contextlib import closing
from pathlib import Path

import pytest
from kamerton_benchmark.benchmark_campaign.selection import select_campaign_routes
from kamerton_benchmark.benchmark_campaign.training_plans import training_tuning_env
from kamerton_benchmark.benchmark_campaign.training_support import make_default_training_executor
from kamerton_benchmark.benchmark_campaign.training_tuning import (
    TRAINING_FILL_RECEIPT_FILENAME,
    TRAINING_FILLS_DIRECTORY,
    run_training_tuning_fill,
)
from kamerton_benchmark.forward_session import derive_correctness_plan_document
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    sha256_bytes,
)
from kamerton_benchmark.models import load_plan
from kamerton_benchmark.publication.same_computation import (
    PHASE_VARIABLE,
    STORE_VARIABLE,
    tuning_choices,
)
from kamerton_benchmark.publication.tuning_phase import FILL_RECORD
from kamerton_benchmark.route_runner import tuning as route_tuning
from kamerton_benchmark.route_runner.tuning import (
    WorkloadFillScope,
    route_workload_key,
    scoped_tuning_environment,
    training_workload_key,
    tuning_store_populated,
)
from kamerton_benchmark.route_runner.tuning_markers import record_filled_workload
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.training_timing.runner_support import training_retry_trigger

from benchmark_campaign.campaign_test_support import create_campaign_fixture_repo
from benchmark_campaign.training_tuning_test_support import (
    REPO_ROOT,
    stage_runtime,
    stage_scored_training_bundle,
    write_jax_fusion,
    write_real_training_plan,
)


def test_should_run_untimed_jax_training_fill_when_store_only_has_forward_fill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a JAX tuning store filled for forward_b16k (not training) and a real training plan.
    monkeypatch.delenv("XLA_FLAGS", raising=False)
    repo_root, _head, _sys_root, _blas = create_campaign_fixture_repo(tmp_path)
    jax_route = select_campaign_routes(repo_root, routes=("python-jax-gpu",))[0][0]
    plan_path, plan_doc = write_real_training_plan(repo_root, jax_route)
    state_root = repo_root / "build/state-jax-train-fill"
    tuning_store = state_root / "tuning"
    write_jax_fusion(tuning_store, "a" * 64, "forward_b16k.pb")
    fwd_key = route_workload_key(
        REPO_ROOT,
        Path("benchmarks/plans/python-jax-gpu-forward-session.json"),
        Path("benchmarks/profiles/network-1-batch16384.json"),
    )
    record_filled_workload(
        tuning_store,
        ("jax-autotune",),
        xla=True,
        scope=WorkloadFillScope("python-jax-gpu", fwd_key),
    )
    train_key = training_workload_key(plan_doc)
    assert train_key != fwd_key
    observed: list[tuple[str, str | None, str]] = []

    def fake_execute(
        root: Path,
        target_store: FileStore,
        target_plan: Path,
        *,
        retry_when_busy: bool,
        dispatch: object = None,
    ) -> JsonObject:
        del retry_when_busy, dispatch
        loaded = load_plan(root, target_plan)
        observed.append((loaded.report_kind, os.environ.get(PHASE_VARIABLE), target_plan.name))
        if loaded.report_kind == "correctness":
            assert "state_retention" not in loaded.measurement_parameters
            write_jax_fusion(tuning_store, "a" * 64, "train_wrapped_convert.pb")
            receipt_dir = target_store.root / "work/job-fill/runtime-recheck"
            receipt_dir.mkdir(parents=True, exist_ok=True)
            (receipt_dir / FILL_RECORD).write_bytes(canonical_json_bytes({"schema": "fill"}))
            raise BenchmarkError("BENCH_TUNING_FILL", "untimed JAX training fill complete")
        return stage_scored_training_bundle(
            target_store, f"results/job-1/cell/result-{len(observed)}", jax_route, tuning_store
        )

    monkeypatch.setattr(route_tuning, "execute_plan_in_store", fake_execute)

    # When: running Attempt 1 (cold fill -> replay) and Attempt 2 (reusing completed fixed receipt).
    with closing(FileStore(state_root)) as store:
        rt = stage_runtime(repo_root, store)
        executor = make_default_training_executor(rt, "p" * 64, tuning_store)
        env_store, env_phase = training_tuning_env(jax_route, tuning_store)
        with scoped_tuning_environment(env_store, env_phase):
            first = executor(jax_route, plan_path, 1, "req-1")
            second = executor(jax_route, plan_path, 2, "req-2")

    # Then: Attempt 1 filled untimed then replayed; Attempt 2 reused the single fixed receipt.
    assert first["status"] == "completed" and first["outcome"] == "scored"
    assert second["status"] == "completed" and second["outcome"] == "scored"
    assert observed == [
        ("correctness", "tuning", f"{plan_path.stem}-correctness.json"),
        ("benchmark", "replay", plan_path.name),
        ("benchmark", "replay", plan_path.name),
    ]
    assert tuning_store_populated(
        tuning_store,
        ("jax-autotune",),
        xla=True,
        scope=WorkloadFillScope("python-jax-gpu", train_key),
    )
    receipts = sorted((state_root / TRAINING_FILLS_DIRECTORY).rglob(TRAINING_FILL_RECEIPT_FILENAME))
    assert len(receipts) == 1
    expected_rel = receipts[0].relative_to(state_root).as_posix()
    assert first["training_fill_receipt"] == expected_rel
    assert second["training_fill_receipt"] == expected_rel
    completed = load_json(receipts[0], "training fill receipt", canonical=True)
    assert completed["status"] == "completed"
    assert completed["fill_status"] == "completed"
    assert completed["workload_key"] == train_key
    assert completed["store_digest_changed"] is True
    assert completed["attempt_numbers"] == [1]
    assert completed["tuning_fill_record"] is not None


@pytest.mark.parametrize(
    ("route_id", "prefill_kind"),
    (
        pytest.param("python-jax-gpu", "jax-forward-only", id="jax-preexisting-forward-files"),
        pytest.param("python-triton-gpu", "triton-unrelated", id="triton-preexisting-unrelated"),
    ),
)
def test_should_refuse_preexisting_unrelated_files_when_training_fill_writes_no_new_choices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route_id: str, prefill_kind: str
) -> None:
    # Given: a tuning store holding unrelated/forward files and a no-op training fill.
    monkeypatch.delenv("XLA_FLAGS", raising=False)
    repo_root, _head, _sys_root, _blas = create_campaign_fixture_repo(tmp_path)
    route = select_campaign_routes(repo_root, routes=(route_id,))[0][0]
    plan_path, plan_doc = write_real_training_plan(repo_root, route)
    state_root = repo_root / f"build/state-prefill-{route_id}"
    tuning_store = state_root / "tuning"
    if prefill_kind == "jax-forward-only":
        write_jax_fusion(tuning_store, "a" * 64, "forward_only.pb")
    else:
        triton_file = tuning_store / "triton-tile-choices/forward-only.json"
        triton_file.parent.mkdir(parents=True, exist_ok=True)
        triton_file.write_text('{"choices":{"forward":true}}\n', encoding="utf-8")
    measured_launched = False

    def fake_execute(
        root: Path,
        _store: FileStore,
        target_plan: Path,
        *,
        retry_when_busy: bool,
        dispatch: object = None,
    ) -> JsonObject:
        nonlocal measured_launched
        del retry_when_busy, dispatch
        if load_plan(root, target_plan).report_kind == "correctness":
            if route.reads_tuning_phase:
                raise BenchmarkError("BENCH_TUNING_FILL", "no new choices written")
            return {"result_bundles": []}
        measured_launched = True
        return {"result_bundles": []}

    monkeypatch.setattr(route_tuning, "execute_plan_in_store", fake_execute)

    # When: running training against the pre-filled store while the fill writes zero new choices.
    with closing(FileStore(state_root)) as store:
        rt = stage_runtime(repo_root, store)
        executor = make_default_training_executor(rt, "p" * 64, tuning_store)
        env_store, env_phase = training_tuning_env(route, tuning_store)
        with scoped_tuning_environment(env_store, env_phase):
            entry = executor(route, plan_path, 1, "req-prefill")
        retry_trigger = training_retry_trigger(store, entry)

    # Then: pre-existing files fail closed with BENCH_TUNING_FILL_EMPTY and started receipt linked.
    assert entry["status"] == "failed" and entry["error_code"] == "BENCH_TUNING_FILL_EMPTY"
    assert measured_launched is False and retry_trigger == "failed_setup"
    receipt_rel = entry["training_fill_receipt"]
    assert isinstance(receipt_rel, str)
    receipt = load_json(state_root / receipt_rel, "started receipt", canonical=True)
    assert receipt["status"] == "started" and receipt["initial_before_populated"] is True
    assert not tuning_store_populated(
        tuning_store,
        route.tuning_roots,
        xla=route.reads_tuning_phase,
        scope=WorkloadFillScope(route.route_id, training_workload_key(plan_doc)),
    )


def test_should_scope_triton_fill_switch_to_untimed_fill_when_running_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a cold Triton tuning store and a real Triton training plan.
    monkeypatch.delenv("KAMERTON_TRITON_TILE_TUNING", raising=False)
    repo_root, _head, _sys_root, _blas = create_campaign_fixture_repo(tmp_path)
    triton_route = select_campaign_routes(repo_root, routes=("python-triton-gpu",))[0][0]
    plan_path, _plan_doc = write_real_training_plan(repo_root, triton_route)
    state_root = repo_root / "build/state-triton-train"
    tuning_store = state_root / "tuning"
    seen: list[tuple[str, str | None]] = []

    def fake_execute(
        root: Path,
        target_store: FileStore,
        target_plan: Path,
        *,
        retry_when_busy: bool,
        dispatch: object = None,
    ) -> JsonObject:
        del retry_when_busy, dispatch
        loaded = load_plan(root, target_plan)
        seen.append((loaded.report_kind, os.environ.get("KAMERTON_TRITON_TILE_TUNING")))
        if loaded.report_kind == "correctness":
            choices_file = tuning_store / "triton-tile-choices/machine.json"
            choices_file.parent.mkdir(parents=True, exist_ok=True)
            choices_file.write_text('{"choices":{"train_dW":true}}\n', encoding="utf-8")
            raise BenchmarkError("BENCH_TUNING_CHOICES_CHANGED", "tile choices saved")
        return stage_scored_training_bundle(
            target_store, "results/job-1/cell/result-triton", triton_route, tuning_store
        )

    monkeypatch.setattr(route_tuning, "execute_plan_in_store", fake_execute)

    # When: running the Triton training executor on the cold store.
    with closing(FileStore(state_root)) as store:
        rt = stage_runtime(repo_root, store)
        executor = make_default_training_executor(rt, "p" * 64, tuning_store)
        env_store, env_phase = training_tuning_env(triton_route, tuning_store)
        with scoped_tuning_environment(env_store, env_phase):
            entry = executor(triton_route, plan_path, 1, "req-triton")

    # Then: KAMERTON_TRITON_TILE_TUNING=1 applied untimed only and was unset for measured replay.
    assert entry["status"] == "completed"
    assert isinstance(entry["training_fill_receipt"], str)
    assert seen == [("correctness", "1"), ("benchmark", None)]
    assert "KAMERTON_TRITON_TILE_TUNING" not in os.environ


def test_should_skip_fill_for_untuned_routes_and_reactant_level_zero_when_checking_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an untuned CPU route and a Reactant level-0 GPU store with zero fill launches allowed.
    repo_root, _head, _sys_root, _blas = create_campaign_fixture_repo(tmp_path)
    routes = select_campaign_routes(repo_root, routes=("dotnet-optimized", "julia-gpu"))[0]
    by_id = {route.route_id: route for route in routes}
    dotnet_plan, _ = write_real_training_plan(repo_root, by_id["dotnet-optimized"])
    julia_plan, _ = write_real_training_plan(repo_root, by_id["julia-gpu"])
    state_root = repo_root / "build/state-skip-fill"
    tuning_store = state_root / "tuning"
    ctx_dir = tuning_store / "reactant-autotune/device-contexts/ctx-0"
    ctx_dir.mkdir(parents=True)
    (ctx_dir / "context.json").write_text(json.dumps({"autotune_level": "0"}), encoding="utf-8")

    def forbid_execute(*_args: object, **_kwargs: object) -> JsonObject:
        raise AssertionError("fill execution must not run for untuned or level-0 routes")

    monkeypatch.setattr(route_tuning, "execute_plan_in_store", forbid_execute)

    # When: running training tuning fill preparation for dotnet-optimized and level-0 julia-gpu.
    with closing(FileStore(state_root)) as store:
        rt = stage_runtime(repo_root, store)
        dotnet_outcome = run_training_tuning_fill(
            rt, by_id["dotnet-optimized"], dotnet_plan, tuning_store, attempt_number=1
        )
        julia_outcome = run_training_tuning_fill(
            rt, by_id["julia-gpu"], julia_plan, tuning_store, attempt_number=1
        )

    # Then: dotnet is not_applicable, level-0 Reactant is already_populated with completed receipt.
    assert dotnet_outcome.status == "not_applicable" and dotnet_outcome.receipt_path is None
    assert julia_outcome.status == "already_populated" and julia_outcome.receipt_path is not None
    expected_manifest = tuning_choices(("reactant-autotune",), {STORE_VARIABLE: str(tuning_store)})
    assert julia_outcome.expected_tuning_choices_sha256 == sha256_bytes(
        canonical_json_bytes(expected_manifest)
    )
    julia_receipt = load_json(julia_outcome.receipt_path, "julia receipt", canonical=True)
    assert julia_receipt["status"] == "completed"
    assert julia_receipt["fill_status"] == "already_populated"


def test_should_require_state_retention_when_deriving_correctness_plan_document() -> None:
    # Given: a timed plan document lacking measurement_parameters.state_retention.
    timed: JsonObject = {
        "plan_id": "sample-plan",
        "report_kind": "benchmark",
        "measurement_parameters": {},
    }

    # When: deriving the correctness plan document via the shared helper.
    with pytest.raises(BenchmarkError) as exc_info:
        derive_correctness_plan_document(timed)

    # Then: strict derivation refuses timed plans lacking state_retention with BenchmarkError.
    assert exc_info.value.code == "BENCH_PLAN_PARAMETERS"
