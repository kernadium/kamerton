"""Tests for interrupted training fill recovery, failed bundle retention, and adoption checks."""

from __future__ import annotations

import stat
import time
from contextlib import closing
from pathlib import Path

import pytest
from kamerton_benchmark.benchmark_campaign.coordinator import (
    CampaignHooks,
    CampaignOptions,
    run_benchmark_campaign,
)
from kamerton_benchmark.benchmark_campaign.forward_stage import ForwardStageHooks
from kamerton_benchmark.benchmark_campaign.recovery import make_adoption_handler
from kamerton_benchmark.benchmark_campaign.selection import CampaignRoute, select_campaign_routes
from kamerton_benchmark.benchmark_campaign.state import STAGE_FORWARD_B1, STAGE_TRAIN_B16K
from kamerton_benchmark.benchmark_campaign.training_plans import TRAIN_POINT_ID, training_tuning_env
from kamerton_benchmark.benchmark_campaign.training_stage import TrainingStageHooks
from kamerton_benchmark.benchmark_campaign.training_support import (
    make_default_training_executor,
    training_error_entry,
)
from kamerton_benchmark.benchmark_campaign.training_tuning import (
    TRAINING_FILL_RECEIPT_FILENAME,
    training_fill_receipt_location,
)
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, load_json, require_object
from kamerton_benchmark.models import load_plan
from kamerton_benchmark.route_runner import tuning as route_tuning
from kamerton_benchmark.route_runner.tuning import (
    WorkloadFillScope,
    scoped_tuning_environment,
    training_workload_key,
    tuning_store_populated,
)
from kamerton_benchmark.route_runner.tuning_markers import record_filled_workload
from kamerton_benchmark.storage.store import FileStore

from benchmark_campaign.campaign_test_support import (
    create_campaign_fixture_repo,
    make_training_plan_prep,
)
from benchmark_campaign.e2e_bundle_support import (
    FWD_B1_PROFILE,
    FWD_B16K_PROFILE,
    ExportableBundleSpec,
    entry_for_staged_forward,
    git_tree_id,
    install_e2e_bundle_verifier,
    make_verified_cpu_probe_hooks,
    stage_exportable_bundle,
)
from benchmark_campaign.training_tuning_test_support import (
    jax_digest,
    stage_runtime,
    stage_scored_training_bundle,
    write_jax_fusion,
    write_real_training_plan,
)

_EXPECTED_RETRY_FILL_CALLS = 2
_EXPECTED_RECEIPT_MODE = 0o600


@pytest.mark.parametrize(
    "marker_written_before_crash",
    (
        pytest.param(False, id="interrupted-before-marker"),
        pytest.param(True, id="interrupted-after-marker-before-receipt-complete"),
    ),
)
def test_should_recover_prefilled_training_fill_when_interrupted_after_saving_choices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, marker_written_before_crash: bool
) -> None:
    # Given: a prefilled JAX store whose first fill saves training choices then crashes before
    # finalizing its started receipt (before or after writing the workload marker).
    monkeypatch.delenv("XLA_FLAGS", raising=False)
    repo_root, _head, _sys_root, _blas = create_campaign_fixture_repo(tmp_path)
    jax_route = select_campaign_routes(repo_root, routes=("python-jax-gpu",))[0][0]
    plan_path, plan_doc = write_real_training_plan(repo_root, jax_route)
    train_key = training_workload_key(plan_doc)
    state_root = repo_root / f"build/state-crash-after-save-{marker_written_before_crash}"
    tuning_store = state_root / "tuning"
    write_jax_fusion(tuning_store, "a" * 64, "forward_b16k.pb")
    initial_fwd_sha = jax_digest(tuning_store)
    fill_calls = 0

    def fake_execute(
        root: Path,
        target_store: FileStore,
        target_plan: Path,
        *,
        retry_when_busy: bool,
        dispatch: object = None,
    ) -> JsonObject:
        nonlocal fill_calls
        del retry_when_busy, dispatch
        loaded = load_plan(root, target_plan)
        if loaded.report_kind == "correctness":
            fill_calls += 1
            if fill_calls == 1:
                write_jax_fusion(tuning_store, "a" * 64, "train_saved_before_crash.pb")
                if marker_written_before_crash:
                    record_filled_workload(
                        tuning_store,
                        ("jax-autotune",),
                        xla=True,
                        scope=WorkloadFillScope("python-jax-gpu", train_key),
                    )
                raise BenchmarkError("BENCH_ENGINE_FAILED", "simulated crash after save")
            raise BenchmarkError("BENCH_TUNING_FILL", "retry sees choices already saved")
        return stage_scored_training_bundle(
            target_store, "results/job-1/cell/result-recovered", jax_route, tuning_store
        )

    monkeypatch.setattr(route_tuning, "execute_plan_in_store", fake_execute)

    # When: Attempt 1 crashes after saving choices and Attempt 2 retries against the same store.
    with closing(FileStore(state_root)) as store:
        rt = stage_runtime(repo_root, store)
        executor = make_default_training_executor(rt, "p" * 64, tuning_store)
        env_store, env_phase = training_tuning_env(jax_route, tuning_store)
        with scoped_tuning_environment(env_store, env_phase):
            first = executor(jax_route, plan_path, 1, "req-1")
            second = executor(jax_route, plan_path, 2, "req-2")

    # Then: Attempt 2 reruns the fill to completion, judges against initial_fwd_sha, and completes.
    assert first["status"] == "failed" and first["error_code"] == "BENCH_ENGINE_FAILED"
    assert second["status"] == "completed" and second["outcome"] == "scored"
    assert fill_calls == _EXPECTED_RETRY_FILL_CALLS
    assert first["training_fill_receipt"] == second["training_fill_receipt"]
    receipt_file = state_root / str(second["training_fill_receipt"])
    receipt = load_json(receipt_file, "training fill receipt", canonical=True)
    assert stat.S_IMODE(receipt_file.stat().st_mode) == _EXPECTED_RECEIPT_MODE
    assert receipt["status"] == "completed"
    assert receipt["initial_before_tuning_choices_sha256"] == initial_fwd_sha
    assert receipt["after_tuning_choices_sha256"] == jax_digest(tuning_store)
    assert receipt["store_digest_changed"] is True
    assert receipt["attempt_numbers"] == [1, 2]


def test_should_refuse_prefilled_retry_when_interrupted_before_saving_and_retry_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a prefilled JAX store whose first fill crashes before saving anything and whose retry
    # also saves zero new choices.
    monkeypatch.delenv("XLA_FLAGS", raising=False)
    repo_root, _head, _sys_root, _blas = create_campaign_fixture_repo(tmp_path)
    jax_route = select_campaign_routes(repo_root, routes=("python-jax-gpu",))[0][0]
    plan_path, plan_doc = write_real_training_plan(repo_root, jax_route)
    state_root = repo_root / "build/state-crash-before-save"
    tuning_store = state_root / "tuning"
    write_jax_fusion(tuning_store, "a" * 64, "forward_b16k.pb")
    initial_fwd_sha = jax_digest(tuning_store)
    fill_calls = 0
    measured_launched = False

    def fake_execute(
        root: Path,
        _store: FileStore,
        target_plan: Path,
        *,
        retry_when_busy: bool,
        dispatch: object = None,
    ) -> JsonObject:
        nonlocal fill_calls, measured_launched
        del retry_when_busy, dispatch
        if load_plan(root, target_plan).report_kind == "correctness":
            fill_calls += 1
            if fill_calls == 1:
                raise BenchmarkError("BENCH_ENGINE_FAILED", "simulated crash before save")
            raise BenchmarkError("BENCH_TUNING_FILL", "retry wrote nothing")
        measured_launched = True
        return {"result_bundles": []}

    monkeypatch.setattr(route_tuning, "execute_plan_in_store", fake_execute)

    # When: Attempt 1 crashes before saving and Attempt 2 retries without changing the store.
    with closing(FileStore(state_root)) as store:
        rt = stage_runtime(repo_root, store)
        executor = make_default_training_executor(rt, "p" * 64, tuning_store)
        env_store, env_phase = training_tuning_env(jax_route, tuning_store)
        with scoped_tuning_environment(env_store, env_phase):
            first = executor(jax_route, plan_path, 1, "req-1")
            second = executor(jax_route, plan_path, 2, "req-2")

    # Then: Attempt 2 still refuses BENCH_TUNING_FILL_EMPTY, writes no marker, keeps initial sha.
    assert first["status"] == "failed" and first["error_code"] == "BENCH_ENGINE_FAILED"
    assert second["status"] == "failed" and second["error_code"] == "BENCH_TUNING_FILL_EMPTY"
    assert measured_launched is False and fill_calls == _EXPECTED_RETRY_FILL_CALLS
    receipt_file = state_root / str(second["training_fill_receipt"])
    receipt = load_json(receipt_file, "training fill receipt", canonical=True)
    assert stat.S_IMODE(receipt_file.stat().st_mode) == _EXPECTED_RECEIPT_MODE
    assert receipt["status"] == "started"
    assert receipt["initial_before_tuning_choices_sha256"] == initial_fwd_sha
    assert not tuning_store_populated(
        tuning_store,
        ("jax-autotune",),
        xla=True,
        scope=WorkloadFillScope("python-jax-gpu", training_workload_key(plan_doc)),
    )


@pytest.mark.parametrize(
    ("route_id", "tamper"),
    (
        pytest.param("python-jax-gpu", {"phase": "tuning"}, id="xla-non-replay-phase"),
        pytest.param("python-jax-gpu", {"choices_sha": "f" * 64}, id="choices-digest-mismatch"),
        pytest.param("python-triton-gpu", {"wrong_store": True}, id="wrong-tuning-store"),
    ),
)
def test_should_refuse_tampered_bundle_and_keep_failed_result_bundle_when_training_finishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route_id: str, tamper: dict[str, object]
) -> None:
    # Given: a succeeded training fill followed by a measured bundle with invalid replay digests.
    monkeypatch.delenv("XLA_FLAGS", raising=False)
    repo_root, _head, _sys_root, _blas = create_campaign_fixture_repo(tmp_path)
    route = select_campaign_routes(repo_root, routes=(route_id,))[0][0]
    plan_path, _plan_doc = write_real_training_plan(repo_root, route)
    state_root = repo_root / f"build/state-tamper-{route_id}"
    tuning_store = state_root / "tuning"

    def fake_execute(
        root: Path,
        target_store: FileStore,
        target_plan: Path,
        *,
        retry_when_busy: bool,
        dispatch: object = None,
    ) -> JsonObject:
        del retry_when_busy, dispatch
        if load_plan(root, target_plan).report_kind == "correctness":
            if route.reads_tuning_phase:
                write_jax_fusion(tuning_store, "a" * 64, "train.pb")
                raise BenchmarkError("BENCH_TUNING_FILL", "filled")
            target = tuning_store / "triton-tile-choices/machine.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text('{"choices":{"train":true}}\n', encoding="utf-8")
            raise BenchmarkError("BENCH_TUNING_CHOICES_CHANGED", "filled")
        return stage_scored_training_bundle(
            target_store, "results/job-1/cell/result-bad", route, tuning_store, tamper=tamper
        )

    monkeypatch.setattr(route_tuning, "execute_plan_in_store", fake_execute)

    # When: executing the training attempt against the tampered scored bundle.
    with closing(FileStore(state_root)) as store:
        rt = stage_runtime(repo_root, store)
        executor = make_default_training_executor(rt, "p" * 64, tuning_store)
        env_store, env_phase = training_tuning_env(route, tuning_store)
        with scoped_tuning_environment(env_store, env_phase):
            entry = executor(route, plan_path, 1, "req-bad")

    # Then: training fails closed with BENCH_SAME_COMPUTATION while preserving evidence-only link.
    assert entry["status"] == "failed" and entry["error_code"] == "BENCH_SAME_COMPUTATION"
    assert entry["result_bundle"] is None
    assert entry["refused_result_bundle"] == "results/job-1/cell/result-bad"
    assert entry["job_id"] == "job-train-1"
    assert isinstance(entry["training_fill_receipt"], str)


@pytest.mark.parametrize(
    "case_id",
    (
        pytest.param("valid", id="completed-receipt-and-matching-bundle"),
        pytest.param("missing-receipt", id="refuses-missing-receipt"),
        pytest.param("started-receipt-with-marker", id="refuses-unfinished-receipt-despite-marker"),
        pytest.param("digest-mismatch", id="refuses-bundle-digest-mismatch"),
    ),
)
def test_should_verify_receipt_and_replay_digests_when_adopting_training_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case_id: str
) -> None:
    # Given: a queued JAX training job with a terminal succeeded bundle and varied receipt states.
    monkeypatch.delenv("XLA_FLAGS", raising=False)
    repo_root, _head, _sys_root, _blas = create_campaign_fixture_repo(tmp_path)
    jax_route = select_campaign_routes(repo_root, routes=("python-jax-gpu",))[0][0]
    plan_path, plan_doc = write_real_training_plan(repo_root, jax_route)
    train_key = training_workload_key(plan_doc)
    state_root = repo_root / f"build/state-adopt-{case_id}"
    tuning_store = state_root / "tuning"
    write_jax_fusion(tuning_store, "a" * 64, "train.pb")
    record_filled_workload(
        tuning_store,
        ("jax-autotune",),
        xla=True,
        scope=WorkloadFillScope("python-jax-gpu", train_key),
    )
    after_sha = jax_digest(tuning_store)

    with closing(FileStore(state_root)) as store:
        plan = load_plan(repo_root, plan_path)
        add_req, _ = store.add_job(plan, expected_revision=0, client_request_id="add-adopt-train")
        job_id = str(add_req["job_id"])
        tamper: dict[str, object] | None = (
            {"choices_sha": "e" * 64} if case_id == "digest-mismatch" else None
        )
        terminal = stage_scored_training_bundle(
            store, "results/adopt/cell/result-1", jax_route, tuning_store, tamper=tamper
        )
        terminal["job_id"] = job_id
        rel_dir, receipt_path = training_fill_receipt_location(
            store, jax_route.route_id, tuning_store, train_key
        )
        if case_id != "missing-receipt":
            store.create_directory(rel_dir)
            status = "started" if case_id == "started-receipt-with-marker" else "completed"
            store.publish_once_json(
                store.root / rel_dir / TRAINING_FILL_RECEIPT_FILENAME,
                {
                    "schema": "kamerton.training-tuning-fill-receipt/v1",
                    "status": status,
                    "route_id": jax_route.route_id,
                    "point_id": TRAIN_POINT_ID,
                    "workload_key": train_key,
                    "tuning_store": str(tuning_store),
                    "tuning_roots": list(jax_route.tuning_roots),
                    "reads_tuning_phase": True,
                    "initial_before_tuning_choices_sha256": None,
                    "initial_before_populated": False,
                    "attempt_numbers": [1],
                    "fill_status": "started" if status == "started" else "completed",
                    "after_tuning_choices_sha256": None if status == "started" else after_sha,
                    "store_digest_changed": None if status == "started" else True,
                    "tuning_fill_record": None,
                },
            )
        adopt_fn = make_adoption_handler(
            repo_root, store, {jax_route.route_id: jax_route}, tuning_store
        )

        # When: crash-window adoption handles the terminal succeeded training attempt.
        entry, _trigger = adopt_fn(
            STAGE_TRAIN_B16K,
            jax_route.route_id,
            1,
            terminal,
            store.root / "results/adopt/cell/result-1",
        )

    # Then: only the completed receipt + matching bundle is adopted; others fail with evidence link.
    if case_id == "valid":
        assert entry["status"] == "completed" and entry["outcome"] == "scored"
        assert entry["training_fill_receipt"] == receipt_path.relative_to(state_root).as_posix()
    else:
        assert entry["status"] == "failed" and entry["error_code"] == "BENCH_SAME_COMPUTATION"
        assert entry["result_bundle"] is None
        assert entry["refused_result_bundle"] == "results/adopt/cell/result-1"
        if case_id == "missing-receipt":
            assert "training_fill_receipt" not in entry
        else:
            assert entry["training_fill_receipt"] == receipt_path.relative_to(state_root).as_posix()


@pytest.mark.parametrize(
    "stage_id",
    (
        pytest.param(STAGE_FORWARD_B1, id="forward-stage-unknown-route"),
        pytest.param(STAGE_TRAIN_B16K, id="training-stage-unknown-route"),
    ),
)
def test_should_refuse_unknown_route_before_stage_branch_when_adopting_attempt(
    tmp_path: Path, stage_id: str
) -> None:
    # Given: a crash-window adoption handler whose known-route table omits the recorded route_id.
    repo_root, _head, _sys_root, _blas = create_campaign_fixture_repo(tmp_path)
    state_root = repo_root / f"build/state-adopt-unknown-{stage_id}"
    terminal: JsonObject = {"status": "succeeded", "job_id": "job-unknown"}

    # When: adoption runs for either a forward stage or the training stage on an unknown route.
    with closing(FileStore(state_root)) as store:
        adopt_fn = make_adoption_handler(repo_root, store, {}, state_root / "tuning")
        with pytest.raises(BenchmarkError) as caught:
            adopt_fn(stage_id, "missing-route", 1, terminal, store.root / "results/adopt/r1")

    # Then: adoption fails closed before stage branching with BENCH_CAMPAIGN_STATE.
    assert caught.value.code == "BENCH_CAMPAIGN_STATE"
    assert stage_id in str(caught.value)


def test_should_never_publish_refused_training_bundle_as_measured_row_when_exporting_campaign(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a campaign whose training attempt produced a scored bundle that failed replay checks.
    install_e2e_bundle_verifier(monkeypatch)
    repo_root, head, sys_root, power, probe_hooks = make_verified_cpu_probe_hooks(tmp_path)
    tree = git_tree_id(repo_root)
    state_root = repo_root / "build/e2e-refused-train"
    export_dir = tmp_path / "out-refused-train"
    fwd_seen = 0
    refused_rel = "bundles/train-refused-scored"

    with closing(FileStore(state_root)) as store:

        def _fwd(route: CampaignRoute, attempt: int) -> JsonObject:
            nonlocal fwd_seen
            fwd_seen += 1
            profile = FWD_B1_PROFILE if fwd_seen == 1 else FWD_B16K_PROFILE
            bundle_rel = f"bundles/fwd-{fwd_seen}-a{attempt}"
            stage_exportable_bundle(
                repo_root,
                store,
                ExportableBundleSpec(
                    route, bundle_rel, profile, "forward", head, tree, power_policy=power
                ),
            )
            return entry_for_staged_forward(route, store, bundle_rel)

        def _refused_train(route: CampaignRoute, _plan: Path, _attempt: int) -> JsonObject:
            started_ns = time.perf_counter_ns()
            stage_exportable_bundle(
                repo_root,
                store,
                ExportableBundleSpec(
                    route,
                    refused_rel,
                    TRAIN_POINT_ID,
                    "ordinary_train_session_completed_work_v1",
                    head,
                    tree,
                    power_policy=power,
                ),
            )
            return training_error_entry(
                f"{route.route_id}-{TRAIN_POINT_ID}",
                BenchmarkError("BENCH_SAME_COMPUTATION", "tuning inside timed interval"),
                started_ns=started_ns,
                attempt={"job_id": "job-refused", "result_bundles": [refused_rel]},
            )

        hooks = CampaignHooks(
            probe_hooks=probe_hooks,
            forward_hooks=ForwardStageHooks(execute_attempt=_fwd),
            training_hooks=TrainingStageHooks(
                prepare_plans=make_training_plan_prep(), execute_plan=_refused_train
            ),
        )
        opts = CampaignOptions(
            lock_path=tmp_path / "refused.lock",
            routes=("dotnet-optimized",),
            output_directory=export_dir,
            machine_class="laptop",
            power_mode="performance",
            sys_root=sys_root,
        )
        # When: the campaign finishes and exports closed public rows.
        run_benchmark_campaign(repo_root, store, opts, hooks=hooks)

    # Then: the refused training bundle is preserved in state but NEVER exported as a measured row.
    rows = [
        load_json(path, "public row", canonical=True)
        for path in sorted((export_dir / "results").glob("*.json"))
    ]
    train_rows = [row for row in rows if row["profile_id"] == TRAIN_POINT_ID]
    assert len(train_rows) == 1
    assert train_rows[0]["outcome"] == "did_not_run"
    measurements = require_object(train_rows[0]["measurements"], "measurements")
    assert "median" not in measurements and "repeat_count" not in measurements
    assert measurements["reason_code"] == "measurement_unavailable"
    state = load_json(state_root / "campaign-state.json", "campaign state")
    train_stage = require_object(
        require_object(require_object(state["stages"], "s")[STAGE_TRAIN_B16K], "t")["routes"], "r"
    )
    attempt_1 = require_object(
        require_object(train_stage["dotnet-optimized"], "route")["attempt_1"], "attempt_1"
    )
    assert attempt_1["result_bundle"] is None
    assert attempt_1["refused_result_bundle"] == refused_rel
