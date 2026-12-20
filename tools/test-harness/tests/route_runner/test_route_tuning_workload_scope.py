"""GPU-free unit tests for workload-scoped tuning-store fill detection and persistence."""

from __future__ import annotations

import json
import os
import shutil
from contextlib import closing
from pathlib import Path

import pytest
from kamerton_benchmark.forward_session.plan_preparation import PreparationOptions
from kamerton_benchmark.forward_session.runtime_observation import ObservationOptions
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    require_object,
)
from kamerton_benchmark.publication.same_computation import (
    PHASE_VARIABLE,
    STORE_VARIABLE,
    tuning_choices,
)
from kamerton_benchmark.route_runner import runner as route_runner
from kamerton_benchmark.route_runner import tuning as route_tuning
from kamerton_benchmark.route_runner.tuning import (
    TuningFillRequest,
    WorkloadFillScope,
    planned_fill_status,
    route_workload_key,
    run_tuning_fill,
    tuning_store_populated,
)
from kamerton_benchmark.storage.store import FileStore

from .route_runner_support import invoke_run_routes, routes_by_id

_REPO_ROOT = Path(__file__).resolve().parents[4]
_JAX_TEMPLATE = Path("benchmarks/plans/python-jax-gpu-forward-session.json")
_PROFILE_B1 = Path("benchmarks/profiles/network-1-batch1.json")
_PROFILE_B16384 = Path("benchmarks/profiles/network-1-batch16384.json")
_REAL_JAX_CONTEXT: JsonObject = {
    "device": "gfx1151",
    "target": "rocm",
    "driver": "71626385",
    "loaded_gpu_libraries": ["libamdhip64.so.7"],
    "packages": {"jax": "0.12.0"},
    "python": "3.14.10",
    "xla_flags": "",
    "locks": {"python_jax": "a" * 64},
}


def _write_jax_fusion(store: Path, namespace: str, filename: str, *, xla_flags: str = "") -> Path:
    ns_dir = store / "jax-autotune" / namespace
    ns_dir.mkdir(parents=True, exist_ok=True)
    context = {**_REAL_JAX_CONTEXT, "xla_flags": xla_flags}
    (ns_dir / "context.json").write_text(json.dumps(context, sort_keys=True), encoding="utf-8")
    fusion_dir = ns_dir / "xla_gpu_per_fusion_autotune_cache_dir"
    fusion_dir.mkdir(exist_ok=True)
    target = fusion_dir / filename
    target.write_bytes(b"cached-choice")
    return target


def _jax_request(
    store: Path, plan_path: Path, *, mode: str, workload_key: str
) -> TuningFillRequest:
    return TuningFillRequest(
        route_id="python-jax-gpu",
        tuning_roots=("jax-autotune",),
        reads_tuning_phase=True,
        correctness_plan=plan_path,
        store_path=store,
        mode=mode,
        workload_key=workload_key,
    )


def _run_fill_in_fresh_state(state_dir: Path, request: TuningFillRequest) -> str:
    state_dir.mkdir()
    with closing(FileStore(state_dir)) as store:
        return run_tuning_fill(_REPO_ROOT, store, request)


def _install_jax_cli_stubs(
    monkeypatch: pytest.MonkeyPatch, tuning_dir: Path
) -> list[tuple[str, str | None]]:
    executions: list[tuple[str, str | None]] = []

    def fake_observe(
        _root: Path,
        settings_path: Path,
        _lock: Path,
        *,
        options: ObservationOptions | None = None,
    ) -> JsonObject:
        del options
        return {"runtime_observation": {"path": f"obs/{settings_path.stem}.json"}}

    def fake_prepare(
        _root: Path,
        _settings_path: Path,
        _lock: Path,
        _store: FileStore,
        *,
        options: PreparationOptions | None = None,
    ) -> JsonObject:
        slug = (
            "smoke"
            if options is None or options.workload_profile is None
            else options.workload_profile.stem
        )
        return {
            "plan": {"path": f"plans/{slug}/plan.json"},
            "correctness_plan": {"path": f"plans/{slug}/correctness-plan.json"},
        }

    def fake_execute(
        _root: Path, route_store: FileStore, plan_path: Path, *, retry_when_busy: bool
    ) -> JsonObject:
        del retry_when_busy
        executions.append((plan_path.as_posix(), os.environ.get(PHASE_VARIABLE)))
        if plan_path.name == "correctness-plan.json":
            _write_jax_fusion(tuning_dir, "c" * 64, f"{plan_path.parent.name}.pb")
            raise BenchmarkError("BENCH_TUNING_FILL", "untimed fill complete")
        bundle_rel = Path("results/job-1/python-jax-gpu/bundle-1")
        bundle_dir = route_store.create_directory(bundle_rel)
        (bundle_dir / "report.json").write_bytes(
            canonical_json_bytes({"inference_speed": {"status": "observed", "median_ns": "555"}})
        )
        return {"result_bundles": [bundle_rel.as_posix()]}

    monkeypatch.setattr(route_runner, "observe_session_runtime", fake_observe)
    monkeypatch.setattr(route_runner, "prepare_session_plan", fake_prepare)
    monkeypatch.setattr(route_tuning, "execute_plan_in_store", fake_execute)
    return executions


def test_should_scope_jax_auto_fill_by_workload_and_refill_when_backend_cache_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a tuning store, distinct B1 and B16384 workload keys, and a stubbed JAX fill hook.
    monkeypatch.delenv("XLA_FLAGS", raising=False)
    tuning_dir = tmp_path / "tuning-store"
    key_b1 = route_workload_key(_REPO_ROOT, _JAX_TEMPLATE, _PROFILE_B1)
    key_b16384 = route_workload_key(_REPO_ROOT, _JAX_TEMPLATE, _PROFILE_B16384)
    assert key_b1 != key_b16384
    scope_b1 = WorkloadFillScope("python-jax-gpu", key_b1)
    scope_b16384 = WorkloadFillScope("python-jax-gpu", key_b16384)
    launches: list[tuple[str, str | None]] = []

    def fake_execute(
        _root: Path, _store: FileStore, plan_path: Path, *, retry_when_busy: bool
    ) -> JsonObject:
        assert retry_when_busy is False
        launches.append((plan_path.as_posix(), os.environ.get(PHASE_VARIABLE)))
        _write_jax_fusion(tuning_dir, "a" * 64, f"{plan_path.stem}.pb")
        raise BenchmarkError("BENCH_TUNING_FILL", "untimed JAX fill complete")

    monkeypatch.setattr(route_tuning, "execute_plan_in_store", fake_execute)
    req_b1 = _jax_request(tuning_dir, Path("plans/b1.json"), mode="auto", workload_key=key_b1)
    req_b16384 = _jax_request(
        tuning_dir, Path("plans/b16384.json"), mode="auto", workload_key=key_b16384
    )

    # When: filling B1, requesting B16384, repeating both, then deleting jax-autotune/.
    status_b1 = _run_fill_in_fresh_state(tmp_path / "state-1", req_b1)
    plan_b16384_before = planned_fill_status(
        ("jax-autotune",), xla=True, store_path=tuning_dir, mode="auto", scope=scope_b16384
    )
    status_b16384 = _run_fill_in_fresh_state(tmp_path / "state-2", req_b16384)
    plan_b16384_after = planned_fill_status(
        ("jax-autotune",), xla=True, store_path=tuning_dir, mode="auto", scope=scope_b16384
    )
    status_b16384_repeat = _run_fill_in_fresh_state(tmp_path / "state-3", req_b16384)
    status_b1_repeat = _run_fill_in_fresh_state(tmp_path / "state-4", req_b1)

    shutil.rmtree(tuning_dir / "jax-autotune")
    plan_after_delete = planned_fill_status(
        ("jax-autotune",), xla=True, store_path=tuning_dir, mode="auto", scope=scope_b16384
    )
    status_after_delete = _run_fill_in_fresh_state(tmp_path / "state-5", req_b16384)

    # Then: B16384 fills after B1, repeats skip fill, backend deletion triggers refill, and
    # jax-autotune/ holds no harness marker files.
    assert status_b1 == "completed"
    assert plan_b16384_before == "planned"
    assert status_b16384 == "completed"
    assert plan_b16384_after == "already_populated"
    assert status_b16384_repeat == "already_populated"
    assert status_b1_repeat == "already_populated"
    assert plan_after_delete == "planned"
    assert status_after_delete == "completed"
    assert launches == [
        ("plans/b1.json", "tuning"),
        ("plans/b16384.json", "tuning"),
        ("plans/b16384.json", "tuning"),
    ]
    assert tuning_store_populated(tuning_dir, ("jax-autotune",), xla=True, scope=scope_b1) is True
    manifest = require_object(
        tuning_choices(("jax-autotune",), {STORE_VARIABLE: str(tuning_dir)}), "manifest"
    )
    assert "filled-workloads" not in json.dumps(manifest)


def test_should_keep_never_fail_closed_and_always_refilling_when_markers_exist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a store populated only for B1 and a B16384 workload request.
    monkeypatch.delenv("XLA_FLAGS", raising=False)
    tuning_dir = tmp_path / "tuning-store"
    _write_jax_fusion(tuning_dir, "b" * 64, "b1.pb")
    key_b16384 = route_workload_key(_REPO_ROOT, _JAX_TEMPLATE, _PROFILE_B16384)
    scope_b16384 = WorkloadFillScope("python-jax-gpu", key_b16384)
    launches: list[str] = []

    def fake_execute(
        _root: Path, _store: FileStore, plan_path: Path, *, retry_when_busy: bool
    ) -> JsonObject:
        del retry_when_busy
        launches.append(plan_path.as_posix())
        _write_jax_fusion(tuning_dir, "b" * 64, "b16384.pb")
        raise BenchmarkError("BENCH_TUNING_FILL", "untimed JAX fill complete")

    monkeypatch.setattr(route_tuning, "execute_plan_in_store", fake_execute)

    # When: running mode=never (must skip and write no marker), then mode=always twice (must fill).
    never_status = _run_fill_in_fresh_state(
        tmp_path / "state-never",
        _jax_request(tuning_dir, Path("plans/b16384.json"), mode="never", workload_key=key_b16384),
    )
    populated_after_never = tuning_store_populated(
        tuning_dir, ("jax-autotune",), xla=True, scope=scope_b16384
    )
    markers_after_never = (tuning_dir / "filled-workloads").exists()
    always_first = _run_fill_in_fresh_state(
        tmp_path / "state-always-1",
        _jax_request(tuning_dir, Path("plans/b16384.json"), mode="always", workload_key=key_b16384),
    )
    populated_after_always = tuning_store_populated(
        tuning_dir, ("jax-autotune",), xla=True, scope=scope_b16384
    )
    always_second = _run_fill_in_fresh_state(
        tmp_path / "state-always-2",
        _jax_request(tuning_dir, Path("plans/b16384.json"), mode="always", workload_key=key_b16384),
    )

    # Then: never skips without markers; always fills unconditionally and keeps the marker valid.
    assert never_status == "skipped"
    assert populated_after_never is False
    assert markers_after_never is False
    assert always_first == "completed"
    assert always_second == "completed"
    assert populated_after_always is True
    assert launches == ["plans/b16384.json", "plans/b16384.json"]


def test_should_scope_xla_flags_cubecl_reactant_and_refuse_corrupt_markers_when_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: JAX with two XLA_FLAGS namespaces, a CubeCL store, and a Reactant level-4 store.
    tuning_dir = tmp_path / "multi-store"
    key_b1 = route_workload_key(_REPO_ROOT, _JAX_TEMPLATE, _PROFILE_B1)
    key_b16384 = route_workload_key(_REPO_ROOT, _JAX_TEMPLATE, _PROFILE_B16384)
    jax_b16384 = WorkloadFillScope("python-jax-gpu", key_b16384)

    _write_jax_fusion(tuning_dir, "1" * 64, "b16384.pb", xla_flags="")
    _write_jax_fusion(tuning_dir, "2" * 64, "b1.pb", xla_flags="--xla_gpu_autotune_level=4")

    def fake_execute(
        _root: Path, _store: FileStore, _plan_path: Path, *, retry_when_busy: bool
    ) -> JsonObject:
        del retry_when_busy
        raise BenchmarkError("BENCH_TUNING_FILL", "fill recorded")

    monkeypatch.setattr(route_tuning, "execute_plan_in_store", fake_execute)
    monkeypatch.delenv("XLA_FLAGS", raising=False)
    assert (
        _run_fill_in_fresh_state(
            tmp_path / "state-xla",
            _jax_request(
                tuning_dir, Path("plans/b16384.json"), mode="auto", workload_key=key_b16384
            ),
        )
        == "completed"
    )

    # When: checking another XLA_FLAGS namespace, CubeCL, Reactant level-4, and damaged markers.
    monkeypatch.setenv("XLA_FLAGS", "--xla_gpu_autotune_level=4")
    other_flags_populated = tuning_store_populated(
        tuning_dir, ("jax-autotune",), xla=True, scope=jax_b16384
    )
    monkeypatch.delenv("XLA_FLAGS", raising=False)

    triton_root = tuning_dir / "triton-tile-choices"
    triton_root.mkdir(parents=True)
    (triton_root / "machine.json").write_bytes(b'{"choices":{}}')
    cubecl_populated = tuning_store_populated(
        tuning_dir,
        ("triton-tile-choices",),
        xla=False,
        scope=WorkloadFillScope("python-triton-gpu", key_b16384),
    )

    reactant_l4 = tmp_path / "reactant-l4"
    r4_dir = reactant_l4 / "reactant-autotune" / "device-contexts" / "ctx-a"
    (r4_dir / "xla_gpu_per_fusion_autotune_cache_dir").mkdir(parents=True)
    (r4_dir / "context.json").write_text(json.dumps({"autotune_level": "4"}), encoding="utf-8")
    (r4_dir / "xla_gpu_per_fusion_autotune_cache_dir" / "fusion.pb").write_bytes(b"choice")
    reactant_l4_populated = tuning_store_populated(
        reactant_l4,
        ("reactant-autotune",),
        xla=True,
        scope=WorkloadFillScope("julia-gpu", key_b16384),
    )

    marker_files = list((tuning_dir / "filled-workloads" / "python-jax-gpu").glob("*.json"))
    assert len(marker_files) == 1
    marker_files[0].write_text("{corrupt", encoding="utf-8")
    with pytest.raises(BenchmarkError, match="malformed filled tuning marker") as corrupt_err:
        tuning_store_populated(tuning_dir, ("jax-autotune",), xla=True, scope=jax_b16384)

    marker_files[0].unlink()
    target = tmp_path / "outside.json"
    target.write_text("{}", encoding="utf-8")
    marker_files[0].symlink_to(target)
    with pytest.raises(BenchmarkError, match="is a symlink") as symlink_err:
        tuning_store_populated(tuning_dir, ("jax-autotune",), xla=True, scope=jax_b16384)

    # Then: unmarked namespaces/backends require fill and damaged markers fail closed.
    assert other_flags_populated is False
    assert cubecl_populated is False
    assert reactant_l4_populated is False
    assert corrupt_err.value.code == "BENCH_TUNING_CHOICES_ENTRY"
    assert symlink_err.value.code == "BENCH_TUNING_CHOICES_ENTRY"
    assert key_b1 != key_b16384


def test_should_wire_workload_scoped_fill_when_running_dry_run_and_live_routes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: an isolated checkout and a shared tuning store across B1 and B16384 runs.
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    shutil.copytree(_REPO_ROOT / "benchmarks", repo / "benchmarks")
    shutil.copytree(_REPO_ROOT / "spec", repo / "spec")
    tuning_dir = tmp_path / "shared-tuning-store"
    monkeypatch.delenv("XLA_FLAGS", raising=False)
    executions = _install_jax_cli_stubs(monkeypatch, tuning_dir)
    common = [
        "--lock",
        str(tmp_path / "machine.lock"),
        "--gpu-device-path",
        "/sys/class/drm/card0/device",
        "--tuning-store",
        str(tuning_dir),
        "--route",
        "python-jax-gpu",
        "--skip-reference-check",
    ]
    for name in ("state-b1", "state-b16384-dry", "state-b16384-1", "state-b16384-2"):
        (repo / "build/benchmark" / name).mkdir(parents=True)

    # When: running B1, dry-running B16384, running B16384, and repeating B16384.
    rc_b1, env_b1 = invoke_run_routes(
        capsys,
        repo,
        Path("build/benchmark/state-b1"),
        [*common, "--workload-profile", _PROFILE_B1.as_posix()],
    )
    rc_dry, env_dry = invoke_run_routes(
        capsys,
        repo,
        Path("build/benchmark/state-b16384-dry"),
        [
            "--dry-run",
            "--tuning-store",
            str(tuning_dir),
            "--route",
            "python-jax-gpu",
            "--workload-profile",
            _PROFILE_B16384.as_posix(),
        ],
    )
    rc_first, env_first = invoke_run_routes(
        capsys,
        repo,
        Path("build/benchmark/state-b16384-1"),
        [*common, "--workload-profile", _PROFILE_B16384.as_posix()],
    )
    rc_second, env_second = invoke_run_routes(
        capsys,
        repo,
        Path("build/benchmark/state-b16384-2"),
        [*common, "--workload-profile", _PROFILE_B16384.as_posix()],
    )

    # Then: B16384 dry-run plans fill, first B16384 fills, and second B16384 reuses cache directly.
    assert (rc_b1, rc_dry, rc_first, rc_second) == (0, 0, 0, 0)
    statuses = [
        routes_by_id(require_object(env["data"], "data"))["python-jax-gpu"]["tuning_fill_status"]
        for env in (env_b1, env_dry, env_first, env_second)
    ]
    assert statuses == ["completed", "planned", "completed", "already_populated"]
    assert executions == [
        ("plans/network-1-batch1/correctness-plan.json", "tuning"),
        ("plans/network-1-batch1/plan.json", "replay"),
        ("plans/network-1-batch16384/correctness-plan.json", "tuning"),
        ("plans/network-1-batch16384/plan.json", "replay"),
        ("plans/network-1-batch16384/plan.json", "replay"),
    ]
