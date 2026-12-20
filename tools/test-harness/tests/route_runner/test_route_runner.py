"""GPU-free unit and CLI contract tests for the single-command multi-route runner."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest
from fixture_git_support import fixture_git_executable, stage_fixture_git
from kamerton_benchmark.forward_session.plan_preparation import PreparationOptions
from kamerton_benchmark.forward_session.reference.words import (
    FAILED_OUTPUT_CHECK_REASONS,
    NOT_ASSESSED_AGAINST_TOL001,
)
from kamerton_benchmark.forward_session.runtime_observation import ObservationOptions
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
    validate_public_document,
)
from kamerton_benchmark.publication.same_computation import PHASE_VARIABLE, STORE_VARIABLE
from kamerton_benchmark.route_runner import runner as route_runner
from kamerton_benchmark.route_runner import tuning as route_tuning
from kamerton_benchmark.route_runner.runner import SUMMARY_FILENAME, SUMMARY_SCHEMA
from kamerton_benchmark.storage.store import FileStore

from .route_runner_support import invoke_run_routes, routes_by_id

_REPO_ROOT = Path(__file__).resolve().parents[4]
_TOTAL_REGISTERED_ROUTES = 19
_CPU_ROUTE_COUNT = 10
_GPU_ROUTE_COUNT = 9
_MIXED_ROUTE_COUNT = 4
_EXPECTED_FAILURE_COUNT = 3


def _write_fake_bundle(route_store: FileStore, route_id: str, median_ns: str) -> str:
    bundle_rel = Path("results") / f"job-{route_id}" / route_id / "bundle-1"
    bundle_dir = route_store.create_directory(bundle_rel)
    report: JsonObject = {"inference_speed": {"status": "observed", "median_ns": median_ns}}
    (bundle_dir / "report.json").write_bytes(canonical_json_bytes(report))
    return bundle_rel.as_posix()


@pytest.fixture(scope="module")
def isolated_repo(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Isolated checkout copy inside pytest's temp dir; never writes to the real repo's build/."""
    repo = tmp_path_factory.mktemp("route-runner-repo")
    (repo / ".git").mkdir()
    shutil.copytree(_REPO_ROOT / "benchmarks", repo / "benchmarks")
    shutil.copytree(_REPO_ROOT / "spec", repo / "spec")
    return repo


def _state_root_in_repo(repo_root: Path, tmp_path: Path) -> Path:
    relative = Path("build/benchmark/test-run-routes") / tmp_path.name
    (repo_root / relative).mkdir(parents=True, exist_ok=True)
    return relative


@dataclass
class _RecordedEvents:
    observed: list[tuple[str, Path | None]]
    prepared_gpu: dict[str, Path | None]
    executions: list[tuple[str, str | None, str | None]]


def _install_runner_stubs(
    monkeypatch: pytest.MonkeyPatch,
    *,
    execute_hook: Callable[[FileStore, Path], JsonObject],
    check_hook: Callable[[Path], tuple[JsonObject, bool]],
) -> _RecordedEvents:
    events = _RecordedEvents(observed=[], prepared_gpu={}, executions=[])

    def fake_observe(
        _root: Path,
        settings_path: Path,
        _lock: Path,
        *,
        options: ObservationOptions | None = None,
    ) -> JsonObject:
        events.observed.append(
            (settings_path.name, None if options is None else options.gpu_device_path)
        )
        return {"runtime_observation": {"path": f"obs/{settings_path.stem}.json"}}

    def fake_prepare(
        _root: Path,
        settings_path: Path,
        _lock: Path,
        _store: FileStore,
        *,
        options: PreparationOptions | None = None,
    ) -> JsonObject:
        route_key = settings_path.stem.removesuffix("-forward-session")
        events.prepared_gpu[route_key] = None if options is None else options.gpu_device_path
        return {
            "plan": {"path": f"plans/{route_key}/plan.json"},
            "correctness_plan": {"path": f"plans/{route_key}/correctness-plan.json"},
        }

    def fake_execute(
        _root: Path, route_store: FileStore, plan_path: Path, *, retry_when_busy: bool
    ) -> JsonObject:
        del retry_when_busy
        events.executions.append(
            (plan_path.as_posix(), os.environ.get(STORE_VARIABLE), os.environ.get(PHASE_VARIABLE))
        )
        return execute_hook(route_store, plan_path)

    def fake_reference_check(
        _root: Path, _store: FileStore, bundle: Path, *, allow_identical_replay: bool = False
    ) -> tuple[JsonObject, bool]:
        del allow_identical_replay
        return check_hook(bundle)

    monkeypatch.setattr(route_runner, "require_rocm_preflight", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(route_runner, "observe_session_runtime", fake_observe)
    monkeypatch.setattr(route_runner, "prepare_session_plan", fake_prepare)
    monkeypatch.setattr(route_tuning, "execute_plan_in_store", fake_execute)
    monkeypatch.setattr(
        "kamerton_benchmark.forward_session.reference_check.record_reference_check",
        fake_reference_check,
    )
    return events


def test_should_list_all_19_routes_and_filter_devices_when_dry_run_invoked(
    isolated_repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: a cold tuning store and an isolated repository state root.
    state_rel = _state_root_in_repo(isolated_repo, tmp_path)
    tuning_dir = tmp_path / "tuning-store"
    # When: invoking run-routes --dry-run across all, CPU-only, and GPU-only selections.
    all_code, all_env = invoke_run_routes(
        capsys, isolated_repo, state_rel, ["--dry-run", "--tuning-store", str(tuning_dir)]
    )
    cpu_code, cpu_env = invoke_run_routes(
        capsys, isolated_repo, state_rel, ["--dry-run", "--device", "cpu"]
    )
    gpu_code, gpu_env = invoke_run_routes(
        capsys,
        isolated_repo,
        state_rel,
        ["--dry-run", "--device", "gpu", "--tuning-store", str(tuning_dir)],
    )
    # Then: all 19 routes split cleanly into 10 CPU and 9 GPU with accurate tuning metadata.
    assert (all_code, cpu_code, gpu_code) == (0, 0, 0)
    all_data = require_object(all_env["data"], "all data")
    assert all_data["schema"] == SUMMARY_SCHEMA
    assert all_data["selected_count"] == _TOTAL_REGISTERED_ROUTES
    assert require_object(cpu_env["data"], "cpu")["selected_count"] == _CPU_ROUTE_COUNT
    assert require_object(gpu_env["data"], "gpu")["selected_count"] == _GPU_ROUTE_COUNT
    assert all_data["summary_path"] is None
    assert not (isolated_repo / state_rel / SUMMARY_FILENAME).exists()
    by_id = routes_by_id(all_data)
    assert by_id["python-jax-gpu"]["reads_tuning_phase"] is True
    assert by_id["python-jax-gpu"]["tuning_roots"] == ["jax-autotune"]
    assert by_id["python-jax-gpu"]["tuning_fill_status"] == "planned"
    assert by_id["julia-gpu"]["reads_tuning_phase"] is True
    assert by_id["julia-gpu"]["tuning_roots"] == ["reactant-autotune"]
    assert by_id["rust-burn-rocm"]["reads_tuning_phase"] is False
    assert by_id["rust-burn-rocm"]["tuning_roots"] == []
    assert by_id["rust-burn-rocm"]["tuning_fill_status"] == "not_applicable"
    assert by_id["python-triton-gpu"]["reads_tuning_phase"] is False
    assert by_id["python-triton-gpu"]["tuning_roots"] == ["triton-tile-choices"]
    assert by_id["dotnet-educational"]["tuning_roots"] == []
    assert by_id["dotnet-educational"]["tuning_fill_status"] == "not_applicable"


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            (
                ["--dry-run", "--route", "unknown-route"],
                "BENCH_LEARNING_ROUTE",
                "unknown route 'unknown-route'",
            ),
            id="bad-id",
        ),
        pytest.param(
            (
                ["--dry-run", "--route", "python_jax"],
                "BENCH_LEARNING_ROUTE",
                "ambiguous route 'python_jax'",
            ),
            id="ambig",
        ),
        pytest.param(
            (
                ["--device", "cpu", "--route", "dotnet-educational"],
                "BENCH_MEASUREMENT_LOCK",
                "run-routes requires --lock",
            ),
            id="missing-lock",
        ),
        pytest.param(
            (
                ["--dry-run", "--device", "cpu", "--lock", "relative.lock"],
                "BENCH_MEASUREMENT_LOCK",
                "clean absolute path",
            ),
            id="relative-lock",
        ),
        pytest.param(
            (
                [
                    "--dry-run",
                    "--device",
                    "cpu",
                    "--gpu-device-path",
                    "/sys/class/drm/card0/device",
                ],
                "BENCH_FITNESS_DEVICE",
                "CPU routes must not bind a GPU device path",
            ),
            id="gpu-path-on-cpu",
        ),
        pytest.param(
            (
                ["--dry-run", "--route", "python-jax-gpu"],
                "BENCH_TUNING_CHOICES_ROOT",
                "KAMERTON_TUNING_STORE is unset",
            ),
            id="missing-tuning-store",
        ),
        pytest.param(
            (
                ["--dry-run", "--device", "cpu", "--output", "unused-summary.json"],
                "BENCH_ARGUMENTS",
                "--output cannot be combined with --dry-run",
            ),
            id="dry-run-with-output",
        ),
    ],
)
def test_should_fail_closed_with_valid_error_envelope_when_arguments_are_invalid(
    isolated_repo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    case: tuple[list[str], str, str],
) -> None:
    # Given: a clean environment without KAMERTON_TUNING_STORE and an isolated state root.
    extra_args, expected_code, expected_message = case
    monkeypatch.delenv(STORE_VARIABLE, raising=False)
    state_rel = _state_root_in_repo(isolated_repo, tmp_path)
    # When: invoking run-routes with invalid or incomplete arguments.
    code, envelope = invoke_run_routes(capsys, isolated_repo, state_rel, extra_args)
    # Then: CLI exits 1 with a schema-valid error envelope matching code and message.
    assert code == 1
    assert envelope["status"] == "error"
    assert envelope["command"] == "run-routes"
    error = require_object(require_array(envelope["errors"], "errors")[0], "error")
    assert error["code"] == expected_code
    assert expected_message in str(error["message"])


def _mixed_route_execute_hook(route_store: FileStore, plan_path: Path) -> JsonObject:
    route_key = plan_path.parent.name
    if plan_path.name == "correctness-plan.json":
        store_root = Path(os.environ[STORE_VARIABLE])
        if route_key == "python-jax-gpu":
            fusion_dir = (
                store_root / "jax-autotune" / ("a" * 64) / "xla_gpu_per_fusion_autotune_cache_dir"
            )
            fusion_dir.mkdir(parents=True, exist_ok=True)
            (fusion_dir / "fusion.pb").write_bytes(b"jax-choice")
            raise BenchmarkError("BENCH_TUNING_FILL", "untimed XLA tuning fill recorded")
        if route_key == "python-triton-gpu":
            triton_dir = store_root / "triton-tile-choices"
            triton_dir.mkdir(parents=True, exist_ok=True)
            (triton_dir / "machine.json").write_bytes(b'{"choices":{}}')
            raise BenchmarkError("BENCH_TUNING_CHOICES_CHANGED", "cold Triton fill recorded")
    return {"result_bundles": [_write_fake_bundle(route_store, route_key, "12345")]}


def _passing_mixed_check_hook(bundle: Path) -> tuple[JsonObject, bool]:
    # Derived TOL-001 pass returns reason=None; untraced smoke-line pass returns disclaimer text.
    reason = None if "dotnet-educational" in bundle.as_posix() else NOT_ASSESSED_AGAINST_TOL001
    return {"outcome": "within_tolerance", "reason": reason, "compared_value_count": 32}, True


def _mixed_route_args(
    lock_path: Path, gpu_sysfs: Path, tuning_dir: Path, output_path: Path
) -> list[str]:
    return [
        "--lock",
        str(lock_path),
        "--gpu-device-path",
        str(gpu_sysfs),
        "--tuning-store",
        str(tuning_dir),
        "--route",
        "dotnet-educational",
        "--route",
        "python-jax-gpu",
        "--route",
        "julia-gpu",
        "--route",
        "python-triton-gpu",
        "--output",
        str(output_path),
    ]


def test_should_orchestrate_runtime_fill_replay_and_checks_when_running_mixed_routes(
    isolated_repo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: mixed CPU (derived TOL-001 reason=None), XLA GPU, and CubeCL GPU routes.
    state_rel = _state_root_in_repo(isolated_repo, tmp_path)
    tuning_dir = tmp_path / "store"
    reactant_ctx = tuning_dir / "reactant-autotune" / "device-contexts" / "gfx1151"
    reactant_ctx.mkdir(parents=True)
    (reactant_ctx / "context.json").write_text(
        json.dumps({"autotune_level": "0"}), encoding="utf-8"
    )
    extra_output = tmp_path / "summary-copy.json"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(STORE_VARIABLE, "/sentinel/original-store")
    monkeypatch.setenv(PHASE_VARIABLE, "sentinel-phase")
    events = _install_runner_stubs(
        monkeypatch, execute_hook=_mixed_route_execute_hook, check_hook=_passing_mixed_check_hook
    )
    gpu_sysfs = Path("/sys/class/drm/card0/device")
    args = _mixed_route_args(
        tmp_path / "machine.lock", gpu_sysfs, tuning_dir, Path("summary-copy.json")
    )
    # When: invoking run-routes across four heterogeneous routes with --output.
    code, envelope = invoke_run_routes(capsys, isolated_repo, state_rel, args)
    # Then: fill/replay phases, reason=None handling, GPU isolation, summaries & env match.
    assert code == 0
    data = require_object(envelope["data"], "run data")
    assert (data["succeeded_count"], data["failed_count"]) == (_MIXED_ROUTE_COUNT, 0)
    assert [name for name, _ in events.observed] == [
        "python-jax-gpu-forward-session.json",
        "julia-gpu-forward-session.json",
        "python-triton-gpu-forward-session.json",
    ]
    assert events.prepared_gpu == {
        "dotnet-educational": None,
        "python-jax-gpu": gpu_sysfs,
        "julia-gpu": gpu_sysfs,
        "python-triton-gpu": gpu_sysfs,
    }
    assert events.executions == [
        ("plans/dotnet-educational/plan.json", None, None),
        ("plans/python-jax-gpu/correctness-plan.json", str(tuning_dir), "tuning"),
        ("plans/python-jax-gpu/plan.json", str(tuning_dir), "replay"),
        ("plans/julia-gpu/plan.json", str(tuning_dir), "replay"),
        ("plans/python-triton-gpu/correctness-plan.json", str(tuning_dir), None),
        ("plans/python-triton-gpu/plan.json", str(tuning_dir), None),
    ]
    by_id = routes_by_id(data)
    dotnet_check = require_object(by_id["dotnet-educational"]["reference_check"], "dotnet check")
    assert dotnet_check["outcome"] == "within_tolerance"
    assert dotnet_check["reason"] is None
    assert by_id["python-jax-gpu"]["tuning_fill_status"] == "completed"
    assert by_id["julia-gpu"]["tuning_fill_status"] == "already_populated"
    assert by_id["python-triton-gpu"]["tuning_fill_status"] == "completed"
    assert os.environ.get(STORE_VARIABLE) == "/sentinel/original-store"
    assert os.environ.get(PHASE_VARIABLE) == "sentinel-phase"
    summary_doc = load_json(isolated_repo / state_rel / SUMMARY_FILENAME, "summary")
    output_doc = load_json(extra_output, "output")
    assert summary_doc["succeeded_count"] == _MIXED_ROUTE_COUNT
    assert output_doc["succeeded_count"] == _MIXED_ROUTE_COUNT
    assert summary_doc["output_path"] == str(extra_output)
    assert output_doc["output_path"] == str(extra_output)
    assert data["output_path"] == str(extra_output)


def _failure_isolation_execute_hook(route_store: FileStore, plan_path: Path) -> JsonObject:
    route_key = plan_path.parent.name
    if route_key == "python-triton-gpu":
        if plan_path.name == "correctness-plan.json":
            triton_dir = Path(os.environ[STORE_VARIABLE]) / "triton-tile-choices"
            triton_dir.mkdir(parents=True, exist_ok=True)
            (triton_dir / "machine.json").write_bytes(b'{"choices":{}}')
            raise BenchmarkError("BENCH_TUNING_CHOICES_CHANGED", "cold Triton fill recorded")
        raise BenchmarkError("BENCH_ENGINE_FAILED", "simulated replay failure after completed fill")
    return {"result_bundles": [_write_fake_bundle(route_store, route_key, "999")]}


def _failure_isolation_check_hook(bundle: Path) -> tuple[JsonObject, bool]:
    if "dotnet-educational" in bundle.as_posix():
        return (
            {
                "outcome": "outside_tolerance",
                "reason": "smoke_line_exceeded",
                "compared_value_count": 16,
            },
            True,
        )
    return {"outcome": "within_tolerance", "reason": None, "compared_value_count": 16}, True


def test_should_continue_other_routes_and_fail_closed_when_fill_or_reference_check_fails(
    isolated_repo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: four routes covering incomplete XLA fill, post-fill replay failure, outside_tolerance,
    # and a succeeding route.
    state_rel = _state_root_in_repo(isolated_repo, tmp_path)
    events = _install_runner_stubs(
        monkeypatch,
        execute_hook=_failure_isolation_execute_hook,
        check_hook=_failure_isolation_check_hook,
    )
    args = [
        "--lock",
        str(tmp_path / "machine.lock"),
        "--gpu-device-path",
        "/sys/class/drm/card0/device",
        "--tuning-store",
        str(tmp_path / "cold-store"),
        "--route",
        "python-jax-gpu",
        "--route",
        "python-triton-gpu",
        "--route",
        "dotnet-educational",
        "--route",
        "dotnet-optimized",
    ]
    # When: invoking run-routes over all four routes.
    code, envelope = invoke_run_routes(capsys, isolated_repo, state_rel, args)
    # Then: failures stay isolated, fill_status is preserved, and CLI fails closed with details.
    assert code == 1
    error = require_object(require_array(envelope["errors"], "errors")[0], "error")
    assert error["code"] == "BENCH_RUN_ROUTES_FAILED"
    assert "3 of 4 routes failed" in str(error["message"])
    assert all(path != "plans/python-jax-gpu/plan.json" for path, _, _ in events.executions)
    summary = load_json(isolated_repo / state_rel / SUMMARY_FILENAME, "failure summary")
    assert (summary["succeeded_count"], summary["failed_count"]) == (1, _EXPECTED_FAILURE_COUNT)
    by_id = routes_by_id(summary)
    assert by_id["python-jax-gpu"]["error_code"] == "BENCH_TUNING_FILL_INCOMPLETE"
    assert "BENCH_TUNING_FILL" in str(by_id["python-jax-gpu"]["error_message"])
    assert by_id["python-triton-gpu"]["tuning_fill_status"] == "completed"
    assert by_id["python-triton-gpu"]["error_code"] == "BENCH_ENGINE_FAILED"
    assert "simulated replay failure" in str(by_id["python-triton-gpu"]["error_message"])
    assert by_id["dotnet-educational"]["error_code"] == "BENCH_REFERENCE_OUTSIDE_TOLERANCE"
    assert FAILED_OUTPUT_CHECK_REASONS["smoke_line_exceeded"] in str(
        by_id["dotnet-educational"]["error_message"]
    )
    assert by_id["dotnet-educational"]["median_ns"] == "999"
    assert by_id["dotnet-optimized"]["status"] == "succeeded"


def test_should_record_verified_head_commit_when_run_routes_runs_in_git_repo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: a real Git repository checkout and stubbed route execution.
    repo = tmp_path / "git-route-repo"
    repo.mkdir()
    shutil.copytree(_REPO_ROOT / "benchmarks", repo / "benchmarks")
    shutil.copytree(_REPO_ROOT / "spec", repo / "spec")
    git_exe = str(fixture_git_executable())
    subprocess.run([git_exe, "-C", str(repo), "init", "-q"], check=True)
    stage_fixture_git(repo)
    subprocess.run([git_exe, "-C", str(repo), "config", "user.email", "t@example.com"], check=True)
    subprocess.run([git_exe, "-C", str(repo), "config", "user.name", "Tester"], check=True)
    subprocess.run([git_exe, "-C", str(repo), "add", "benchmarks/route-names.json"], check=True)
    subprocess.run([git_exe, "-C", str(repo), "commit", "-q", "-m", "init"], check=True)
    head = subprocess.check_output(
        [git_exe, "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    state_rel = _state_root_in_repo(repo, tmp_path)
    _install_runner_stubs(
        monkeypatch,
        execute_hook=lambda store, _plan: {
            "result_bundles": [_write_fake_bundle(store, "dotnet-optimized", "420")]
        },
        check_hook=lambda _bundle: (
            {"outcome": "within_tolerance", "reason": None, "compared_value_count": 16},
            True,
        ),
    )
    # When: running run-routes through the real CLI in the Git checkout.
    code, envelope = invoke_run_routes(
        capsys,
        repo,
        state_rel,
        ["--lock", str(tmp_path / "machine.lock"), "--route", "dotnet-optimized"],
    )
    # Then: the envelope validates against command-envelope.schema.json and binds source_commit.
    assert code == 0
    validate_public_document(_REPO_ROOT, "command-envelope.schema.json", envelope)
    data = require_object(envelope["data"], "summary data")
    assert data["source_commit"] == head
    persisted = load_json(repo / state_rel / SUMMARY_FILENAME, "persisted summary")
    assert persisted["source_commit"] == head
