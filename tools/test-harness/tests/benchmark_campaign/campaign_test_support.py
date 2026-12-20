"""Shared offline fixtures and builders for benchmark_campaign tests."""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path

from hardware_limits.campaign_probes_test_support import (
    advance_git_commit,
    default_probe_hooks,
    init_git_repo,
    make_gpu_memory_envelope,
    stage_host_sys,
)
from kamerton_benchmark.benchmark_campaign.coordinator import CampaignHooks
from kamerton_benchmark.benchmark_campaign.forward_stage import (
    ForwardAttemptExecutor,
    ForwardStageHooks,
)
from kamerton_benchmark.benchmark_campaign.selection import CampaignRoute
from kamerton_benchmark.benchmark_campaign.training_stage import (
    TRAIN_POINT_ID,
    TrainingPlanPrepFn,
    TrainingStageHooks,
)
from kamerton_benchmark.forward_session.reference_record import CHECK_SCHEMA, check_path
from kamerton_benchmark.forward_session.workload_profile import diagnostic_id
from kamerton_benchmark.hardware_limits.acquisition import Acquisition
from kamerton_benchmark.hardware_limits.campaign_probe_state import atomic_write_canonical_json
from kamerton_benchmark.jsonio import JsonObject, canonical_json_bytes, sha256_bytes
from kamerton_benchmark.machine.machine_identity import MACHINE_SCHEMA
from kamerton_benchmark.models import BenchmarkCell, BenchmarkPlan
from kamerton_benchmark.publication.public_rows.routes import resolve_public_route
from kamerton_benchmark.storage.store import ATTEMPT_SCHEMA, FileStore
from kamerton_benchmark.training_timing import ADMITTED, INDEX_SCHEMA, plan_identity
from kamerton_benchmark.training_timing.forward_skip_core import FORWARD_SKIP_RULE
from kamerton_benchmark.training_timing.plan_writer import TrainingPlanOptions

_REPO_ROOT = Path(__file__).resolve().parents[4]
_ALLOC_BYTES = 3072 << 20
_B16K_DIAG_ID = diagnostic_id("network_2", 16384)
TEST_MACHINE_IDENTITY: JsonObject = {
    "schema": MACHINE_SCHEMA,
    "cpu_model_names": ["Synthetic Test CPU"],
    "logical_cpu_count": 8,
    "physical_core_count": 4,
    "thread_siblings": ["0,1"],
    "gpu": None,
}


def create_campaign_fixture_repo(tmp_path: Path) -> tuple[Path, str, Path, Path]:
    """Create a real Git checkout containing all committed benchmark definitions and schemas."""
    repo_root = tmp_path / "repo"
    init_git_repo(repo_root)
    (repo_root / "VERSION").write_text("0.1.0\n", encoding="ascii")
    shutil.copytree(_REPO_ROOT / "benchmarks", repo_root / "benchmarks", dirs_exist_ok=True)
    shutil.copytree(_REPO_ROOT / "spec", repo_root / "spec", dirs_exist_ok=True)
    head = advance_git_commit(repo_root, "fixture-ready.txt")
    sys_root, blas = stage_host_sys(tmp_path)
    return repo_root, head, sys_root, blas


def stage_bundle_report(
    store: FileStore,
    bundle_rel: str,
    *,
    median_ns: int = 1_000_000,
    plan_doc: JsonObject | None = None,
    weights_sha256: str | None = None,
) -> Path:
    """Create canonical report.json (and optional plan.json / init report) inside FileStore."""
    resolved = store.root.resolve(strict=True)
    bundle_dir = resolved / bundle_rel
    bundle_dir.mkdir(parents=True, exist_ok=True)
    report: JsonObject = {
        "schema": "kamerton.benchmark-cell-report/v1",
        "inference_speed": {"status": "observed", "median_ns": str(median_ns)},
    }
    atomic_write_canonical_json(bundle_dir / "report.json", report)
    if plan_doc is not None:
        atomic_write_canonical_json(bundle_dir / "plan.json", plan_doc)
    if weights_sha256 is not None:
        init_report = bundle_dir / "preparation/outputs/report.json"
        atomic_write_canonical_json(
            init_report,
            {
                "outputs": [
                    {
                        "name": "initial_parameters",
                        "sha256": weights_sha256,
                        "byte_count": 1024,
                    }
                ]
            },
        )
    return bundle_dir


def stage_clause4b_forward_bundle(
    store: FileStore,
    bundle_rel: str,
    route_id: str,
    source_commit: str,
    median_ns: int,
) -> Path:
    """Stage report.json, raw.json, and reference-check sidecar for Clause 4b verification."""
    resolved = store.root.resolve(strict=True)
    bundle_dir = resolved / bundle_rel
    bundle_dir.mkdir(parents=True, exist_ok=True)
    plan_id = f"route-{route_id}-{_B16K_DIAG_ID}"
    report: JsonObject = {
        "schema": "kamerton.benchmark-cell-report/v1",
        "plan_id": plan_id,
        "result_identity": f"res-{plan_id}",
        "machine": dict(TEST_MACHINE_IDENTITY),
        "inference_speed": {"status": "observed", "median_ns": str(median_ns)},
    }
    atomic_write_canonical_json(
        bundle_dir / "raw.json",
        {"schema": "kamerton.benchmark-cell-raw/v1", "binding": {"source_commit": source_commit}},
    )
    report_sha = atomic_write_canonical_json(bundle_dir / "report.json", report)
    atomic_write_canonical_json(
        check_path(bundle_dir),
        {
            "schema": CHECK_SCHEMA,
            "outcome": "within_tolerance",
            "binding": {"result_identity": f"res-{plan_id}", "report_sha256": report_sha},
        },
    )
    return bundle_dir


def make_forward_entry(
    route: CampaignRoute,
    store: FileStore,
    *,
    status: str = "succeeded",
    bundle_rel: str | None = None,
    details: JsonObject | None = None,
) -> JsonObject:
    """Build a canonical forward entry and stage its report.json bundle when bundle_rel is set."""
    resolved = store.root.resolve(strict=True)
    raw_median = details.get("median_ns") if details else None
    median_ns = int(str(raw_median)) if raw_median is not None else 1_000_000
    bundle_text: str | None = None
    if bundle_rel is not None:
        stage_bundle_report(store, bundle_rel, median_ns=median_ns)
        bundle_text = bundle_rel
    entry: JsonObject = {
        "route_id": route.route_id,
        "engine_id": route.descriptor.engine_id,
        "backend_id": route.descriptor.backend_id,
        "device": route.descriptor.device,
        "status": status,
        "state_directory": str(resolved),
        "tuning_roots": list(route.tuning_roots),
        "reads_tuning_phase": route.reads_tuning_phase,
        "tuning_fill_status": "not_applicable" if not route.tuning_roots else "completed",
        "result_bundle": bundle_text,
        "median_ns": str(median_ns) if status == "succeeded" else None,
        "reference_check": (
            {
                "outcome": "within_tolerance",
                "reason": None,
                "compared_value_count": 1,
                "retained": True,
            }
            if status == "succeeded"
            else None
        ),
        "error_code": None if status == "succeeded" else "BENCH_ENGINE_FAILED",
        "error_message": None if status == "succeeded" else "synthetic failure",
        "wall_duration_ns": 250_000_000,
    }
    if details:
        entry.update(details)
    return entry


def make_training_entry(
    route_id: str,
    store: FileStore,
    *,
    status: str = "completed",
    bundle_rel: str | None = None,
    details: JsonObject | None = None,
) -> JsonObject:
    """Build a canonical training point entry and stage its report.json when bundle_rel is set."""
    bundle_text: str | None = None
    if bundle_rel is not None:
        stage_bundle_report(store, bundle_rel)
        bundle_text = bundle_rel
    entry: JsonObject = {
        "point_id": TRAIN_POINT_ID,
        "plan_id": plan_identity(route_id, TRAIN_POINT_ID),
        "status": status,
        "outcome": "reached_target_accuracy" if status == "completed" else None,
        "reason": None if status == "completed" else "synthetic_training_failure",
        "result_bundle": bundle_text,
        "error_code": None if status == "completed" else "BENCH_ENGINE_FAILED",
        "wall_duration_ns": 300_000_000,
    }
    if details:
        entry.update(details)
    return entry


def make_training_plan_prep(
    *,
    forward_pass_threshold_seconds: int | None = None,
    source_commit: str | None = None,
    machine_identity: JsonObject | None = None,
    use_public_plan_id: bool = False,
) -> TrainingPlanPrepFn:
    """Build an offline prepare_training_plans stub that writes canonical index + plan files."""

    def _prepare(root: Path, _store: FileStore, options: TrainingPlanOptions) -> JsonObject:
        route_id = options.binding.route_selector
        assert route_id is not None
        out_dir = options.output_directory
        out_dir.mkdir(parents=True, exist_ok=True)
        plan_path = out_dir / f"{route_id}-{TRAIN_POINT_ID}.json"
        plan_bytes = canonical_json_bytes({"route_id": route_id, "point_id": TRAIN_POINT_ID})
        plan_path.write_bytes(plan_bytes)
        plan_sha = sha256_bytes(plan_bytes)
        point_obj: JsonObject = {
            "point_id": TRAIN_POINT_ID,
            "plan_id": plan_identity(route_id, TRAIN_POINT_ID),
            "status": ADMITTED,
            "reason": None,
            "plan": {
                "path": plan_path.relative_to(root).as_posix()
                if plan_path.is_relative_to(root)
                else str(plan_path),
                "sha256": plan_sha,
            },
        }
        if forward_pass_threshold_seconds is not None:
            assert source_commit is not None
            fwd_plan_id = (
                resolve_public_route(root, route_id, accept_route_id=True).plan_id
                if use_public_plan_id
                else f"route-{route_id}"
            )
            point_obj["forward_pass_condition"] = {
                "rule": FORWARD_SKIP_RULE,
                "forward_pass_limit_seconds": forward_pass_threshold_seconds,
                "require_forward_answer_check": True,
                "matching_route_id": route_id,
                "matching_forward_plan_id": fwd_plan_id,
                "matching_network_id": "network_2",
                "matching_batch_size": 16384,
                "matching_forward_profile_id": _B16K_DIAG_ID,
                "expected_source_commit": source_commit,
                "expected_machine_identity": dict(machine_identity or TEST_MACHINE_IDENTITY),
            }
        index_doc: JsonObject = {
            "schema": INDEX_SCHEMA,
            "profiles": [
                {
                    "point_id": TRAIN_POINT_ID,
                    "workload_profile": "benchmarks/profiles/network-2-batch16384.json",
                }
            ],
            "routes": [{"route_id": route_id, "points": [point_obj]}],
        }
        index_path = out_dir / "index.json"
        index_sha = atomic_write_canonical_json(index_path, index_doc)
        return {
            "path": index_path.relative_to(root).as_posix()
            if index_path.is_relative_to(root)
            else str(index_path),
            "sha256": index_sha,
        }

    return _prepare


def make_gpu_mem_pass_runner() -> object:
    """Return a CommandRunner emitting a valid schema-checked GPU memory probe envelope."""
    payload = json.dumps(
        make_gpu_memory_envelope(
            alloc_bytes=_ALLOC_BYTES, before=64 << 20, after=(64 << 20) + _ALLOC_BYTES
        )
    )

    def _runner(argv: Sequence[str], _cwd: Path) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(tuple(argv), 0, payload, "")

    return _runner


def make_campaign_hooks(
    repo_root: Path,
    blas: Path,
    probe_calls: list[tuple[Acquisition, Path | None]],
    *,
    forward_exec: ForwardAttemptExecutor | None = None,
    training_hooks: TrainingStageHooks | None = None,
) -> CampaignHooks:
    """Assemble offline CampaignHooks combining probe stubs, GPU check, and stage hooks."""
    payload = json.dumps(
        make_gpu_memory_envelope(
            alloc_bytes=_ALLOC_BYTES, before=64 << 20, after=(64 << 20) + _ALLOC_BYTES
        )
    )

    def _gpu_runner(argv: Sequence[str], _cwd: Path) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(tuple(argv), 0, payload, "")

    effective_training = training_hooks or TrainingStageHooks(
        prepare_plans=make_training_plan_prep()
    )
    if effective_training.prepare_plans is None:
        effective_training = TrainingStageHooks(
            prepare_plans=make_training_plan_prep(),
            execute_plan=effective_training.execute_plan,
        )
    return CampaignHooks(
        probe_hooks=default_probe_hooks(repo_root, blas, probe_calls),
        gpu_memory_runner=_gpu_runner,
        forward_hooks=ForwardStageHooks(execute_attempt=forward_exec),
        training_hooks=effective_training,
    )


def create_store_job_and_attempt(
    store: FileStore,
    plan_id: str,
    *,
    terminal_status: str | None = None,
    bundle_rel: str | None = None,
    error_code: str | None = None,
) -> tuple[str, str]:
    """Queue a minimal job in FileStore, begin an attempt, and optionally finalize it."""
    cell = BenchmarkCell(
        cell_id="cell-0",
        engine_id="cpp_kokkos",
        backend_id="cpu",
        profile_id="network-2-batch1",
        phase_id="forward",
        operation="forward_session",
        requested_execution={"engine_id": "cpp_kokkos", "backend_id": "kokkos", "device": "cpu"},
        estimated_memory_bytes=1 << 20,
        timeout_seconds=60,
        iteration_batch_size=1,
    )
    raw = canonical_json_bytes({"plan_id": plan_id})
    plan = BenchmarkPlan(
        plan_id=plan_id,
        run_mode="development",
        report_kind="development",
        decision_digests={"MEAS-001": "a" * 64, "SCEN-001": "b" * 64},
        cells=(cell,),
        source_path=f"plans/{plan_id}.json",
        source_byte_count=len(raw),
        source_sha256=sha256_bytes(raw),
        measurement_parameters={},
    )
    rev = int(str(store.load_queue()["revision"]))
    added, _changed = store.add_job(plan, expected_revision=rev, client_request_id=f"add-{plan_id}")
    job_id = str(added["job_id"])
    with store.runner_authority():
        rev2 = int(str(store.load_queue()["revision"]))
        attempt_id = store.begin_attempt(
            job_id,
            expected_revision=rev2,
            client_request_id=f"run-{plan_id}",
            retry_abandoned=False,
        )
        store.claim_cell(
            job_id,
            "cell-0",
            attempt_id,
            retry_abandoned=False,
            abandoned=lambda _attempt: False,
        )
        if terminal_status is not None:
            record: JsonObject = {
                "schema": ATTEMPT_SCHEMA,
                "job_id": job_id,
                "attempt_id": attempt_id,
                "status": terminal_status,
                "superseded_attempt_ids": [],
                "scheduler_wall_duration_ns": 150_000_000,
                **({"result_bundles": [bundle_rel]} if bundle_rel is not None else {}),
                **({"error_code": error_code} if error_code is not None else {}),
            }
            store.finish_attempt(job_id, attempt_id, record)
    return job_id, attempt_id
