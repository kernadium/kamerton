"""Shared fixtures for untimed training tuning fill, recovery, and adoption tests."""

from __future__ import annotations

from pathlib import Path
from typing import cast

from kamerton_benchmark.benchmark_campaign.selection import CampaignRoute
from kamerton_benchmark.benchmark_campaign.state import (
    CAMPAIGN_STATE_FILENAME,
    StageRuntime,
    load_or_init_campaign_state,
)
from kamerton_benchmark.benchmark_campaign.training_plans import TRAIN_POINT_ID
from kamerton_benchmark.jsonio import JsonObject, canonical_json_bytes, sha256_bytes
from kamerton_benchmark.publication.same_computation import (
    PHASE_VARIABLE,
    STORE_VARIABLE,
    same_computation,
    tuning_choices,
)
from kamerton_benchmark.storage.artifacts import file_record
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.training_timing import TRAIN_SESSION_LABEL
from learning.learning_route_support import _measurement_parameters, copy_plan_metadata
from training_timing.training_plan_support import scored_train_session_report

REPO_ROOT = Path(__file__).resolve().parents[4]

_REAL_JAX_CONTEXT: JsonObject = {
    "device": "gfx1151",
    "target": "rocm",
    "driver": "71726434",
    "loaded_gpu_libraries": ["libamdhip64.so.7"],
    "packages": {"jax": "0.12.0"},
    "python": "3.14.10",
    "xla_flags": "",
    "locks": {"python_jax": "a" * 64},
}


def write_jax_fusion(store: Path, namespace: str, filename: str) -> Path:
    """Create a host-valid JAX context and one per-fusion autotune choice file."""
    ns_dir = store / "jax-autotune" / namespace
    ns_dir.mkdir(parents=True, exist_ok=True)
    (ns_dir / "context.json").write_bytes(canonical_json_bytes(_REAL_JAX_CONTEXT))
    fusion_dir = ns_dir / "xla_gpu_per_fusion_autotune_cache_dir"
    fusion_dir.mkdir(exist_ok=True)
    target = fusion_dir / filename
    target.write_bytes(f"fusion-{filename}".encode())
    return target


def write_real_training_plan(repo_root: Path, route: CampaignRoute) -> tuple[Path, JsonObject]:
    """Write a canonical ordinary_train_session_completed_work_v1 plan valid under load_plan."""
    copy_plan_metadata(repo_root, REPO_ROOT)
    wdir = repo_root / "build/benchmark/workloads"
    wdir.mkdir(parents=True, exist_ok=True)
    manifest = wdir / "scenario-manifest.json"
    manifest.write_bytes(canonical_json_bytes({"schema": "kamerton.scenario-manifest/v1"}))
    step_in, step_tgt = wdir / "step0-in.tpk", wdir / "step0-tgt.tpk"
    step_in.write_bytes(b"in0")
    step_tgt.write_bytes(b"tgt0")
    workload = wdir / f"{route.route_id}-workload.json"
    workload.write_bytes(
        canonical_json_bytes(
            {
                "schema": "kamerton.benchmark-workload/v1",
                "scenario_manifest": file_record(repo_root, manifest),
                "steps": [
                    {
                        "input": file_record(repo_root, step_in),
                        "target": file_record(repo_root, step_tgt),
                    }
                ],
            }
        )
    )
    decisions = {
        name: sha256_bytes((repo_root / "spec/decisions" / f"{name}.json").read_bytes())
        for name in ("MEAS-001", "SCEN-001")
    }
    plan_id = f"{route.route_id}-training-{TRAIN_POINT_ID}"
    params = {**_measurement_parameters(repo_root), "state_retention": "records_only_diagnostic_v1"}
    plan_doc: JsonObject = {
        "schema": "kamerton.benchmark-plan/v1",
        "label": TRAIN_SESSION_LABEL,
        "plan_id": plan_id,
        "run_mode": "development",
        "report_kind": "benchmark",
        "publication_eligible": False,
        "decision_digests": cast(JsonObject, decisions),
        "cells": [
            {
                "cell_id": f"{plan_id}-cell",
                "engine_id": route.descriptor.engine_id,
                "backend_id": route.descriptor.backend_id,
                "profile_id": TRAIN_POINT_ID,
                "phase_id": "ordinary_train_session_completed_work_v1",
                "operation": "train",
                "requested_execution": route.descriptor.requested_execution,
                "estimated_memory_bytes": 67_108_864,
                "timeout_seconds": 1800,
                "iteration_batch_size": 1,
                "training_profile": file_record(repo_root, workload),
                "route_binding": {
                    "argv": ["/bin/true"],
                    "environment": {"PATH": "/usr/bin"},
                    "runtime_inputs": [],
                    "build_outputs": [],
                    "producer_identity_sha256": "0" * 64,
                    "qualification": None,
                    "gpu_device_path": "/sys/class/drm/card1/device",
                },
            }
        ],
        "measurement_parameters": params,
    }
    plan_path = repo_root / f"build/benchmark/training-plans/{route.route_id}/plans/{plan_id}.json"
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_bytes(canonical_json_bytes(plan_doc))
    return plan_path, plan_doc


def stage_scored_training_bundle(
    store: FileStore,
    bundle_rel: str,
    route: CampaignRoute,
    tuning_store: Path,
    tamper: dict[str, object] | None = None,
) -> JsonObject:
    """Write a scored training bundle with optional tuning-digest or store/phase tampering."""
    overrides = tamper or {}
    bundle_dir = store.create_directory(Path(bundle_rel))
    report = scored_train_session_report(
        estimates=["1000", "1035", "1070"], frozen={"W": 1, "R_warm": 6, "N": 10}
    )
    (bundle_dir / "report.json").write_bytes(canonical_json_bytes(report))
    recorded_store = (
        str(tuning_store.with_name("other-tuning"))
        if overrides.get("wrong_store") is True
        else str(tuning_store)
    )
    env: dict[str, str] = {"PATH": "/usr/bin", STORE_VARIABLE: recorded_store}
    phase = overrides.get("phase", "replay" if route.reads_tuning_phase else None)
    if isinstance(phase, str):
        env[PHASE_VARIABLE] = phase
    same_comp = same_computation(env, ["/bin/true"], [0, 1], None, route.tuning_roots)
    bad_sha = overrides.get("choices_sha")
    if isinstance(bad_sha, str):
        same_comp = {**same_comp, "tuning_choices_sha256": bad_sha}
    raw: JsonObject = {
        "report_kind": "benchmark",
        "binding": {
            "environment": cast(JsonObject, env),
            "same_computation": same_comp,
            "tuning_choices_sha256": same_comp["tuning_choices_sha256"],
        },
    }
    (bundle_dir / "raw.json").write_bytes(canonical_json_bytes(raw))
    return {
        "status": "succeeded",
        "job_id": "job-train-1",
        "attempt_id": "att-train-1",
        "result_bundles": [bundle_rel],
        "scheduler_wall_duration_ns": 5_000_000,
    }


def stage_runtime(repo_root: Path, store: FileStore) -> StageRuntime:
    """Create a campaign StageRuntime backed by an initialized campaign state handle."""
    handle, _created = load_or_init_campaign_state(repo_root, store.root / CAMPAIGN_STATE_FILENAME)
    return StageRuntime(repo_root, store, handle, lambda: False)


def jax_digest(tuning_store: Path) -> str:
    """Return the canonical sha256 digest of the JAX tuning-store manifest."""
    manifest = tuning_choices(("jax-autotune",), {STORE_VARIABLE: str(tuning_store)})
    return sha256_bytes(canonical_json_bytes(manifest))
