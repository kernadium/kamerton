"""Shared test helpers for offline 19-route learning plan and CLI envelope tests."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import JsonObject, canonical_json_bytes, sha256_bytes
from kamerton_benchmark.learning.route_cells import (
    PreparedLearningPlan,
    RouteAdmissionStatus,
)
from kamerton_benchmark.learning.task import LearningTask
from kamerton_benchmark.learning.task_generation import PreparedLearningTask
from kamerton_benchmark.models import load_plan
from kamerton_benchmark.storage.artifacts import file_record
from meas_policy_test_support import install_synthetic_meas_policy


def copy_plan_metadata(root: Path, repository_root: Path) -> None:
    """Copy decision rules, route names, package layouts, and forward-session plans."""
    (root / ".git").mkdir(exist_ok=True)
    for relative in (
        "spec/decisions/SCEN-001.json",
        "spec/engines.json",
        "spec/quality-gates.json",
        "benchmarks/engine-design-reasons.json",
        "benchmarks/route-names.json",
        "benchmarks/forward-session-settings.json",
        "benchmarks/schemas/cell-artifact-manifest.schema.json",
        "benchmarks/schemas/command-envelope.schema.json",
        "benchmarks/schemas/training-report.schema.json",
    ):
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(repository_root / relative, destination)
    install_synthetic_meas_policy(root)
    for source in (repository_root / "spec").glob("*-package-layout.json"):
        shutil.copy2(source, root / "spec" / source.name)
    plans_directory = root / "benchmarks/plans"
    plans_directory.mkdir(parents=True, exist_ok=True)
    for source in (repository_root / "benchmarks/plans").glob("*-forward-session.json"):
        shutil.copy2(source, plans_directory / source.name)


def stub_execution() -> JsonObject:
    """Return a canonical cpu_simd execution descriptor for route tests."""
    return {
        "engine_id": "dotnet_optimized",
        "backend_id": "cpu_simd",
        "provider_id": "project_owned_simd",
        "configuration_id": "dotnet_optimized_cpu_simd_bf16",
        "target_id": "cpu",
        "device_id": "host_cpu",
        "master_dtype": "fp32",
        "compute_dtype": "bf16",
        "accumulation_dtype": "fp32",
        "storage_dtype": "bf16",
        "materialization_permission": "forbid",
    }


def prepared_stub_task(root: Path) -> PreparedLearningTask:
    """Materialize minimal schema-valid workload and task files under build/benchmarks."""
    output_directory = root / "build/benchmarks/learning-task"
    output_directory.mkdir(parents=True, exist_ok=True)
    manifest_path = output_directory / "scenario-manifest.json"
    manifest_path.write_bytes(
        canonical_json_bytes({"schema": "kamerton.learning-scenario-manifest/v1"})
    )
    workload: JsonObject = {
        "schema": "kamerton.benchmark-workload/v1",
        "scenario_manifest": file_record(root, manifest_path),
    }
    workload_path = output_directory / "workload.json"
    workload_path.write_bytes(canonical_json_bytes(workload))
    task_path = output_directory / "task.json"
    task_path.write_bytes(
        canonical_json_bytes(
            {
                "schema": "kamerton.learning-task/v1",
                "reference_initial_state": {},
                "heldout_batches": [],
                "threshold": None,
            }
        )
    )
    return PreparedLearningTask(
        output_directory=output_directory,
        task_path=task_path,
        workload_path=workload_path,
        task=LearningTask(reference_initial_state={}, heldout_batches=(), threshold=None),
        workload_document=workload,
        optimizer_variant="adamw32",
        cached=True,
    )


_STUB_SOURCE_COMMIT = "0" * 40
_STUB_SOURCE_TREE = "1" * 40


def stub_source_identity(_root: Path, **_kwargs: object) -> JsonObject:
    """Return synthetic repository source-identity fields matching live None commit."""
    return {
        "source_commit": None,
        "source_tree": _STUB_SOURCE_TREE,
        "source_object_format": "sha1",
        "source_input_paths": ["src/cpp/hip/CMakeLists.txt"],
        "spec_versions": {"protocol": "1"},
        "file_format_versions": {"tensorpack": "1"},
        "protocol_versions": {"engine_protocol": "1"},
    }


def stub_source_checkout(_root: Path, _engine_id: str) -> JsonObject:
    """Return a matching observed checkout record authenticating stub_source_identity's tree."""
    return {
        "schema": "kamerton.source-checkout/v1",
        "status": "observed",
        "commit": _STUB_SOURCE_COMMIT,
        "consumed_tree": _STUB_SOURCE_TREE,
        "reason": None,
    }


def _measurement_parameters(root: Path) -> JsonObject:
    return {
        "measurement_basis": "ordinary_train_session_completed_work_v1",
        "train_cycle_length": 1,
        "sampling": {
            "interval_count": 9,
            "starts_per_point": 3,
            "interval_schedule": [3, 3, 3],
            "stable_last": 3,
            "stable_ratio_max": "1.10",
        },
        "session_time_budget": {
            "warm_round_target_ns": 500_000_000,
            "warm_minimum_ns": 2_000_000_000,
            "warm_maximum_ns": 30_000_000_000,
            "min_warm_rounds": 6,
            "warm_time_cap_seconds": 600,
            "target_duration_ns": 10_000_000_000,
            "scored_run_budget_seconds": 900,
            "point_wall_time_limit_seconds": 5400,
            "load_compile_budget_seconds": 600,
            "step_safety_limit_seconds": 3600,
            "answer_wait_limit_seconds": 3600,
            "slowdown_ratio_max": "1.10",
            "train_input_byte_limit": 33_554_432,
            "train_input_file_limit": 3072,
            "evidence_byte_limit": 134_217_728,
            "evidence_file_limit": 4096,
            "change": None,
        },
        "fitness": {
            "cpu_busy_percent_max": "5",
            "cpu_observation_seconds": 10,
            "gpu_busy_percent_max": "5",
            "competing_accelerator_processes_max": "0",
            "mains_required": True,
            "power_profile": "performance",
        },
        "lock_identity": str(root / "machine.lock"),
        "precision": {
            "metric": "observed_range_over_median",
            "maximum_ratio": "0.10",
            "positive_estimates_required": True,
        },
    }


def write_admitted_plan(root: Path, prepared_task: PreparedLearningTask) -> Path:
    """Write a minimal single-cell benchmark plan referencing the stub workload."""
    plan_path = prepared_task.output_directory / "plan.json"
    plan_path.write_bytes(
        canonical_json_bytes(
            {
                "schema": "kamerton.benchmark-plan/v1",
                "plan_id": "learning-task-adamw32",
                "run_mode": "development",
                "report_kind": "correctness",
                "publication_eligible": False,
                "decision_digests": {
                    name: sha256_bytes((root / "spec/decisions" / f"{name}.json").read_bytes())
                    for name in ("MEAS-001", "SCEN-001")
                },
                "cells": [
                    {
                        "cell_id": "learning-dotnet-optimized-adamw32",
                        "engine_id": "dotnet_optimized",
                        "backend_id": "cpu_simd",
                        "profile_id": "fashion-mnist-adamw32",
                        "phase_id": "ordinary_train_session_completed_work_v1",
                        "operation": "train",
                        "requested_execution": stub_execution(),
                        "estimated_memory_bytes": 67108864,
                        "timeout_seconds": 60,
                        "iteration_batch_size": 1,
                        "training_profile": file_record(root, prepared_task.workload_path),
                        "route_binding": {
                            "argv": ["/bin/true"],
                            "environment": {},
                            "runtime_inputs": [],
                            "build_outputs": [],
                            "producer_identity_sha256": "0" * 64,
                            "qualification": None,
                            "gpu_device_path": None,
                        },
                    }
                ],
                "measurement_parameters": _measurement_parameters(root),
            }
        )
    )
    return plan_path


def _write_stub_file(path: Path, payload: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path


def install_built_route_stubs(monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
    """Create stub .NET outputs and install route_cells monkeypatches."""
    dotnet_binary = _write_stub_file(root / "build/dotnet/Kamerton.Optimized", b"dotnet-stub")
    dotnet_input = _write_stub_file(root / "src/dotnet/runtime-stub.json", b"{}")
    monkeypatch.setattr(
        "kamerton_benchmark.learning.route_cells.dotnet_outputs",
        lambda base, _engine, _execution: (
            [str(dotnet_binary)],
            [file_record(base, dotnet_binary)],
            [file_record(base, dotnet_input)],
        ),
    )
    monkeypatch.setattr(
        "kamerton_benchmark.learning.route_cells.source_identity",
        stub_source_identity,
    )
    monkeypatch.setattr(
        "kamerton_benchmark.machine.machine_identity.observe_source_checkout",
        stub_source_checkout,
    )
    monkeypatch.setattr(
        "kamerton_benchmark.learning.route_cells.runtime_input_closure",
        lambda _base, _engine, runtime, **_kwargs: list(runtime),
    )
    monkeypatch.setattr(
        "kamerton_benchmark.learning.route_cells._child_environment",
        lambda _base: {"PATH": "/usr/bin"},
    )
    monkeypatch.setattr(
        "kamerton_benchmark.learning.route_discovery.validate_gpu_path", lambda *_a, **_k: None
    )


def stub_learning_check_result(root: Path, prepared_task: PreparedLearningTask) -> JsonObject:
    """Return a schema-valid learningData payload matching the observation schema."""
    return {
        "result": {
            "schema": "kamerton.release-learning-observation/v1",
            "requested_execution": stub_execution(),
            "status": "not_tested",
            "step_count": 0,
            "assessment": None,
            "training_qualification": False,
            "publication_eligible": False,
            "ranking": False,
            "reason": "public_dtype_capability_false",
            "refusal_evidence": {
                "admission_error": {
                    "code": "BENCH_CAPABILITY_EVIDENCED_FALSE",
                    "message": "refused",
                },
                "capability_report_sha256": "0" * 64,
            },
            "workload": file_record(root, prepared_task.workload_path),
            "route_binding_sha256": "0" * 64,
            "route_verification": [
                {"kind": "prepared_measurement_route", "binding_sha256": "0" * 64},
                {"kind": "prepared_measurement_route", "binding_sha256": "0" * 64},
            ],
        },
        "bundle": str(root / "artifacts/run-01"),
        "training_qualification": False,
    }


def install_cli_learning_stubs(
    monkeypatch: pytest.MonkeyPatch,
    root: Path,
    prepared_task: PreparedLearningTask,
    plan_path: Path,
) -> None:
    """Install task preparation, route planning, and check execution stubs for CLI tests."""
    admitted_plan = PreparedLearningPlan(
        prepared_task.output_directory,
        plan_path,
        prepared_task.output_directory / "route-status.json",
        load_plan(root, plan_path),
        (
            RouteAdmissionStatus(
                "dotnet-optimized",
                "dotnet_optimized",
                "cpu_simd",
                "CPU",
                "admitted",
                "learning-dotnet-optimized-adamw32",
                None,
            ),
        ),
    )
    not_admitted_plan = PreparedLearningPlan(
        prepared_task.output_directory,
        None,
        prepared_task.output_directory / "route-status.json",
        None,
        (
            RouteAdmissionStatus(
                "python-jax-cpu",
                "python_jax",
                "cpu_jax",
                "CPU",
                "not_admitted",
                None,
                "BENCH_RUNTIME_IDENTITY: runtime observation is absent; "
                "pass --runtime-observation or --observe-runtime",
            ),
        ),
    )
    monkeypatch.setattr(
        "kamerton_benchmark.learning.task_generation.prepare_learning_task",
        lambda *_args, **_kwargs: prepared_task,
    )
    monkeypatch.setattr(
        "kamerton_benchmark.learning.route_cells.prepare_learning_plan",
        lambda _root, _task, *, options: (
            not_admitted_plan if options.route_selector == "python-jax-cpu" else admitted_plan
        ),
    )
    check_payload = stub_learning_check_result(root, prepared_task)
    monkeypatch.setattr(
        "kamerton_benchmark.learning.cli._execute_check",
        lambda *_args, **_kwargs: check_payload,
    )
