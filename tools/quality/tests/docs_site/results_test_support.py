"""Shared synthetic results checkout and release-fixture helpers for docs-site tests."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from decimal import Decimal
from pathlib import Path
from typing import Literal, cast

from kamerton_benchmark.forward_session.reference.asset_refusal import (
    BF16_NONDISCRIMINATING_REASON,
)
from kamerton_benchmark.hardware_limits.hardware_device_specs import (
    TheoreticalDevice,
    load_theoretical_device,
)
from kamerton_benchmark.hardware_limits.task_limits import (
    DeviceLimits,
    TaskWork,
    TrainingTaskWork,
)
from kamerton_benchmark.hardware_limits.theoretical_limits import evaluate_forward_ceiling
from kamerton_benchmark.hardware_limits.training_ceiling import evaluate_training_ceiling
from kamerton_benchmark.hardware_limits.work_model.ladder import MeasuredRung
from kamerton_benchmark.hardware_limits.work_model.model_types import MatrixFormat
from kamerton_benchmark.jsonio import JsonObject, canonical_json_bytes, require_object
from kamerton_benchmark.publication.public_rows.output_check import (
    SmokeMetrics,
    forward_output_check,
    training_output_check,
)
from kamerton_benchmark.publication.public_rows.routes import (
    public_result_routes,
    public_route_document,
    resolve_public_route,
)
from kamerton_benchmark.publication.public_rows.work import registered_point_work
from kamerton_quality.coverage_execution.coverage_environment_hosts import selected_test_executable
from kamerton_quality.docs_site.results import (
    RESULTS_PROBE_EVIDENCE_SCHEMA,
    ResultsPin,
)

from tools.quality.tests.docs_site.build_test_support import create_docs_repository

ROOT = Path(__file__).resolve().parents[4]
STRIX_DEVICE_PATH = Path("benchmarks/hardware/devices/strix-halo.json")
DIGEST_A = "a" * 64
DIGEST_B = "b" * 64
BF16_FORMAT = MatrixFormat(operand="bf16", accumulation="fp32", output="fp32")
FP32_FORMAT = MatrixFormat(operand="fp32", accumulation="fp32", output="fp32")
N2_B1 = "diagnostic_network_2_batch1_existing_2a_streams"
N2_B16K = "diagnostic_network_2_batch16384_existing_2a_streams"
N2_TRAIN = "network_2_batch16384_adamw32"


def git(root: Path, *args: str) -> str:
    command = [
        selected_test_executable(ROOT, "git"),
        "-C",
        str(root),
        "-c",
        "user.name=Example",
        "-c",
        "user.email=author@example.invalid",
        *args,
    ]
    return subprocess.check_output(command, stderr=subprocess.PIPE, text=True).strip()


def pin_checkout(checkout: Path) -> ResultsPin:
    git(checkout, "add", ".")
    git(checkout, "commit", "--allow-empty", "-qm", "Synthetic example")
    return ResultsPin(checkout, git(checkout, "rev-parse", "HEAD"))


def put_result(checkout: Path, data: bytes) -> Path:
    folder = checkout / "results"
    folder.mkdir(exist_ok=True)
    path = folder / f"{hashlib.sha256(data).hexdigest()}.json"
    path.write_bytes(data)
    return path


def base_document(*, kamerton_version: str = "0.1.0") -> JsonObject:
    return {
        "format_version": 1,
        "kamerton_version": kamerton_version,
        "profile_id": N2_B1,
        "route": {
            "engine_id": "cpp_hip",
            "backend_id": "rocm_hip",
            "provider_id": "hipblaslt",
            "plan_id": "cpp-hip-forward-session",
            "name": "C++ HIP",
            "ranked": True,
            "target": "GPU",
            "number_type": "bf16",
        },
        "operation": "forward",
        "outcome": "preview",
        "measurements": {
            "median": "122.5",
            "unit": "ns/forward",
            "repeat_count": 8,
            "spread_range_over_median": "0.01",
        },
        "output_check": forward_output_check(
            outcome="passed",
            metrics=SmokeMetrics("0.032", "0.1", 251, False),
            tolerance_status="no_evidence",
            tolerance_reason=BF16_NONDISCRIMINATING_REASON,
        ),
    }


def fill_did_not_run_rows(
    root: Path, checkout: Path, *, skip: frozenset[tuple[str, str]] = frozenset()
) -> None:
    points = (
        (N2_B1, "forward"),
        (N2_B16K, "forward"),
        (N2_TRAIN, "ordinary_train_session_completed_work_v1"),
    )
    for route in public_result_routes(root):
        for profile, operation in points:
            if (route.plan_id, profile) in skip:
                continue
            document = base_document()
            document["route"] = public_route_document(route)
            document["profile_id"] = profile
            document["operation"] = operation
            document["outcome"] = "did_not_run"
            document["measurements"] = {"reason_code": "unsupported"}
            document["output_check"] = (
                forward_output_check(
                    outcome="not_checked", reason_code="did_not_run", tolerance_status=None
                )
                if operation == "forward"
                else training_output_check()
            )
            if not route.ranked and operation == "ordinary_train_session_completed_work_v1":
                document["training_label"] = "trained weights, not complete optimizer state"
            put_result(checkout, canonical_json_bytes(document))


def release_run_context(revision: str, tree: str) -> JsonObject:
    return {
        "format_version": 1,
        "command": {"status": "recorded", "template_id": "preview_forward_network2_batch1_v1"},
        "source_revision": {"status": "recorded", "value": revision},
        "source_tree": {"status": "recorded", "value": tree},
        "machine": {"status": "recorded", "class": "laptop", "power_mode": "balanced"},
        "runtime": {"status": "recorded", "id": "cpp_hip", "version": "1.2.3", "mode": "native"},
        "known_defects": {"status": "reviewed", "ids": []},
    }


def strix_device() -> TheoreticalDevice:
    return load_theoretical_device(ROOT, STRIX_DEVICE_PATH)


def gpu_limits(
    *,
    ops_per_sec: float = 28e12,
    bytes_per_sec: float = 195e9,
    cache_bytes: int = 4 * 1024 * 1024,
) -> dict[str, DeviceLimits]:
    rung = MeasuredRung(
        context_sha256=DIGEST_A,
        provider="rocblas",
        report_sha256=DIGEST_B,
        matrix_format=BF16_FORMAT,
        matrix_shape=(4096, 4096, 4096),
        operations_per_second=ops_per_sec,
        memory_bytes_per_second=bytes_per_sec,
        memory_working_set_bytes=1024**3,
        device="gfx1151",
        power_profile="performance",
        cache_bytes=cache_bytes,
        gpu_architecture="gfx1151",
        power_policy_sha256="1" * 64,
    )
    return {"GPU": DeviceLimits(device="GPU", rungs=(rung,))}


def forward_ceiling(
    profile_id: str,
    target_device: Literal["CPU", "GPU"],
    median_ns: str,
    *,
    limits: dict[str, DeviceLimits] | None,
    device: TheoreticalDevice | None,
) -> JsonObject:
    work = cast(TaskWork, registered_point_work(ROOT, profile_id, "forward", "bf16"))
    return evaluate_forward_ceiling(
        work,
        target_device,
        limits=limits,
        device=device,
        observed_ns=Decimal(median_ns),
    )


def training_ceiling(
    target_device: Literal["CPU", "GPU"],
    median_ns: str,
    *,
    limits: dict[str, DeviceLimits] | None,
    device: TheoreticalDevice | None,
) -> JsonObject:
    work = cast(
        TrainingTaskWork,
        registered_point_work(ROOT, N2_TRAIN, "ordinary_train_session_completed_work_v1", "bf16"),
    )
    return evaluate_training_ceiling(
        work,
        target_device,
        limits=limits,
        device=device,
        observed_ns=Decimal(median_ns),
    )


def forward_row(
    plan_id: str,
    profile_id: str,
    median: str,
    machine_ref: JsonObject | None,
    *,
    tol_reason: str = BF16_NONDISCRIMINATING_REASON,
) -> JsonObject:
    doc = base_document()
    doc["route"] = public_route_document(resolve_public_route(ROOT, plan_id))
    doc["profile_id"] = profile_id
    doc["measurements"] = {
        "median": median,
        "unit": "ns/forward",
        "repeat_count": 8,
        "spread_range_over_median": "0.02",
    }
    doc["output_check"] = forward_output_check(
        outcome="passed",
        metrics=SmokeMetrics("0.042", "0.1", 251, False),
        tolerance_status="no_evidence",
        tolerance_reason=tol_reason,
    )
    if machine_ref is not None:
        doc["machine_reference"] = machine_ref
    return doc


def training_row(plan_id: str, median: str, machine_ref: JsonObject | None) -> JsonObject:
    doc = base_document()
    doc["route"] = public_route_document(resolve_public_route(ROOT, plan_id))
    doc["profile_id"] = N2_TRAIN
    doc["operation"] = "ordinary_train_session_completed_work_v1"
    doc["measurements"] = {
        "median": median,
        "unit": "ns/training-step",
        "repeat_count": 8,
        "spread_range_over_median": "0.015",
    }
    doc["output_check"] = training_output_check()
    if machine_ref is not None:
        doc["machine_reference"] = machine_ref
    return doc


def write_probe_evidence(
    path: Path,
    *,
    commit: str,
    device_id: str = "strix-halo",
    cpu_cache: int | None = None,
    gpu_cache: int | None = 4 * 1024 * 1024,
) -> Path:
    targets: dict[str, dict[str, object]] = {}
    if cpu_cache is not None:
        targets["CPU"] = {"cache_bytes": cpu_cache, "probe_report_sha256s": [DIGEST_B]}
    if gpu_cache is not None:
        targets["GPU"] = {"cache_bytes": gpu_cache, "probe_report_sha256s": [DIGEST_B]}
    payload = {
        "schema": RESULTS_PROBE_EVIDENCE_SCHEMA,
        "results_commit": commit,
        "device_id": device_id,
        "targets": targets,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def put_run_durations(
    checkout: Path,
    route_ids: tuple[str, ...],
    *,
    source_commit: str | None = None,
) -> Path:
    """Write a canonical run_routes duration summary under checkout/run-durations/."""
    durations_dir = checkout / "run-durations"
    durations_dir.mkdir(exist_ok=True)
    per_route_ns = 60_000_000_000
    summary: JsonObject = {
        "schema": "kamerton.route-run-summary/v1",
        "kind": "run_routes",
        "dry_run": False,
        "device_filter": "all",
        "tuning_fill": "auto",
        "tuning_store": None,
        "workload_profile": "benchmarks/profiles/network-2-batch1.json",
        "selected_count": len(route_ids),
        "succeeded_count": len(route_ids),
        "failed_count": 0,
        "summary_path": None,
        "output_path": None,
        "publication_eligible": False,
        **({"source_commit": source_commit} if source_commit is not None else {}),
        "wall_duration_ns": max(1, len(route_ids)) * per_route_ns,
        "routes": [
            {
                "route_id": route_id,
                "status": "succeeded",
                "wall_duration_ns": per_route_ns,
            }
            for route_id in route_ids
        ],
    }
    target = durations_dir / "01-fwd.json"
    target.write_bytes(canonical_json_bytes(summary) + b"\n")
    return target


def stage_cli_docs_release_fixture(
    tmp_path: Path,
    checkout: Path,
    *,
    fail_output_check: bool = False,
    exceed_theoretical: bool = False,
    include_run_durations: bool = True,
) -> tuple[Path, ResultsPin, ResultsPin]:
    """Stage a release-complete docs repo and pinned results checkout."""
    docs_root = create_docs_repository(tmp_path / "docs-repo")
    (docs_root / "VERSION").write_text("0.1.0\n", encoding="ascii")
    shutil.copy2(ROOT / "benchmarks/comparison-anchors.json", docs_root / "benchmarks")
    shutil.copytree(
        ROOT / "benchmarks/hardware", docs_root / "benchmarks/hardware", dirs_exist_ok=True
    )
    shutil.copytree(
        ROOT / "benchmarks/schemas", docs_root / "benchmarks/schemas", dirs_exist_ok=True
    )
    profiles = docs_root / "benchmarks/profiles"
    profiles.mkdir(exist_ok=True)
    for name in (
        "network-2-batch1.json",
        "network-2-batch16384.json",
        "training-network-2-batch16384-adamw32.json",
    ):
        shutil.copy2(ROOT / "benchmarks/profiles" / name, profiles / name)
    anchors = docs_root / "benchmarks/plans/comparison-anchors"
    anchors.mkdir(parents=True, exist_ok=True)
    for anchor_file in (ROOT / "benchmarks/plans/comparison-anchors").glob("*.json"):
        shutil.copy2(anchor_file, anchors / anchor_file.name)
    definition = json.loads((docs_root / "benchmarks/benchmark-definition.json").read_bytes())
    allowed_plans = {entry["path"] for entry in definition["timing_plans"]}
    for plan_file in (docs_root / "benchmarks/plans").glob("*-forward-session.json"):
        if plan_file.relative_to(docs_root).as_posix() not in allowed_plans:
            plan_file.unlink()
    code_scope = docs_root / "src/python/jax"
    code_scope.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "src/python/jax/README.md", code_scope)
    (docs_root / ".gitignore").write_text("/build/\n", encoding="utf-8")
    git(docs_root, "init", "--object-format=sha1", "-q")
    source = pin_checkout(docs_root)
    source_tree = git(docs_root, "rev-parse", f"{source.revision}^{{tree}}")
    median_ns = "300000" if exceed_theoretical else "1950000"
    machine_ref = forward_ceiling(
        N2_B1, "GPU", median_ns, limits=gpu_limits(), device=strix_device()
    )
    assert require_object(machine_ref["audit"], "audit")["engine_exceeds_theoretical"] is (
        exceed_theoretical
    )
    row = forward_row("python-jax-gpu-forward-session", N2_B1, median_ns, machine_ref)
    if fail_output_check:
        row["output_check"] = forward_output_check(
            outcome="failed", reason_code="nonfinite_output", tolerance_status=None
        )
    run_context = release_run_context(source.revision, source_tree)
    runtime = require_object(run_context["runtime"], "runtime")
    runtime["id"] = "python_jax"
    runtime["mode"] = "compiled"
    row["run_context"] = run_context
    put_result(checkout, canonical_json_bytes(row))
    fill_did_not_run_rows(
        docs_root, checkout, skip=frozenset({("python-jax-gpu-forward-session", N2_B1)})
    )
    if include_run_durations:
        put_run_durations(checkout, ("python-jax-gpu",), source_commit=source.revision)
    pinned = pin_checkout(checkout)
    probe_evidence = write_probe_evidence(
        tmp_path / "cli-probe-evidence.json",
        commit=pinned.revision,
    )
    data = ResultsPin(checkout, pinned.revision, hardware_limits_path=probe_evidence)
    return docs_root, data, source
