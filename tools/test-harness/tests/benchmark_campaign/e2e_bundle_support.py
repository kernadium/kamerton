"""Shared real-export bundle builders and Git results helpers for campaign E2E tests."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pytest
from benchmark_source_support import _git_executable
from hardware_limits.campaign_probes.test_campaign_probes_e2e import _customize_report
from hardware_limits.campaign_probes_test_support import (
    add_discovery_files,
    advance_git_commit,
    build_verified_receipt,
    make_fake_builder,
    make_fake_gnu_cxx,
)
from hardware_limits.hardware_limits_cpu_support import (
    create_cpu_roof_probe_fixture,
    recompute_execution_binding_sha256,
)
from hardware_limits.hardware_limits_e2e_support import (
    STRIX_CPU,
    copy_hardware_config,
    stage_fake_sys_and_proc,
)
from kamerton_benchmark.benchmark_campaign.forward_stage import ForwardStageHooks
from kamerton_benchmark.benchmark_campaign.selection import CampaignRoute
from kamerton_benchmark.benchmark_campaign.training_plans import TRAIN_POINT_ID
from kamerton_benchmark.benchmark_campaign.training_stage import TrainingStageHooks
from kamerton_benchmark.forward_session import plan_identity as forward_plan_identity
from kamerton_benchmark.forward_session import reference_check as reference_check_mod
from kamerton_benchmark.hardware_limits.acquisition import Acquisition
from kamerton_benchmark.hardware_limits.campaign_probe_state import atomic_write_canonical_json
from kamerton_benchmark.hardware_limits.campaign_probes import CampaignProbeHooks
from kamerton_benchmark.hardware_limits.context import context_binding, observe_power_policy
from kamerton_benchmark.hardware_limits.probe_reports.cpu_roof_probe_report import (
    load_verified_cpu_roof_probe_report,
)
from kamerton_benchmark.jsonio import (
    JsonObject,
    load_json,
    read_regular_file,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.measurement.measurement_report import RAW_SCHEMA, REPORT_SCHEMA
from kamerton_benchmark.publication.assessment import assess_documents
from kamerton_benchmark.publication.public_rows import export as public_export_mod
from kamerton_benchmark.publication.public_rows.output_check import PYTORCH_ENGINE_IDS
from kamerton_benchmark.publication.public_rows.routes import resolve_public_route
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.training_timing import plan_identity as training_plan_identity
from publication.test_public_result_output_check import (
    _NETWORK2_MEDIAN,
    _record_from_comparison,
    write_sidecar_check,
)

from benchmark_campaign.campaign_test_support import (
    TEST_MACHINE_IDENTITY,
    make_forward_entry,
    make_training_entry,
    make_training_plan_prep,
)

_GIT = str(_git_executable())
_REPO_ROOT = Path(__file__).resolve().parents[4]
FWD_B1_PROFILE = "diagnostic_network_2_batch1_existing_2a_streams"
FWD_B16K_PROFILE = "diagnostic_network_2_batch16384_existing_2a_streams"


def entry_for_staged_forward(
    route: CampaignRoute,
    store: FileStore,
    bundle_rel: str,
    *,
    median_ns: int = 3_456_000,
) -> JsonObject:
    """Build a canonical forward entry pointing to a staged exportable bundle."""
    return make_forward_entry(
        route,
        store,
        details={"result_bundle": bundle_rel, "median_ns": str(median_ns)},
    )


def entry_for_staged_training(route_id: str, store: FileStore, bundle_rel: str) -> JsonObject:
    """Build a canonical training entry pointing to a staged exportable bundle."""
    return make_training_entry(route_id, store, details={"result_bundle": bundle_rel})


@dataclass(frozen=True, slots=True)
class ExportableBundleSpec:
    """Parameters for staging one realistic forward or training result bundle in FileStore."""

    route: CampaignRoute
    bundle_rel: str
    profile_id: str
    operation: str
    source_commit: str
    source_tree: str
    median_ns: int = 3_456_000
    failed_fitness: bool = False
    torch_version: str | None = None
    power_policy: JsonObject | None = None


def decision_digests(root: Path) -> JsonObject:
    """Compute live MEAS-001 and SCEN-001 SHA-256 digests from a repository checkout."""
    return {
        name: sha256_bytes(read_regular_file(root / "spec/decisions" / f"{name}.json"))
        for name in ("MEAS-001", "SCEN-001")
    }


def git_tree_id(repo_root: Path) -> str:
    """Read HEAD^{tree} 40-char SHA from a Git checkout."""
    return subprocess.run(
        (_GIT, "-C", str(repo_root), "rev-parse", "HEAD^{tree}"),
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _write_bundle_profile_and_sidecars(
    root: Path,
    bundle_dir: Path,
    spec: ExportableBundleSpec,
    report: JsonObject,
    training: bool,
) -> None:
    public_route = resolve_public_route(root, spec.route.route_id, accept_route_id=True)
    if training:
        net_profile = load_json(
            root / "benchmarks/profiles/network-2-batch16384.json", "network profile"
        )
        train_profile = load_json(
            root / "benchmarks/profiles/training-network-2-batch16384-adamw32.json",
            "training profile",
        )
        atomic_write_canonical_json(
            bundle_dir / "profile.json",
            {
                **net_profile,
                "optimizer_configuration": train_profile["optimizer_configuration"],
            },
        )
    else:
        profile_src = root / (
            "benchmarks/profiles/network-2-batch1.json"
            if "batch1_" in spec.profile_id
            else "benchmarks/profiles/network-2-batch16384.json"
        )
        (bundle_dir / "profile.json").write_bytes(profile_src.read_bytes())
        check_fields = _record_from_comparison(0.02, {"status": "derived", "passed": True})
        write_sidecar_check(bundle_dir, report, check_fields)
    if spec.torch_version is not None or public_route.engine_id in PYTORCH_ENGINE_IDS:
        atomic_write_canonical_json(
            bundle_dir / "runtime-env.json",
            {"torch_version": spec.torch_version or "2.7.0+rocm10.2.0"},
        )


def stage_exportable_bundle(root: Path, store: FileStore, spec: ExportableBundleSpec) -> Path:
    """Stage raw.json, report.json, manifest.json, profile.json, and check sidecar in FileStore."""
    resolved_store = store.root.resolve(strict=True)
    bundle_dir = resolved_store / spec.bundle_rel
    bundle_dir.mkdir(parents=True, exist_ok=True)
    training = spec.operation == "ordinary_train_session_completed_work_v1"
    public_route = resolve_public_route(root, spec.route.route_id, accept_route_id=True)
    plan_id = (
        training_plan_identity(public_route.route_id, spec.profile_id)
        if training
        else forward_plan_identity(public_route.plan_id, spec.profile_id)
    )
    reason = (
        "fitness_cpu_busy"
        if spec.failed_fitness
        else ("training_numerics_not_verified" if training else "inference_numerics_not_verified")
    )
    raw: JsonObject = {
        "schema": RAW_SCHEMA,
        "decision_digests": decision_digests(root),
        "binding": {"source_commit": spec.source_commit, "source_tree": spec.source_tree},
        "measurement_parameters": {
            "measurement_basis": (
                "ordinary_train_session_completed_work_v1"
                if training
                else "ordinary_forward_session_completed_work_v1"
            ),
            "fitness": {
                "gpu_busy_percent_max": "5",
                "load_average_1m_max": "1.5",
                "competing_accelerator_processes_max": "0",
                "mains_required": True,
                "power_profile": "performance",
            },
        },
        "measurements": [],
        **(
            {
                "session_start": {
                    "host": {"power_profile": {"status": "observed", "value": "performance"}},
                    "power_policy": spec.power_policy,
                }
            }
            if spec.power_policy is not None
            else {}
        ),
    }
    report: JsonObject = {
        "schema": REPORT_SCHEMA,
        "report_kind": "benchmark",
        "qualification": "unqualified",
        "reason": reason,
        "plan_id": plan_id,
        "result_identity": f"res-{plan_id}",
        "requested_execution": dict(spec.route.descriptor.requested_execution),
        "machine": {**dict(TEST_MACHINE_IDENTITY), "cpu_model_names": [STRIX_CPU]},
        "source_checkout": {"commit": spec.source_commit, "commit_matches_bound_source": True},
        "repeatability": {"status": "not_applicable"},
        "inference_speed": {"status": "observed", "median_ns": str(spec.median_ns)},
        "precision": {"range_over_median": "0.02"},
        "interval_estimates_ns_per_forward": [str(spec.median_ns - 50), str(spec.median_ns + 50)],
    }
    if training:
        report["train_session"] = {
            "outcome": "reached_target_accuracy",
            "limit_reason": None,
            "median_step_ns": str(spec.median_ns),
        }
    atomic_write_canonical_json(bundle_dir / "raw.json", raw)
    atomic_write_canonical_json(bundle_dir / "report.json", report)
    atomic_write_canonical_json(
        bundle_dir / "manifest.json",
        {"schema": "kamerton.cell-artifact-manifest/v1", "result_identity": f"res-{plan_id}"},
    )
    _write_bundle_profile_and_sidecars(root, bundle_dir, spec, report, training)
    return bundle_dir


def install_e2e_bundle_verifier(monkeypatch: pytest.MonkeyPatch) -> None:
    """Allow staged synthetic bundles to exercise real assess_documents and row projection."""
    monkeypatch.setattr(public_export_mod, "verify_result_bundle", lambda _bundle: {})

    def _assess(bundle: Path, repo: Path) -> JsonObject:
        raw = load_json(bundle / "raw.json", "raw", canonical=True, document_kind="raw")
        report = load_json(bundle / "report.json", "report", canonical=True, document_kind="report")
        return assess_documents(raw, report, decision_digests(repo))

    def _extract_steps(report: JsonObject) -> JsonObject:
        speed = require_object(report["inference_speed"], "inference_speed")
        median = int(str(speed["median_ns"]))
        return {
            "median_step_ns": str(median),
            "spread": {"range_over_median": "0.02"},
            "step_estimates_ns": [str(median - 50), str(median + 50)],
        }

    monkeypatch.setattr(public_export_mod, "assess_result_bundle", _assess)
    monkeypatch.setattr(public_export_mod, "extract_training_step_times", _extract_steps)
    monkeypatch.setattr(
        reference_check_mod, "bound_reference_median", lambda _root, _bundle: _NETWORK2_MEDIAN
    )


def commit_results_checkout(results_root: Path) -> str:
    """Commit exported results/ and run-durations/ into a real Git checkout and return HEAD."""
    subprocess.run((_GIT, "-C", str(results_root), "init", "-q"), check=True, capture_output=True)
    subprocess.run(
        (_GIT, "-C", str(results_root), "add", "results", "run-durations"),
        check=True,
        capture_output=True,
    )
    subprocess.run(
        (
            _GIT,
            "-C",
            str(results_root),
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@invalid",
            "commit",
            "-qm",
            "exported campaign results",
        ),
        check=True,
        capture_output=True,
    )
    return subprocess.run(
        (_GIT, "-C", str(results_root), "rev-parse", "HEAD"),
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def make_verified_cpu_probe_hooks(
    tmp_path: Path,
) -> tuple[Path, str, Path, JsonObject, CampaignProbeHooks]:
    """Create a Git checkout with verifiable CPU roof-probe hooks for real load_device_limits."""
    sys_root, proc_root, gpu_device = stage_fake_sys_and_proc(tmp_path)
    blas = add_discovery_files(sys_root, gpu_device, tmp_path)
    fixture = create_cpu_roof_probe_fixture(tmp_path / "e2e-cpu-probes")
    repo_root = fixture.repository_root
    (repo_root / "VERSION").write_text("0.1.0\n", encoding="ascii")
    shutil.copytree(_REPO_ROOT / "benchmarks", repo_root / "benchmarks", dirs_exist_ok=True)
    shutil.copytree(_REPO_ROOT / "spec", repo_root / "spec", dirs_exist_ok=True)
    copy_hardware_config(repo_root)
    subprocess.run((_GIT, "-C", str(repo_root), "add", "VERSION", "benchmarks", "spec"), check=True)
    head = advance_git_commit(repo_root, "e2e-ready.txt")
    binding = require_object(fixture.document["execution_binding"], "binding")
    require_object(binding["cpu"], "cpu")["model_name"] = STRIX_CPU
    new_bind = recompute_execution_binding_sha256(binding)
    binding["sha256"] = new_bind
    for role in ("compute", "memory_bandwidth"):
        require_object(fixture.document[role], role)["execution_binding_sha256"] = new_bind
    power = observe_power_policy(sys_root, gpu_pci_bus_id=None, proc_root=proc_root)

    def _acquire(plan: Acquisition, _lock: Path | None) -> JsonObject:
        args = plan.native_arguments
        size = int(args[args.index("--matrix-rows") + 1])
        doc = _customize_report(fixture.document, size, target="cpu")
        plan.report.parent.mkdir(parents=True, exist_ok=True)
        plan.report.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        verified = load_verified_cpu_roof_probe_report(plan.report, repository_root=repo_root)
        ctx = context_binding(verified.artifact, power, power, {})
        return build_verified_receipt(
            repo_root,
            fixture.executable_path,
            plan.report,
            cast(JsonObject, binding["source"]),
            ctx,
        )

    hooks = CampaignProbeHooks(
        command_runner=make_fake_builder(repo_root, []),
        acquire_fn=_acquire,
        blas_search_paths=(blas,),
        gnu_cxx_compiler=make_fake_gnu_cxx(tmp_path),
        cpu_runtime_verifier=lambda _build, _bin: None,
    )
    return repo_root, head, sys_root, power, hooks


def make_exportable_stage_hooks(
    repo_root: Path,
    store: FileStore,
    binding: tuple[str, str],
    power_policy: JsonObject,
) -> tuple[ForwardStageHooks, TrainingStageHooks]:
    """Return offline forward/training hooks that stage exportable bundles for every point."""
    head, tree = binding
    fwd_stage_seen: dict[str, int] = {}

    def _fwd(route: CampaignRoute, attempt: int) -> JsonObject:
        stage_num = fwd_stage_seen.get(route.route_id, 0) + 1
        fwd_stage_seen[route.route_id] = stage_num
        profile = FWD_B1_PROFILE if stage_num == 1 else FWD_B16K_PROFILE
        bundle_rel = f"bundles/fwd-{route.route_id}-{stage_num}-a{attempt}"
        stage_exportable_bundle(
            repo_root,
            store,
            ExportableBundleSpec(
                route, bundle_rel, profile, "forward", head, tree, power_policy=power_policy
            ),
        )
        return entry_for_staged_forward(route, store, bundle_rel)

    def _train(route: CampaignRoute, _plan: Path, attempt: int) -> JsonObject:
        bundle_rel = f"bundles/train-{route.route_id}-a{attempt}"
        stage_exportable_bundle(
            repo_root,
            store,
            ExportableBundleSpec(
                route,
                bundle_rel,
                TRAIN_POINT_ID,
                "ordinary_train_session_completed_work_v1",
                head,
                tree,
                power_policy=power_policy,
            ),
        )
        return entry_for_staged_training(route.route_id, store, bundle_rel)

    return (
        ForwardStageHooks(execute_attempt=_fwd),
        TrainingStageHooks(prepare_plans=make_training_plan_prep(), execute_plan=_train),
    )
