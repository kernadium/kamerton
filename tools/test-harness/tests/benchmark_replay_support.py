"""Consistently re-digested adversarial mutations for development replay tests."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from pathlib import Path

from kamerton_benchmark.jsonio import (
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.measurement.measurement_report import RAW_SCHEMA
from kamerton_benchmark.publication.child_observation import DIRECT_SCOPE, SCHEMA
from kamerton_benchmark.storage.artifacts import file_record


def _reference(name: str, digest: str) -> JsonObject:
    return {
        "name": name,
        "path": "inputs/" + name,
        "contract_id": "kamerton:tensorpack:1.0",
        "media_type": "application/vnd.kamerton.tensorpack.v1",
        "byte_count": "64",
        "sha256": digest * 64,
    }


def synthetic_completion(request: JsonObject, outputs: list[JsonObject]) -> JsonObject:
    """Complete test-only ordinary custody, never actual numerical or timing evidence."""
    return {
        "request_id": request["request_id"],
        "request_sha256": sha256_bytes(canonical_json_bytes(request)),
        "status": "success",
        "exit_code": 0,
        "resolved_execution": deepcopy(request["requested_execution"]),
        "outputs": [*outputs],
    }


def synthetic_execution(ordinal: int) -> tuple[JsonObject, JsonObject, JsonObject]:
    """Existing repeatability unit fixture, shared by post-clock sample controls."""
    binding: JsonObject = {
        "engine_id": "TEST_ONLY_FAKE",
        "source_commit": "a" * 40,
        "source_tree": "b" * 40,
        "executable_sha256": "c" * 64,
        "executable_byte_count": 64,
        "producer_identity_sha256": "d" * 64,
        "build_configuration": {"runtime_version": "TEST_ONLY_FAKE"},
        "environment": {"PINNED_AUTOTUNING": "same"},
        "gpu_device_path": "/TEST_ONLY_FAKE/device",
        "runtime_inputs": [{"path": "runtime/library", "byte_count": 64, "sha256": "e" * 64}],
    }
    request: JsonObject = {
        "request_id": "request-" + str(ordinal),
        "verb": "train",
        "requested_execution": {"engine_id": "TEST_ONLY_FAKE", "compute_dtype": "bf16"},
        "configuration": {"seed": "123", "step_count": 2},
        "inputs": [_reference("parameters", "1"), _reference("step_00000000_input", "2")],
    }
    report = synthetic_completion(
        request, [_reference("next_parameters", "3"), _reference("next_optimizer_state", "4")]
    )
    return binding, request, report


class DiagnosticWorker:
    """Synthetic ordinary completion with real fixture-file custody and optional sidecar."""

    def __init__(self, bundle: Path, *, missing: bool = False) -> None:
        self.bundle, self.missing = bundle, missing

    def execute(
        self,
        relative_work_directory: str,
        timeout_seconds: int,
        operation: str = "capabilities",
        *,
        measure: bool = True,
    ) -> JsonObject:
        assert timeout_seconds > 0 and operation in {"capabilities", "init", "train"}
        assert measure is True
        directory = self.bundle / relative_work_directory / "outputs"
        request = load_json(directory.parent / "request.json", "synthetic request")
        (directory / "capability.json").write_bytes(b"{}")
        declared = require_object(
            require_array(request["expected_outputs"], "outputs")[0], "output"
        )
        report = synthetic_completion(
            request,
            [
                {
                    **declared,
                    "byte_count": "2",
                    "sha256": sha256_bytes(b"{}"),
                }
            ],
        )
        (directory / "report.json").write_bytes(canonical_json_bytes(report))
        return {
            "status": "succeeded",
            "exit_code": 0,
            "duration_ns": 1,
            "descendant_cleanup_status": "linux_subreaper_procfs_no_survivor_observed",
            "stdout": {},
            "stderr": {},
            "timing_scope": "fixture_only",
            "child_affinity_observation": {
                "schema": SCHEMA,
                "status": "observed",
                "process_id": 123,
                "cpus": [3, 4],
                "sample_count": 1,
                "consistent": True,
                "scope": DIRECT_SCOPE,
            },
            "completion_files": [
                file_record(directory.parent, directory / name)
                for name in ("report.json", "capability.json")
            ],
            **({} if self.missing else {"utilization": diagnostic()}),
        }


def mutate_raw_and_rebind_manifest(bundle: Path) -> None:
    raw = load_json(bundle / "raw.json", "cell raw", canonical=True)
    if "train_session" in raw:
        metadata = require_object(raw["train_session"], "train_session")
        first = require_object(require_array(metadata["intervals"], "intervals")[0], "first")
        host = require_object(require_object(first["after"], "after")["host"], "host")
        host["mains"] = {"status": "offline"}
    else:
        first_pair = require_object(require_array(raw["pairs"], "pairs")[0], "first pair")
        first_sample = require_object(
            require_array(first_pair["A"], "A samples")[0], "first sample"
        )
        duration = first_sample["duration_ns"]
        assert isinstance(duration, int) and not isinstance(duration, bool)
        first_sample["duration_ns"] = duration + 1
    _rewrite_raw_and_manifest(bundle, raw, {})


def mutate_request_and_rebind_manifest(bundle: Path) -> None:
    raw = load_json(bundle / "raw.json", "cell raw", canonical=True)
    records = _first_sample_records(raw)
    request_path = next(path for path in records if path.endswith("/request.json"))
    request = load_json(bundle / request_path, "request", canonical=True)
    request["request_id"] = "request-" + "f" * 64
    records[request_path].update(_write_document(bundle, request_path, request))
    _rewrite_raw_and_manifest(bundle, raw, {request_path: records[request_path]})


def _mutate_evidence_and_rebind_bundle(bundle: Path, mutate: Callable[[JsonObject], None]) -> None:
    raw = load_json(bundle / "raw.json", "cell raw", canonical=True)
    records = _capability_records(bundle, raw)
    evidence_path = next(path for path in records if path.endswith("/capability.json"))
    report_path = next(path for path in records if path.endswith("/report.json"))
    evidence = load_json(bundle / evidence_path, "evidence", canonical=True)
    mutate(evidence)
    records[evidence_path].update(_write_document(bundle, evidence_path, evidence))

    report = load_json(bundle / report_path, "engine report", canonical=True)
    output = require_object(require_array(report["outputs"], "outputs")[0], "output")
    output["byte_count"] = str(records[evidence_path]["byte_count"])
    output["sha256"] = records[evidence_path]["sha256"]
    records[report_path].update(_write_document(bundle, report_path, report))
    _rewrite_raw_and_manifest(
        bundle,
        raw,
        {evidence_path: records[evidence_path], report_path: records[report_path]},
    )


def mutate_producer_and_rebind_bundle(bundle: Path) -> None:
    """Forge evidence producer identity while preserving every local digest."""

    def _forge_producer(evidence: JsonObject) -> None:
        evidence["producer_identity_sha256"] = "f" * 64

    _mutate_evidence_and_rebind_bundle(bundle, _forge_producer)


def mutate_device_scope_and_rebind_bundle(bundle: Path) -> None:
    """Forge the evidence device while preserving its report and bundle digests."""

    def _forge_device(evidence: JsonObject) -> None:
        device = require_object(evidence["device_key"], "evidence device")
        device["engine_id"] = "forged_engine"

    _mutate_evidence_and_rebind_bundle(bundle, _forge_device)


def mutate_nested_reference_and_rebind_bundle(bundle: Path) -> None:
    """Forge a nested capability reference while preserving every local digest."""

    raw = load_json(bundle / "raw.json", "cell raw", canonical=True)
    records = _capability_records(bundle, raw)
    report_path = next(path for path in records if path.endswith("/report.json"))
    report = load_json(bundle / report_path, "engine report", canonical=True)
    capabilities = require_object(report["capabilities"], "capabilities")
    first_row = require_object(
        require_array(capabilities["predicate_rows"], "predicate rows")[0], "predicate row"
    )
    reference = require_object(first_row["evidence_reference"], "evidence reference")
    reference["producer_identity_sha256"] = "f" * 64
    records[report_path].update(_write_document(bundle, report_path, report))
    _rewrite_raw_and_manifest(bundle, raw, {report_path: records[report_path]})


def _first_sample_records(raw: JsonObject) -> dict[str, JsonObject]:
    if "train_session" in raw:
        intervals = require_array(
            require_object(raw["train_session"], "train_session")["intervals"], "intervals"
        )
        sample = require_object(require_object(intervals[0], "interval")["sample"], "sample")
    else:
        warmup = raw["warmup"]
        samples = (
            warmup if isinstance(warmup, list) else require_object(warmup, "warmup")["samples"]
        )
        sample = require_object(
            require_array(samples, "samples")[0],
            "sample",
        )
    return {
        str(require_object(value, "record")["path"]): require_object(value, "record")
        for value in require_array(sample["artifact_files"], "artifact files")
    }


def _capability_records(bundle: Path, raw: JsonObject) -> dict[str, JsonObject]:
    if raw["schema"] != RAW_SCHEMA:
        return _first_sample_records(raw)
    manifest = load_json(bundle / "manifest.json", "manifest", canonical=True)
    return {
        str(require_object(value, "file")["path"]): require_object(value, "file")
        for value in require_array(manifest["files"], "files")
        if str(require_object(value, "file")["path"]).startswith("capabilities/")
    }


def _write_document(bundle: Path, relative: str, document: JsonObject) -> JsonObject:
    serialized = canonical_json_bytes(document)
    (bundle / relative).write_bytes(serialized)
    return {
        "byte_count": len(serialized),
        "path": relative,
        "sha256": sha256_bytes(serialized),
    }


def _rewrite_raw_and_manifest(
    bundle: Path,
    raw: JsonObject,
    changed_records: dict[str, JsonObject],
) -> None:
    changed_records["raw.json"] = _write_document(bundle, "raw.json", raw)
    manifest = load_json(bundle / "manifest.json", "manifest", canonical=True)
    for value in require_array(manifest["files"], "manifest files"):
        record = require_object(value, "manifest file")
        changed = changed_records.get(str(record["path"]))
        if changed is not None:
            record.update(changed)
    (bundle / "manifest.json").write_bytes(canonical_json_bytes(manifest))


def diagnostic() -> JsonObject:
    return {
        "schema": "kamerton.benchmark-utilization-diagnostic/v1",
        "measurement_claim": "none",
        "publication_eligible": False,
        "interpretation": "warning_context_not_kernel_performance_proof",
        "sampler_interval_ns": 1_000_000_000,
        "sampler_counter_read_cpu_ns": 30,
        "perturbation_status": "unqualified_in_window_observer_no_subtraction",
        "observer_mode": "enabled",
        "owned_root_reaped": True,
        "gpu_window_status": "insufficient_or_unavailable_samples",
        "affinity": [3, 7],
        "effective_cpu_ratio": "1/2",
        "cpu_status": "observed",
        "process_tree_cpu_ns": 500_000_000,
        "wall_ns": 1_000_000_000,
        "cpu_basis_points": 10000,
        "cpu_source": "linux_joined_child_rusage_user_plus_system_including_exec_guard",
        "cpu_accounting_scope": (
            "kernel_wait_accounted_tree_not_exhaustive_descendant_observation"
        ),
        "cpu_total_status": "unassessable",
        "cpu_basis_points_scope": "wait_accounted_fraction_not_complete_tree_utilization",
        "gpu_scope": "device_wide_not_process_attributed",
        "gpu_status": "unassessable",
        "gpu_counters": [],
        "unsupported_counters": "non_unified_cgroup_and_non_amdgpu_busy_counters",
    }


def gpu_control(document: JsonObject, mutation: str) -> str | None:
    counter: JsonObject = {
        "counter": "card0/gpu_busy_percent",
        "device_driver_identity": (
            "/sys/devices/pci0000:00/0000:01:00.0|/sys/bus/pci/drivers/amdgpu"
        ),
        "status": "observed",
        "percent_sum": 0,
        "sample_count": 2,
    }
    document["gpu_status"] = "observed"
    document["gpu_window_status"] = "interval_samples"
    document["gpu_counters"] = [counter]
    if mutation == "gpu_empty":
        document["gpu_counters"] = []
        return "BENCH_UTILIZATION_COUNTER"
    if mutation == "gpu_total":
        counter["percent_sum"] = 201
        return "BENCH_UTILIZATION_COUNTER"
    if mutation == "gpu_duplicate":
        document["gpu_counters"] = [counter, deepcopy(counter)]
        return "BENCH_UTILIZATION_COUNTER"
    return None


__all__ = [
    "diagnostic",
    "gpu_control",
    "mutate_device_scope_and_rebind_bundle",
    "mutate_nested_reference_and_rebind_bundle",
    "mutate_producer_and_rebind_bundle",
    "mutate_raw_and_rebind_manifest",
    "mutate_request_and_rebind_manifest",
]
