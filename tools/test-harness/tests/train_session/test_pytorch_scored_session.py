"""Live supervised records-only scored PyTorch training point and public bundle replay."""

from __future__ import annotations

import json
import os
import shutil
import sys
from contextlib import closing
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import pytest
from benchmark_adaptive_worker_support import run_queued_job
from benchmark_measurement_support import create_measurement_repository, reference
from benchmark_support import FakeRepository, run_git
from kamerton_benchmark.comparison.identity import PYTORCH_ENGINE_ID, UNRANKED_STATUS
from kamerton_benchmark.comparison.trained_weights import TRAINED_WEIGHTS_LABEL
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.machine.measurement_fitness import assess_environment
from kamerton_benchmark.measurement.measurement_report import derive_measurement_report
from kamerton_benchmark.models import load_plan
from kamerton_benchmark.preview.comparison_anchors import COMPARISON_ANCHORS_PATH
from kamerton_benchmark.publication.same_computation import ROOTS_PATH
from kamerton_benchmark.results.verify import verify_result_bundle
from kamerton_benchmark.runtime import interpreted_runtime, runtime_identity
from kamerton_benchmark.runtime.interpreted_runtime import capture_runtime_identity
from kamerton_benchmark.runtime.interpreted_runtime_contract import interpreted_route_contract
from kamerton_benchmark.runtime.pytorch_fp32_guard import (
    EXPECTED_PYTORCH_FP32_ROWS,
    PYTORCH_FP32_GUARD_PINNED_RUNTIME,
    PYTORCH_FP32_GUARD_SUITE_SHA256,
    build_pytorch_fp32_guard_observation,
)
from kamerton_benchmark.runtime.source_binding import source_projection
from kamerton_benchmark.storage.artifacts import file_record
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.train_session import report as train_session_report
from kamerton_benchmark.train_session.parameters import TRAIN_SESSION_BASIS
from kamerton_benchmark.train_session.replay import verify_train_session_metadata
from measurement_state.state_records_support import bind_records_runtime
from registered_runtimes.test_interpreted_runtime import (
    successful_query,
    synthetic_interpreted_producer,
)

from train_session.pytorch_comparison_worker_support import (
    WORKER_PYTHONPATH,
    write_comparison_worker_package,
)
from train_session.test_train_session_step_safety_live import _validate_train_schema_def

_REPO_ROOT = Path(__file__).resolve().parents[4]
_START_COUNT = 3
_INTERVAL_COUNT = 9
_COMPARISON_EXECUTION: JsonObject = {
    "engine_id": PYTORCH_ENGINE_ID,
    "backend_id": "pytorch",
    "provider_id": "torch",
    "configuration_id": "pytorch_cpu_bf16",
    "target_id": "cpu",
    "device_id": "cpu",
    "master_dtype": "fp32",
    "compute_dtype": "bf16",
    "accumulation_dtype": "fp32",
    "storage_dtype": "bf16",
    "materialization_permission": "forbid",
}


@dataclass(frozen=True, slots=True)
class _PyTorchScoredFixture:
    repository: FakeRepository
    producer: JsonObject
    packages: list[JsonValue]


def _copy_live_specs(root: Path) -> None:
    for relative in (
        Path("spec/python-package-layout.json"),
        Path("spec/assets/consumed-versions.json"),
        Path("spec/canonical-reference-status.json"),
        COMPARISON_ANCHORS_PATH,
        ROOTS_PATH,
    ):
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(_REPO_ROOT / relative, destination)
    live_gates = load_json(_REPO_ROOT / "spec/quality-gates.json", "live quality gates")
    pytorch_gate = next(
        require_object(item, "gate")
        for item in require_array(live_gates["components"], "components")
        if require_object(item, "gate")["component_id"] == PYTORCH_ENGINE_ID
    )
    fake_gates_path = root / "spec/quality-gates.json"
    fake_gates = load_json(fake_gates_path, "fake quality gates")
    components = require_array(fake_gates["components"], "components")
    if not any(
        require_object(item, "gate")["component_id"] == PYTORCH_ENGINE_ID for item in components
    ):
        components.append(pytorch_gate)
        fake_gates_path.write_bytes(canonical_json_bytes(fake_gates))


def _write_fp32_guard(root: Path, identity: JsonObject) -> None:
    rows: list[JsonObject] = [
        {
            "suite": PYTORCH_FP32_GUARD_SUITE_SHA256,
            "device": "cpu",
            "torch": PYTORCH_FP32_GUARD_PINNED_RUNTIME,
            "roster": roster,
            "mode": "fp32",
            "phase": phase,
            "site": site,
            "expected_dtype": "torch.float32",
            "observed_dtype": "torch.float32",
            "elements": elements,
            "max_abs": 0.0,
            "rms": 0.0,
        }
        for roster, phase, site, elements in sorted(EXPECTED_PYTORCH_FP32_ROWS)
    ]
    guard = build_pytorch_fp32_guard_observation(
        rows, device="cpu", source=source_projection(identity)
    )
    (root / "build/fp32-guard.json").write_bytes(canonical_json_bytes(guard))


def _write_pytorch_plan(
    fake: FakeRepository,
    tmp_path: Path,
    launch_suffix: tuple[str, ...],
    producer: JsonObject,
) -> None:
    plan = load_json(fake.plan, "TEST_ONLY plan")
    parameters = require_object(plan["measurement_parameters"], "parameters")
    parameters["lock_identity"] = str(tmp_path / "synthetic-machine.lock")
    cell = require_object(require_array(plan["cells"], "cells")[0], "cell")
    cell.update(
        engine_id=PYTORCH_ENGINE_ID,
        backend_id="pytorch",
        phase_id=TRAIN_SESSION_BASIS,
        operation="train",
        requested_execution=dict(_COMPARISON_EXECUTION),
        route_binding={
            "argv": [sys.executable, *launch_suffix],
            "environment": {
                "PYTHONPATH": os.pathsep.join(
                    (str(fake.root / "src/python/pytorch/src"), *WORKER_PYTHONPATH)
                ),
            },
            "runtime_inputs": [
                reference(fake.root, "build/runtime-identity.json"),
                reference(fake.root, "build/fp32-guard.json"),
                reference(fake.root, str(COMPARISON_ANCHORS_PATH)),
            ],
            "build_outputs": [],
            "producer_identity_sha256": sha256_bytes(canonical_json_bytes(producer)),
            "qualification": None,
            "gpu_device_path": None,
        },
    )
    fake.plan.write_bytes(canonical_json_bytes(plan))


def _create_pytorch_scored_repository(tmp_path: Path) -> _PyTorchScoredFixture:
    tmp_path.mkdir(parents=True, exist_ok=True)
    fake = create_measurement_repository(tmp_path)
    _copy_live_specs(fake.root)
    producer_path = tmp_path / "synthetic-producer.json"
    write_comparison_worker_package(fake.root, producer_path)
    contract = interpreted_route_contract(PYTORCH_ENGINE_ID)
    producer, packages = synthetic_interpreted_producer(
        fake.root, PYTORCH_ENGINE_ID, {"source_commit": "a" * 40, "source_tree": "b" * 40}
    )
    gitignore = fake.root / ".gitignore"
    existing_ignore = gitignore.read_text(encoding="utf-8") if gitignore.exists() else ""
    if "build/\n" not in existing_ignore:
        gitignore.write_text(existing_ignore + "build/\n", encoding="utf-8")
    run_git(fake.root, "add", ".")
    run_git(fake.root, "commit", "--quiet", "-m", "TEST_ONLY synthetic PyTorch comparison repo")
    source = runtime_identity.source_identity(fake.root, engine_id=PYTORCH_ENGINE_ID)
    require_object(producer["source"], "source").update(
        commit=source["source_commit"], tree=source["source_tree"]
    )
    producer_path.write_bytes(canonical_json_bytes(producer))
    identity = capture_runtime_identity(
        fake.root,
        Path(sys.executable),
        producer,
        packages,
        expected_engine_id=PYTORCH_ENGINE_ID,
    )
    identity_path = fake.root / "build/runtime-identity.json"
    identity_path.parent.mkdir(parents=True, exist_ok=True)
    identity_path.write_bytes(canonical_json_bytes(identity))
    _write_fp32_guard(fake.root, identity)
    _write_pytorch_plan(fake, tmp_path, contract.launch_suffix, producer)
    return _PyTorchScoredFixture(fake, producer, packages)


def _reseal_manifest(bundle: Path, paths: tuple[str, ...]) -> None:
    manifest_path = bundle / "manifest.json"
    manifest = load_json(manifest_path, "manifest", canonical=True)
    updated = {relative: file_record(bundle, bundle / relative) for relative in paths}
    files = require_array(manifest["files"], "manifest files")
    manifest["files"] = [
        updated.get(str(require_object(entry, "entry")["path"]), entry) for entry in files
    ]
    manifest_path.write_bytes(canonical_json_bytes(manifest))


def _first_interval_sample(raw: JsonObject) -> JsonObject:
    intervals = require_array(
        require_object(raw["train_session"], "train_session")["intervals"], "intervals"
    )
    return require_object(require_object(intervals[0], "interval")["sample"], "sample")


def _tamper_sample_report(bundle: Path, sample_id: str, *, reseal: bool) -> None:
    relative = f"samples/{sample_id}/outputs/report.json"
    report_path = bundle / relative
    saved = report_path.read_bytes()
    replaced = json.loads(saved)
    digest = replaced["outputs"][0]["sha256"]
    replaced["outputs"][0]["sha256"] = ("1" if digest[0] == "0" else "0") + digest[1:]
    payload = canonical_json_bytes(replaced)
    assert len(payload) == len(saved)
    report_path.write_bytes(payload)
    if reseal:
        _reseal_manifest(bundle, (relative,))


def _tamper_trained_weights_digest(bundle: Path) -> None:
    raw = load_json(bundle / "raw.json", "raw", canonical=True, document_kind="raw")
    sample = _first_interval_sample(raw)
    budget = require_object(sample["session_time_budget"], "session_time_budget")
    digest = str(budget["trained_weights_digest"])
    budget["trained_weights_digest"] = ("1" if digest[0] == "0" else "0") + digest[1:]
    (bundle / "raw.json").write_bytes(canonical_json_bytes(raw))
    report = derive_measurement_report(raw, policy_root=bundle / "route-inputs")
    (bundle / "report.json").write_bytes(canonical_json_bytes(report))
    _reseal_manifest(bundle, ("raw.json", "report.json"))


def _assert_records_only_disposal(bundle: Path) -> None:
    assert [path.name for path in (bundle / "preparation/outputs").iterdir()] == ["report.json"]
    samples = sorted((bundle / "samples").iterdir())
    assert len(samples) >= _START_COUNT + 1
    for sample_dir in samples:
        assert not any((sample_dir / "inputs").iterdir())
        assert [path.name for path in (sample_dir / "outputs").iterdir()] == ["report.json"]


def _assert_tampered_bundles_refused(bundle: Path, scratch: Path) -> None:
    raw = load_json(bundle / "raw.json", "raw", canonical=True, document_kind="raw")
    sample_id = str(_first_interval_sample(raw)["sample_id"])
    with pytest.raises(BenchmarkError, match="update evidence must be an object") as ranked_err:
        verify_train_session_metadata(bundle, raw, selected_engine=None)
    assert ranked_err.value.code == "BENCH_SCHEMA_TYPE"

    mismatched_binding = deepcopy(raw)
    require_object(mismatched_binding["binding"], "binding")["engine_status"] = "registered"
    with pytest.raises(
        BenchmarkError, match="training proof lacks an unranked route binding"
    ) as route_err:
        verify_train_session_metadata(bundle, mismatched_binding, selected_engine=PYTORCH_ENGINE_ID)
    assert route_err.value.code == "BENCH_BASELINE_ADMISSION"

    raw_tampered = scratch / "raw-tampered" / bundle.name
    shutil.copytree(bundle, raw_tampered)
    _tamper_sample_report(raw_tampered, sample_id, reseal=False)
    with pytest.raises(BenchmarkError, match="artifact identity differs") as digest_err:
        verify_result_bundle(raw_tampered)
    assert digest_err.value.code == "BENCH_MANIFEST_DIGEST"

    report_tampered = scratch / "report-tampered" / bundle.name
    shutil.copytree(bundle, report_tampered)
    _tamper_sample_report(report_tampered, sample_id, reseal=True)
    with pytest.raises(BenchmarkError, match="FINISH report bytes differ") as report_err:
        verify_result_bundle(report_tampered)
    assert report_err.value.code == "BENCH_SESSION_REPORT"

    weights_tampered = scratch / "weights-tampered" / bundle.name
    shutil.copytree(bundle, weights_tampered)
    _tamper_trained_weights_digest(weights_tampered)
    with pytest.raises(BenchmarkError, match="replayed train session record differs") as replay_err:
        verify_result_bundle(weights_tampered)
    assert replay_err.value.code == "BENCH_SESSION_REPLAY"


def _isolate_live_host_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Match bind_records_runtime by keeping poll checks real while isolating host power state."""

    def _assess_isolated(
        value: JsonObject | None, profile: JsonValue, *, mains_checked: bool = True
    ) -> list[str]:
        if value is None:
            return assess_environment(value, profile, mains_checked=mains_checked)
        normalized: JsonObject = {
            **value,
            "mains_online_throughout": True,
            "profile_assessable": True,
            "profile_values": [profile],
        }
        return assess_environment(normalized, profile, mains_checked=mains_checked)

    monkeypatch.setattr(train_session_report, "assess_environment", _assess_isolated)


def test_should_verify_scored_records_only_bundle_when_training_unranked_comparison(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a complete records-only repository for an unranked PyTorch training point.
    fixture = _create_pytorch_scored_repository(tmp_path / "repo")
    bind_records_runtime(monkeypatch)
    _isolate_live_host_environment(monkeypatch)
    query_result = successful_query(fixture.producer, fixture.packages)
    monkeypatch.setattr(interpreted_runtime, "run_direct_child", lambda *_args: query_result)
    fake = fixture.repository

    # When: running the queued job end-to-end and replaying the published bundle hardware-free.
    with closing(FileStore(fake.root / "build/benchmark")) as store:
        store.add_job(
            load_plan(fake.root, fake.plan),
            expected_revision=0,
            client_request_id="pytorch-scored-records-only",
        )
        result = run_queued_job(fake.root, store)
        bundle = (store.root / str(require_array(result["result_bundles"], "bundles")[0])).resolve()

    # Then: the public verifier accepts the complete bundle and refuses tampered training evidence.
    receipt = verify_result_bundle(bundle)
    assert receipt["replay_status"] == "verified_byte_exact"
    assert receipt["engine_executed"] is False
    assert receipt["hardware_probed"] is False
    assert int(str(receipt["sample_count"])) >= _START_COUNT + 1

    raw = load_json(bundle / "raw.json", "raw", canonical=True, document_kind="raw")
    report = load_json(bundle / "report.json", "report", canonical=True, document_kind="report")
    proofs = verify_train_session_metadata(bundle, raw, selected_engine=PYTORCH_ENGINE_ID)
    assert len(proofs) >= _START_COUNT + 1
    assert report["training_proof_scope"] == TRAINED_WEIGHTS_LABEL
    assert require_object(report["route_identity"], "route")["result_class"] == UNRANKED_STATUS
    assert require_object(report["training_speed"], "speed")["status"] == "observed"
    assert len(require_array(report["interval_estimates_ns_per_step"], "estimates")) == (
        _INTERVAL_COUNT
    )
    _validate_train_schema_def(report, "trainSessionCellReport")
    _assert_records_only_disposal(bundle)
    _assert_tampered_bundles_refused(bundle, tmp_path / "tampered")
