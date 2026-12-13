"""Pure sidecar/replay and stop-clock controls, never a real engine qualification."""

from __future__ import annotations

import os
import time
from fractions import Fraction
from pathlib import Path
from typing import cast

import pytest
from benchmark_measurement_support import create_measurement_repository
from benchmark_replay_support import DiagnosticWorker, diagnostic, gpu_control, synthetic_execution
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    require_array,
    require_object,
)
from kamerton_benchmark.measurement import measurement_samples
from kamerton_benchmark.measurement.measurement_execution import MeasurementContext
from kamerton_benchmark.measurement.measurement_work import SampleInvocation
from kamerton_benchmark.models import load_plan
from kamerton_benchmark.ordinary.ordinary_requests import capability_request
from kamerton_benchmark.publication.child_observation import ChildAffinityObserver
from kamerton_benchmark.publication.same_computation import same_computation
from kamerton_benchmark.storage import artifacts
from kamerton_benchmark.storage.artifacts import (
    file_record,
    verify_utilization,
    verify_utilization_role,
)
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.supervision import worker


@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param("none", id="valid"),
        pytest.param("cpu_zero", id="genuine_cpu_zero"),
        pytest.param("total_claim", id="false_complete_tree"),
        pytest.param("digest", id="digest"),
        pytest.param("ratio", id="ratio"),
        pytest.param("missing_cpu", id="missing_cpu"),
        pytest.param("fake_zero", id="fake_zero"),
        pytest.param("gpu_zero", id="genuine_gpu_zero"),
        pytest.param("gpu_total", id="gpu_total"),
        pytest.param("gpu_duplicate", id="gpu_duplicate"),
        pytest.param("gpu_empty", id="gpu_empty"),
    ],
)
def test_should_authenticate_diagnostics_when_sidecar_counters_are_replayed(
    tmp_path: Path, mutation: str
) -> None:
    # Given: a synthetic immutable sidecar, with one optional adjacent identity/semantic fault.
    identity = "sample-" + "a" * 64
    path = tmp_path / "samples" / identity / "utilization.json"
    path.parent.mkdir(parents=True)
    document = diagnostic()
    expected = None
    if mutation == "cpu_zero":
        document["process_tree_cpu_ns"] = 0
        document["cpu_basis_points"] = 0
    elif mutation == "total_claim":
        document["cpu_total_status"] = "observed"
        expected = "BENCH_PUBLIC_SCHEMA"
    elif mutation == "ratio":
        document["cpu_basis_points"] = 5000
        expected = "BENCH_UTILIZATION_RATIO"
    elif mutation in {"missing_cpu", "fake_zero"}:
        document["process_tree_cpu_ns"] = None
        if mutation == "fake_zero":
            document["cpu_status"] = "unassessable"
            document["cpu_basis_points"] = 0
        expected = "BENCH_UTILIZATION_RATIO"
    elif mutation.startswith("gpu"):
        expected = gpu_control(document, mutation)
    path.write_bytes(canonical_json_bytes(document))
    sample: JsonObject = {"sample_id": identity, "utilization": file_record(tmp_path, path)}
    if mutation == "digest":
        path.write_bytes(canonical_json_bytes({**document, "sampler_counter_read_cpu_ns": 31}))
        expected = "BENCH_UTILIZATION_IDENTITY"
    # When: the existing replay reader authenticates bytes, schema and derived quantities.
    if expected is None:
        observed = verify_utilization(tmp_path, sample)
    else:
        with pytest.raises(BenchmarkError) as refused:
            verify_utilization(tmp_path, sample)
        observed = refused.value.code
    # Then: real zero observations pass, but missing, tampered or impossible counters refuse.
    assert observed == (expected or path.relative_to(tmp_path).as_posix())


def test_should_refuse_current_replay_when_sample_has_no_sidecar(tmp_path: Path) -> None:
    # Given: retained historical bytes are not a current-valid diagnostic sample.
    sample: JsonObject = {"sample_id": "sample-" + "a" * 64}
    # When: the current reader is asked to authenticate the missing sidecar.
    with pytest.raises(BenchmarkError) as refused:
        verify_utilization(tmp_path, sample)
    # Then: it refuses instead of admitting historical absence as current evidence.
    assert refused.value.code == "BENCH_SCHEMA_TYPE"


def test_should_finalize_sampler_after_stop_when_worker_clock_ends(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a fake capabilities invocation and deterministic start/stop clock.
    events: list[str] = []

    class FakeSampler:
        def __init__(self, *, enabled: bool, observe_gpu: bool = True) -> None:
            assert enabled
            assert isinstance(observe_gpu, bool)
            events.append("prepare")
            self.child_affinity = ChildAffinityObserver()

        def finish(self) -> JsonObject:
            events.append("finalize")
            return diagnostic()

    def clock() -> int:
        events.append("clock")
        return len(events)

    monkeypatch.setattr(worker, "UtilizationSampler", FakeSampler)
    monkeypatch.setattr(time, "perf_counter_ns", clock)
    monkeypatch.setattr(
        worker,
        "_open_relative_directory",
        lambda *_args: os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY),
    )
    monkeypatch.setattr(
        worker,
        "_run_engine",
        lambda *_args: (b"", b"", "completed", "linux_subreaper_procfs_no_survivor_observed", 0),
    )
    # When: the existing worker prepares, clocks and finalizes one no-work invocation.
    response = worker._execute(
        -1,
        -1,
        {
            "kind": "execute",
            "timeout_milliseconds": 1,
            "work_directory": "samples/fake",
            "operation": "capabilities",
            "measure": True,
            "engine_id": "dotnet_educational",
            "observe_utilization": True,
        },
    )
    # Then: counter preparation/finalization are outside the clock and leave engine success intact.
    assert events == ["prepare", "clock", "clock", "finalize"]
    assert response["status"] == "succeeded" and response["utilization"] == diagnostic()


@pytest.mark.parametrize(
    "field,value",
    [
        pytest.param("wall_ns", 0, id="zero_wall"),
        pytest.param("wall_ns", 999_999_999, id="short_window"),
        pytest.param("effective_cpu_ratio", "0", id="zero_capacity"),
        pytest.param("effective_cpu_ratio", "3", id="capacity_exceeds_affinity"),
        pytest.param("effective_cpu_ratio", "1/0", id="invalid_capacity"),
        pytest.param("affinity", [3, 3], id="duplicate_affinity"),
        pytest.param("owned_root_reaped", False, id="no_joined_child"),
        pytest.param("observer_mode", "disabled_qualification_control", id="disabled_observer"),
    ],
)
def test_should_refuse_cpu_semantic_fault_when_schema_independent_guard_is_checked(
    field: str, value: JsonValue
) -> None:
    # Given: one adjacent semantic fault in otherwise validated synthetic counter data.
    document = diagnostic()
    document[field] = value
    if field == "effective_cpu_ratio" and value == "3":
        document["cpu_basis_points"] = int(Fraction(500_000_000 * 10000, 1_000_000_000) / 3)
    # When: the ratio join itself is checked independently of overlapping schema constraints.
    with pytest.raises(BenchmarkError) as refused:
        artifacts._verify_cpu_utilization(document)
    # Then: deleting a semantic guard cannot hide behind the schema's earlier rejection.
    assert refused.value.code == "BENCH_UTILIZATION_RATIO"


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param("zero_count", id="zero_count"),
        pytest.param("one_point", id="one_point"),
        pytest.param("missing_sum", id="missing_sum"),
        pytest.param("fabricated_unavailable", id="fabricated_unavailable"),
        pytest.param("mixed_status", id="mixed_status"),
        pytest.param("missing_binding", id="missing_binding"),
        pytest.param("bad_window", id="bad_window"),
        pytest.param("disabled_observer", id="disabled_observer"),
        pytest.param("empty", id="empty_valid_window"),
    ],
)
def test_should_refuse_gpu_semantic_fault_when_schema_independent_guard_is_checked(
    fault: str,
) -> None:
    # Given: genuine observed zero, then one adjacent count/status/binding violation.
    document = diagnostic()
    gpu_control(document, "gpu_zero")
    counters = document["gpu_counters"]
    assert isinstance(counters, list) and isinstance(counters[0], dict)
    counter = counters[0]
    if fault in {"zero_count", "one_point"}:
        counter["sample_count"] = 0 if fault == "zero_count" else 1
    elif fault == "missing_sum":
        counter["percent_sum"] = None
    elif fault == "fabricated_unavailable":
        document["gpu_status"] = "unassessable"
        counter["status"] = "unassessable"
    elif fault == "mixed_status":
        counter.update(status="unassessable", percent_sum=None, sample_count=0)
    elif fault == "missing_binding":
        counter["device_driver_identity"] = None
    elif fault == "disabled_observer":
        document["observer_mode"] = "disabled_qualification_control"
    elif fault == "empty":
        document["gpu_counters"] = []
    else:
        document["gpu_window_status"] = "insufficient_or_unavailable_samples"
    # When: counter semantic joins are enforced independently of public schema overlap.
    with pytest.raises(BenchmarkError) as refused:
        artifacts._verify_gpu_utilization(document)
    # Then: no point, missing, mixed or fabricated observation masquerades as interval busy.
    assert refused.value.code == "BENCH_UTILIZATION_COUNTER"


def test_should_refuse_noncanonical_bytes_when_sidecar_identity_matches(tmp_path: Path) -> None:
    # Given: the right digest of a valid diagnostic with an impermissible trailing LF.
    identity = "sample-" + "a" * 64
    path = tmp_path / "samples" / identity / "utilization.json"
    path.parent.mkdir(parents=True)
    path.write_bytes(canonical_json_bytes(diagnostic()) + b"\n")
    sample: JsonObject = {"sample_id": identity, "utilization": file_record(tmp_path, path)}
    # When: replay authenticates those exact bytes before accepting their decoded fields.
    with pytest.raises(BenchmarkError) as refused:
        verify_utilization(tmp_path, sample)
    # Then: matching a digest alone does not waive the canonical envelope.
    assert refused.value.code == "BENCH_JSON_CANONICAL"


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param("sample", id="escaping_sample"),
        pytest.param("reference", id="escaping_reference"),
    ],
)
def test_should_validate_identity_before_read_when_sidecar_path_escapes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    # Given: an escaping identity or reference, and a reader which must never be reached.
    sample: JsonObject = {
        "sample_id": "../../outside" if fault == "sample" else "sample-" + "a" * 64,
        "utilization": {"path": "../../outside", "byte_count": 0, "sha256": "0" * 64},
    }
    monkeypatch.setattr(
        artifacts, "read_regular_file", lambda *_args: pytest.fail("read before path admission")
    )
    # When: the current reader first admits the exact derived identity and declared location.
    with pytest.raises(BenchmarkError) as refused:
        verify_utilization(tmp_path, sample)
    # Then: no escaped content is touched, even if it exists outside the bundle.
    assert refused.value.code == (
        "BENCH_SAMPLE_IDENTITY" if fault == "sample" else "BENCH_UTILIZATION_IDENTITY"
    )


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param("none", id="none"),
        pytest.param("missing", id="missing"),
        pytest.param("duplicate", id="duplicate"),
        pytest.param("other_sample", id="other_sample"),
        pytest.param("different_digest", id="different_digest"),
    ],
)
def test_should_require_exact_diagnostic_role_when_training_file_closure_is_checked(
    fault: str,
) -> None:
    # Given: a referenced diagnostic and an independently retained sample file census.
    relative = "samples/sample-" + "a" * 64 + "/utilization.json"
    reference: JsonObject = {"path": relative, "byte_count": 1, "sha256": "a" * 64}
    records: list[JsonValue] = [dict(reference)]
    if fault == "missing":
        records = []
    elif fault == "duplicate":
        records *= 2
    elif fault == "other_sample":
        records = [{"path": relative.replace("a" * 64, "b" * 64)}]
    elif fault == "different_digest":
        records = [{**reference, "sha256": "b" * 64}]
    # When: the existing closure reader binds the diagnostic's role.
    if fault == "none":
        verify_utilization_role(records, reference)
        observed = None
    else:
        with pytest.raises(BenchmarkError) as refused:
            verify_utilization_role(records, reference)
        observed = refused.value.code
    # Then: training cannot carry an unreferenced, missing, extra or substituted diagnostic.
    assert observed == (None if fault == "none" else "BENCH_SAMPLE_FILES")


@pytest.mark.parametrize(
    "missing", [pytest.param(False, id="present"), pytest.param(True, id="absent")]
)
def test_should_retain_mandatory_sidecar_when_sample_producer_receives_worker_diagnostics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: bool
) -> None:
    # Given: a fake worker result, not a live engine or numerical evidence.
    repository = create_measurement_repository(tmp_path, kind="correctness")
    root = repository.root
    plan = load_plan(root, repository.plan)
    cell = plan.cells[0]
    store = FileStore(tmp_path / "state")
    bundle = store.create_directory(Path("work/fixture"))
    fake = DiagnosticWorker(bundle, missing=missing)
    expected: JsonObject = {
        "job_id": "fixture",
        "cell_id": "cell",
        "plan_sha256": "plan",
        "result_identity": "result",
        "binding_sha256": "binding",
        "requested_execution_sha256": "execution",
    }
    monkeypatch.setattr(measurement_samples, "require_not_cancelled", lambda *_args: None)

    def prepare(
        _root: Path, _storage: object, _work: object, invocation: SampleInvocation
    ) -> JsonObject:
        request = capability_request(invocation.request_id, cell.requested_execution)
        request["inputs"] = synthetic_execution(0)[1]["inputs"]
        (invocation.directory / "request.json").write_bytes(canonical_json_bytes(request))
        return request

    monkeypatch.setattr(measurement_samples, "prepare_measurement_sample", prepare)
    synthetic_binding = synthetic_execution(0)[0]
    synthetic_binding["same_computation"] = same_computation({}, ["fixture"], [3, 4], None, ())
    synthetic_binding["requested_execution"] = cell.requested_execution
    context = MeasurementContext(
        root=root,
        store=store,
        bundle=bundle,
        plan=plan,
        cell=cell,
        profile={},
        expected=expected,
        binding=synthetic_binding,
        lock=None,
        worker=cast(worker.WorkerClient, fake),
        attempt_id="synthetic-utilization",
    )

    def produce() -> JsonObject:
        return measurement_samples.run_measurement_sample(
            context, expected, {"arm": "A", "pair_index": 0, "ordinal": 0}, 2, measure=True
        )

    # When: the real existing sample producer retains the worker's sidecar, or refuses its absence.
    if missing:
        with pytest.raises(BenchmarkError) as refused:
            produce()
        observed: str | int = refused.value.code
    else:
        sample = produce()
        relative = verify_utilization(bundle, sample)
        records = require_array(sample["artifact_files"], "files")
        reference = require_object(sample["utilization"], "reference")
        assert relative == reference["path"]
        verify_utilization_role(records, reference)
        assert {Path(str(require_object(record, "file")["path"])).name for record in records} == {
            "request.json",
            "report.json",
            "capability.json",
            "worker-response.json",
            "invocation-observation.json",
            "utilization.json",
        }
        observed = len(records)
    # Then: all six roles include invocation custody, or missing sidecar retains its refusal.
    assert observed == ("BENCH_SCHEMA_TYPE" if missing else 6)
