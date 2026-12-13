"""Authenticated required-type admission through discovery into ordinary preparation."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from inference.test_benchmark_inference_output_loss import _execution
from inference.test_benchmark_inference_policy import _capability_fixture, _route_execution
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    parse_json_bytes,
    require_array,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.measurement import measurement_execution
from kamerton_benchmark.measurement.capability_answers import _verify_route_answer_proof
from kamerton_benchmark.measurement.measurement_admission import (
    _require_selected_dtype_support,
    verify_route_capability_answers,
)
from kamerton_benchmark.measurement.measurement_execution import MeasurementContext
from kamerton_benchmark.models import BenchmarkCell, BenchmarkPlan
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.supervision.worker import WorkerClient

from capability_admission.test_benchmark_capability_answers import answer_fixture


@pytest.mark.parametrize(
    "dtype", [pytest.param("bf16", id="compute-type"), pytest.param("fp32", id="storage-type")]
)
@pytest.mark.parametrize(
    "copies", [pytest.param(0, id="missing-predicate"), pytest.param(2, id="duplicate-predicate")]
)
def test_should_reject_incomplete_required_join_when_selected_dtype_has_no_unique_predicate(
    dtype: str, copies: int
) -> None:
    # Given: both required dtype identities with one missing or duplicated retained join.
    execution = _execution("bf16") | {"storage_dtype": "fp32"}
    rows: list[JsonValue] = [
        {"predicate_id": f"none.none.none.{value}.type_present", "predicate_value": True}
        for value in ("bf16", "fp32")
        for _ in range(copies if value == dtype else 1)
    ]
    # When: the defensive admission boundary checks its already-authenticated row set.
    with pytest.raises(BenchmarkError) as failure:
        _require_selected_dtype_support({"predicate_rows": rows}, execution)
    # Then: the absent/ambiguous join branch itself fires, not an evidenced-false stop.
    assert failure.value.code == "BENCH_ROUTE_CAPABILITY"
    assert str(failure.value) == "selected dtype predicate is absent"


def _discovery(
    directory: Path,
    operation: str,
    answer: JsonValue,
    negative_dtype: str,
) -> JsonObject:
    execution = _route_execution("bf16") | {"storage_dtype": "fp32"}
    dtypes: list[JsonValue] = [
        {
            "dtype": dtype,
            "type_present": answer if dtype == negative_dtype else True,
            "library_accelerated": False,
            "native_matrix_core_on_this_device": False,
        }
        for dtype in ("bf16", "fp32")
    ]
    raw = _capability_fixture(
        directory, "implemented", execution=execution, dtype_predicates=dtypes
    )
    path = directory / "capabilities/outputs/report.json"
    report = load_json(path, "SYNTHETIC discovery")
    if operation == "train":
        require_object(report["capabilities"], "capabilities")["training_state_residency"] = [
            {"resolved_execution": execution, "status": "implemented"}
        ]
        path.write_bytes(canonical_json_bytes(report))
    return raw


class _DiscoveryWorker:
    """Retain synthetic producer output at the normal supervised completion seam."""

    def __init__(self, source: Path, bundle: Path) -> None:
        self.source = source / "capabilities"
        self.destination = bundle / "capabilities"
        self.calls: list[str] = []

    def execute(self, verb: str, *_arguments: object, **_keywords: object) -> JsonObject:
        self.calls.append(verb)
        assert verb == "capabilities", "ordinary initialization or sampling was dispatched"
        for path in ("outputs/report.json", "outputs/capability.json"):
            (self.destination / path).write_bytes((self.source / path).read_bytes())
        for stream_file in sorted(self.source.glob("stream-*.bin")):
            (self.destination / stream_file.name).write_bytes(stream_file.read_bytes())
        assert (self.destination / "request.json").read_bytes() == (
            self.source / "request.json"
        ).read_bytes()
        return load_json(self.source / "worker-response.json", "SYNTHETIC completion")


@pytest.mark.parametrize(
    "operation", [pytest.param("train", id="training"), pytest.param("forward", id="inference")]
)
@pytest.mark.parametrize(
    ("answer", "dtype"),
    [
        pytest.param(False, "bf16", id="compute-evidenced-false"),
        pytest.param(False, "fp32", id="storage-evidenced-false"),
        pytest.param("not_claimed", "bf16", id="compute-unknown-proceeds"),
        pytest.param("not_claimed", "fp32", id="storage-unknown-proceeds"),
        pytest.param(True, "bf16", id="optional-library-and-matrix-false-proceed"),
    ],
)
def test_should_stop_only_required_evidenced_false_when_discovery_precedes_ordinary_work(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
    answer: JsonValue,
    dtype: str,
) -> None:
    # Given: a complete synthetic public capability envelope, proof joins and actual request.
    raw = _discovery(tmp_path / "producer", operation, answer, dtype)
    stopped = answer is False
    calls: list[str] = []
    with closing(FileStore(tmp_path / "state")) as store:
        bundle = store.create_directory(Path("work/cell"))
        worker = _DiscoveryWorker(tmp_path / "producer", bundle)
        context = MeasurementContext(
            root=tmp_path,
            store=store,
            bundle=bundle,
            plan=cast(
                BenchmarkPlan, SimpleNamespace(measurement_parameters={}, report_kind="benchmark")
            ),
            cell=cast(
                BenchmarkCell,
                SimpleNamespace(
                    operation=operation,
                    requested_execution=raw["requested_execution"],
                    timeout_seconds=5,
                    effective_preparation_timeout_seconds=5,
                ),
            ),
            profile={},
            expected={},
            binding=require_object(raw["binding"], "binding"),
            lock=None,
            worker=cast(WorkerClient, worker),
            attempt_id="SYNTHETIC",
        )

        def prepare(*_arguments: object) -> JsonObject:
            calls.append("initialize")
            return {}

        def collect(_context: MeasurementContext) -> JsonObject:
            calls.append("sample")
            return {"pairs": []}

        monkeypatch.setattr(measurement_execution, "prepare_workload", prepare)
        monkeypatch.setattr(measurement_execution, "collect_measurement", collect)
        # When: the real request, public schema, artifact and proof readers run before dispatch.
        if stopped:
            with pytest.raises(BenchmarkError) as failure:
                measurement_execution.prepare_measurement_observations(context)
        else:
            observed = measurement_execution.prepare_measurement_observations(context)
        # Then: only required false stops; its exact proof survives without engine work or result.
        if stopped:
            _assert_retained_stop(bundle, failure.value, dtype)
            assert calls == []
        else:
            assert calls == ["initialize", "sample"] and observed["pairs"] == []
            assert not (bundle / "capabilities/admission-error.json").exists()
        assert worker.calls == ["capabilities"]


def _assert_retained_stop(bundle: Path, error: BenchmarkError, dtype: str) -> None:
    diagnostic = parse_json_bytes(str(error).encode(), "typed diagnostic")
    retained = load_json(bundle / "capabilities/admission-error.json", "retained stop")
    assert error.code == retained["code"] == "BENCH_CAPABILITY_EVIDENCED_FALSE"
    assert retained["message"] == str(error)
    assert (
        diagnostic["capability_predicate_id"]
        == f"mojo.cpu_scalar.project_owned_cpu.{dtype}.type_present"
    )
    assert diagnostic["predicate_value"] is False
    report = load_json(bundle / "capabilities/outputs/report.json", "discovery")
    predicates = require_array(
        require_object(report["capabilities"], "capabilities")["predicate_rows"], "rows"
    )
    row = next(
        require_object(value, "row")
        for value in predicates
        if require_object(value, "row")["predicate_id"] == diagnostic["capability_predicate_id"]
    )
    assert diagnostic["evidence_reference"] == row["evidence_reference"]
    assert not any(
        (bundle / name).exists() for name in ("preparation", "samples", "raw.json", "report.json")
    )


def _predicate_array_fixture(
    rows_key: str = "predicates",
) -> tuple[JsonObject, JsonObject, JsonObject, JsonObject]:
    """Use the existing answer fixture with the native producer's ID/value row representation."""
    report, evidence, output, execution = answer_fixture(False)
    capabilities = require_object(report["capabilities"], "capabilities")
    rows = require_array(capabilities["predicate_rows"], "predicate rows")
    evidence.pop("dtype_predicates")
    evidence[rows_key] = [
        {
            "predicate_id": require_object(row, "predicate")["predicate_id"],
            "predicate_value": require_object(row, "predicate")["predicate_value"],
        }
        for row in rows
        if require_object(row, "predicate")["predicate_id"] != evidence["predicate_id"]
    ]
    require_array(evidence[rows_key], "observations").append(
        {
            "predicate_id": "SYNTHETIC.strict_scalar_semantics",
            "predicate_value": True,
            "assessment_identity": "SYNTHETIC assessment, not hardware evidence",
            "witness_results": [{"witness_id": "SYNTHETIC", "passed": True}],
        }
    )
    evidence.pop("assessment_identity", None)
    evidence["assessment_identity"] = sha256_bytes(canonical_json_bytes(evidence))
    payload = canonical_json_bytes(evidence)
    output.update(byte_count=str(len(payload)), sha256=sha256_bytes(payload))
    for index, value in enumerate(rows):
        row = require_object(value, "predicate")
        if row["evidence_reference"] is None:
            continue
        reference = require_object(row["evidence_reference"], "reference")
        reference.update(evidence_byte_count=output["byte_count"], evidence_sha256=output["sha256"])
        if row["predicate_id"] == evidence["predicate_id"]:
            reference["query_id"] = evidence["assessment_identity"]
        else:
            reference["evidence_json_pointer"] = f"/{rows_key}/{index}/predicate_value"
    device = require_object(require_array(capabilities["device_rows"], "devices")[0], "device")
    topology = require_object(device["topology"], "topology")
    for name in ("compute_unit_count", "wave_width", "shared_memory_size"):
        require_object(require_object(topology[name], name)["non_exposure_evidence"], "ref").update(
            evidence_byte_count=output["byte_count"], evidence_sha256=output["sha256"]
        )
    cache = require_object(topology["cache_hierarchy"], "cache")
    for level in ("l1", "l2", "llc"):
        level_obj = require_object(cache[level], level)
        for field in ("capacity", "line_size"):
            require_object(
                require_object(level_obj[field], field)["non_exposure_evidence"], "ref"
            ).update(evidence_byte_count=output["byte_count"], evidence_sha256=output["sha256"])
    return report, evidence, output, execution


def _change_predicate_array(evidence: JsonObject, fault: str, rows_key: str) -> None:
    rows = require_array(evidence[rows_key], "observations")
    if fault == "missing":
        rows.pop(2)
    elif fault == "duplicate":
        rows.append(rows[2])
    elif fault == "duplicate-unrelated":
        rows.append(rows[-1])
    elif fault == "malformed-id":
        require_object(rows[-1], "rich observation")["predicate_id"] = None
    elif fault == "wrong-answer":
        require_object(rows[2], "unknown observation")["predicate_value"] = False
    elif fault == "nonobject":
        rows.append(None)
    else:
        other_list = {"predicates": "queries", "queries": "predicates"}[rows_key]
        mutations: dict[str, tuple[str, JsonValue]] = {
            "bad-array": (rows_key, {}),
            "mixed-map": ("predicate_values", {}),
            "mixed-dtypes": ("dtype_predicates", []),
            "mixed-lists": (other_list, []),
        }
        field, replacement = mutations[fault]
        evidence[field] = replacement


@pytest.mark.parametrize(
    ("fault", "code"),
    [
        (None, None),
        ("missing", "BENCH_ROUTE_CAPABILITY"),
        ("duplicate", "BENCH_ROUTE_CAPABILITY"),
        ("duplicate-unrelated", "BENCH_ROUTE_CAPABILITY"),
        ("malformed-id", "BENCH_SCHEMA_TYPE"),
        ("wrong-answer", "BENCH_ROUTE_CAPABILITY"),
        ("nonobject", "BENCH_SCHEMA_TYPE"),
        ("bad-array", "BENCH_SCHEMA_TYPE"),
        ("mixed-map", "BENCH_ROUTE_CAPABILITY"),
        ("mixed-dtypes", "BENCH_ROUTE_CAPABILITY"),
        ("mixed-lists", "BENCH_ROUTE_CAPABILITY"),
    ],
    ids=[
        "no-fault",
        "missing",
        "duplicate",
        "duplicate-unrelated",
        "malformed-id",
        "wrong-answer",
        "nonobject",
        "bad-array",
        "mixed-map",
        "mixed-dtypes",
        "mixed-lists",
    ],
)
@pytest.mark.parametrize(
    "rows_key",
    [pytest.param("predicates", id="predicate-rows"), pytest.param("queries", id="mojo-queries")],
)
def test_should_join_unique_predicate_observations_when_unknown_answers_must_not_be_promoted(
    fault: str | None, code: str | None, rows_key: str
) -> None:
    # Given: real reader inputs in the existing native representation, with a rich unrelated row.
    report, evidence, output, execution = _predicate_array_fixture(rows_key)
    capability = require_object(report["capabilities"], "capability")
    row = require_object(require_array(capability["predicate_rows"], "rows")[2], "unknown")
    # When: valid full proof joins run, or one malformed unknown-observation boundary is planted.
    if fault is None:
        verify_route_capability_answers(report, evidence, output, execution)
    else:
        _change_predicate_array(evidence, fault, rows_key)
        with pytest.raises(BenchmarkError) as failure:
            _verify_route_answer_proof(row, evidence, output, {})
    # Then: unknown stays missing proof, never boolean/ISA evidence; each refusal is specific.
    assert row["predicate_value"] == "not_claimed"
    assert row["evidence_reference"] is None and row["missing_proof"]
    if fault is not None:
        assert failure.value.code == code
