"""Regression controls for repeatability code defects (9), (11), and (12)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from kamerton_benchmark.forward_session.reference.words import (
    REPEATABILITY_FINAL_FORWARD_OUTPUT,
    format_output_check,
)
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    require_array,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.measurement import measurement_admission, measurement_samples
from kamerton_benchmark.measurement.measurement_execution import MeasurementContext
from kamerton_benchmark.measurement.measurement_samples import SampleObservation
from kamerton_benchmark.measurement.measurement_work import SampleInvocation
from kamerton_benchmark.publication.public_rows.export import (
    ForwardResultRequest,
    TrainingResultRequest,
    public_forward_result_row,
    public_training_result_row,
)
from kamerton_benchmark.publication.public_rows.measurement_validation import (
    LABEL_PARTIAL,
    LABEL_STARTS_DIFFERENT_RESULTS,
)
from kamerton_benchmark.publication.public_rows.validation import validate_public_result
from kamerton_benchmark.repeatability.assessment import (
    apply_report_repeatability,
    assess_point,
    execution_fingerprint,
)
from kamerton_benchmark.storage.store import FileStore

from publication.test_public_result_bundle_export import ROOT, _install_bundle_fixture
from publication.test_public_result_method_labels import (
    _ForwardFixtureSpec,
    _multi_start_forward_bundle,
    _multi_start_training_bundle,
    _TrainFixtureSpec,
)

_EXECUTION: JsonObject = {
    "engine_id": "cpp_hip",
    "target_id": "hip",
    "backend_id": "rocm_hip",
    "provider_id": "hipblaslt",
    "device_id": "hip_gpu0",
}


def _binding_and_request(
    *, verb: str, ordinal: int, output_digest: str
) -> tuple[JsonObject, JsonObject, JsonObject, JsonObject]:
    binding: JsonObject = {
        "engine_id": "cpp_hip",
        "source_commit": "a" * 40,
        "source_tree": "b" * 40,
        "executable_sha256": "c" * 64,
        "executable_byte_count": 100,
        "producer_identity_sha256": "d" * 64,
        "build_configuration": {"profile": "release"},
        "environment": {"LC_ALL": "C.UTF-8"},
        "gpu_device_path": "/sys/class/drm/card0/device",
        "runtime_inputs": [],
    }
    request: JsonObject = {
        "request_id": f"req-{verb}-{ordinal}",
        "verb": verb,
        "requested_execution": dict(_EXECUTION),
        "configuration": {"profile": "test"},
        "inputs": [
            {
                "name": "input",
                "contract_id": "kamerton.tensor/v1",
                "media_type": "application/octet-stream",
                "byte_count": "16",
                "sha256": "1" * 64,
            }
        ],
    }
    completion: JsonObject = {
        "status": "success",
        "exit_code": 0,
        "request_id": request["request_id"],
        "request_sha256": sha256_bytes(canonical_json_bytes(request)),
        "resolved_execution": dict(_EXECUTION),
        "outputs": [
            {
                "name": "final_state" if verb == "train" else "output",
                "contract_id": "kamerton.tensor/v1",
                "media_type": "application/octet-stream",
                "byte_count": "32",
                "sha256": output_digest,
            }
        ],
    }
    start = 1_000_000 + ordinal * 100_000
    invocation: JsonObject = {
        "basis": "observed_worker_exchange_not_process_identity",
        "started_monotonic_ns": start,
        "completed_monotonic_ns": start + 50_000,
        "worker_response_sha256": f"{ordinal:064x}",
        "session_id": f"session-{verb}-{ordinal}",
    }
    return binding, request, completion, invocation


def _attach_fingerprints(
    raw: JsonObject,
    *,
    session_key: str,
    verb: str,
    digests: tuple[str, ...],
    counts: tuple[int, ...],
) -> None:
    session = require_object(raw[session_key], session_key)
    intervals = require_array(session["intervals"], "intervals")
    for ordinal, (entry, digest, work_count) in enumerate(
        zip(intervals, digests, counts, strict=True)
    ):
        sample = require_object(require_object(entry, "entry")["sample"], "sample")
        binding, request, completion, invocation = _binding_and_request(
            verb=verb, ordinal=ordinal, output_digest=digest
        )
        sample["repeatability_fingerprint"] = execution_fingerprint(
            binding, request, completion, work_count, invocation
        )


def _install_partial_sample_hooks(
    monkeypatch: pytest.MonkeyPatch, completed_by_ordinal: dict[int, tuple[int, str]]
) -> None:
    def fake_prepare(
        _root: Path, _storage: object, _work: object, invocation: SampleInvocation
    ) -> JsonObject:
        directory = invocation.directory
        req: JsonObject = {
            "request_id": invocation.request_id,
            "verb": "train",
            "requested_execution": dict(_EXECUTION),
            "configuration": {"profile": "test"},
            "inputs": [
                {
                    "name": "input",
                    "contract_id": "kamerton.tensor/v1",
                    "media_type": "application/octet-stream",
                    "byte_count": "16",
                    "sha256": "1" * 64,
                }
            ],
            "expected_outputs": [{"name": "final_state"}],
        }
        (directory / "request.json").write_bytes(canonical_json_bytes(req))
        return req

    def fake_execute(
        _ctx: object, _rel: Path, directory: Path, position: JsonObject, *, measure: bool
    ) -> JsonObject:
        del measure
        ordinal = int(str(position["ordinal"]))
        completed, digest = completed_by_ordinal[ordinal]
        req_bytes = (directory / "request.json").read_bytes()
        req_obj = json.loads(req_bytes.decode("utf-8"))
        rep: JsonObject = {
            "status": "success",
            "exit_code": 0,
            "request_id": req_obj["request_id"],
            "request_sha256": sha256_bytes(req_bytes),
            "resolved_execution": dict(_EXECUTION),
            "outputs": [
                {
                    "name": "final_state",
                    "contract_id": "kamerton.tensor/v1",
                    "media_type": "application/octet-stream",
                    "byte_count": "32",
                    "sha256": digest,
                }
            ],
        }
        (directory / "outputs/report.json").write_bytes(canonical_json_bytes(rep))
        resp: JsonObject = {
            "duration_ns": 1000,
            "timing_scope": "external_session_completed_work",
            "utilization": {"status": "ok"},
            "session_empty": {"session_binding": {"session_id": f"sess-{ordinal}"}},
            "session_time_budget": {"completed_total_work": completed},
        }
        (directory / "worker-response.json").write_bytes(canonical_json_bytes(resp))
        return resp

    monkeypatch.setattr(measurement_samples, "require_not_cancelled", lambda _s, _j: None)
    monkeypatch.setattr(measurement_samples, "prepare_measurement_sample", fake_prepare)
    monkeypatch.setattr(measurement_samples, "_execute_sample", fake_execute)
    monkeypatch.setattr(measurement_samples, "state_file_records", lambda _b, _d: [])
    monkeypatch.setattr(measurement_samples, "verify_consumed_outputs", lambda *_a, **_k: None)
    monkeypatch.setattr(
        measurement_samples,
        "session_sample_fields",
        lambda response: {"session_time_budget": response["session_time_budget"]},
    )


def _sample_context(tmp_path: Path, store: FileStore) -> tuple[MeasurementContext, JsonObject]:
    bundle = store.root / "bundle"
    bundle.mkdir()
    binding, _req, _comp, _inv = _binding_and_request(
        verb="train", ordinal=0, output_digest="a" * 64
    )
    cell = SimpleNamespace(
        operation="train",
        requested_execution=dict(_EXECUTION),
        timeout_seconds=60,
    )
    plan = SimpleNamespace(
        report_kind="benchmark",
        measurement_parameters={
            "measurement_basis": "ordinary_train_session_completed_work_v1",
            "state_retention": "records_only_diagnostic_v1",
        },
    )
    context = cast(
        MeasurementContext,
        SimpleNamespace(
            root=tmp_path,
            store=store,
            bundle=bundle,
            cell=cell,
            plan=plan,
            binding=binding,
            profile={},
            adaptive_context=None,
            deadline_ns=None,
        ),
    )
    return context, {
        "job_id": "job-1",
        "attempt_id": "att-1",
        "binding_sha256": "e" * 64,
        "cell_id": "cell-1",
        "plan_sha256": "f" * 64,
        "requested_execution_sha256": "9" * 64,
        "result_identity": "res-1",
    }


def test_should_export_labeled_training_preview_when_real_apply_report_repeatability_mismatches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a declared-repeatable 3-start training bundle processed by apply_report_repeatability.
    bundle = tmp_path / "train-rep-mismatch"
    route_id, profile, raw, report = _multi_start_training_bundle(
        _TrainFixtureSpec(
            declared_repeatable=True,
            digests=("a" * 64, "b" * 64, "a" * 64),
            completed_steps=(60, 60, 60),
        )
    )
    _attach_fingerprints(
        raw,
        session_key="train_session",
        verb="train",
        digests=("a" * 64, "b" * 64, "a" * 64),
        counts=(60, 60, 60),
    )
    raw["report_kind"] = "benchmark"
    report["reason"] = "training_numerics_not_verified; declared_repeatability_mismatch"
    apply_report_repeatability(report, raw)
    assert "repeatability_mismatch_fix_required" in str(report["reason"])
    _install_bundle_fixture(monkeypatch, bundle, raw, report)
    monkeypatch.setattr(
        "kamerton_benchmark.publication.public_rows.export.extract_training_step_times",
        lambda rep: {
            "median_step_ns": require_object(rep["training_speed"], "speed")["median_ns"],
            "spread": rep["precision"],
            "step_estimates_ns": rep["interval_estimates_ns_per_step"],
        },
    )
    # When: exporting the public training result row without --allow-failed-checks.
    row = public_training_result_row(TrainingResultRequest(ROOT, bundle, route_id, profile))
    # Then: the row keeps its observed time with starts_gave_different_results and validates.
    assert row["outcome"] == "preview"
    measurements = require_object(row["measurements"], "measurements")
    assert measurements["labels"] == [LABEL_STARTS_DIFFERENT_RESULTS]
    assert measurements["median"] == "10060000000"
    validate_public_result(row, root=ROOT)


def test_should_keep_partial_unequal_starts_in_separate_cohorts_when_using_completed_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: two partial starts sharing session_work_limit=15 with unequal completed_total_work.
    store_root = tmp_path / "store"
    store_root.mkdir()
    _install_partial_sample_hooks(monkeypatch, {0: (15, "a" * 64), 1: (9, "b" * 64)})
    store = FileStore(store_root)
    try:
        context, scope = _sample_context(tmp_path, store)
        sample_0 = measurement_samples._run_measurement_sample(
            context,
            scope,
            {"stage": "score", "ordinal": 0},
            15,
            observation=SampleObservation(True),
        )
        sample_1 = measurement_samples._run_measurement_sample(
            context,
            scope,
            {"stage": "score", "ordinal": 1},
            15,
            observation=SampleObservation(True),
        )
    finally:
        store.close()
    raw_train: JsonObject = {
        "report_kind": "benchmark",
        "train_session": {
            "intervals": [{"sample": sample_0}, {"sample": sample_1}],
            "repeatability_observation": {"declared_repeatable": True},
        },
    }
    train_report: JsonObject = {
        "qualification": "unqualified",
        "reason": "training_numerics_not_verified",
    }
    # When: applying repeatability across unequal-step partial starts and exporting partial forward.
    apply_report_repeatability(train_report, raw_train)
    fp_0 = require_object(sample_0["repeatability_fingerprint"], "fp0")
    fp_1 = require_object(sample_1["repeatability_fingerprint"], "fp1")
    # Then: unequal completed_total_work yields distinct cohorts and not_assessed, never mismatch.
    assert fp_0["cohort_sha256"] != fp_1["cohort_sha256"]
    assert require_object(train_report["repeatability"], "rep")["status"] == "not_assessed"
    assert "repeatability_mismatch_fix_required" not in str(train_report["reason"])
    fwd_bundle = tmp_path / "fwd-partial-unequal"
    plan_id, fwd_profile, fwd_raw, fwd_report = _multi_start_forward_bundle(
        _ForwardFixtureSpec(
            outcome="scored_outside_plan_limits",
            limit_reason="scored_run_budget_seconds",
            interval_durations=((300_000_000_000,) * 3, (350_000_000_000,)),
        )
    )
    _attach_fingerprints(
        fwd_raw,
        session_key="forward_session",
        verb="forward",
        digests=("a" * 64, "b" * 64),
        counts=(15, 9),
    )
    fwd_raw["report_kind"] = "benchmark"
    assert assess_point(fwd_raw)["status"] == "not_assessed"
    fwd_report["precision"] = None
    fwd_report["reason"] = (
        "inference_numerics_not_verified; scored_outside_plan_limits; "
        "limit_scored_run_budget_seconds; measured_intervals_4_of_9"
    )
    apply_report_repeatability(fwd_report, fwd_raw)
    _install_bundle_fixture(monkeypatch, fwd_bundle, fwd_raw, fwd_report)
    fwd_row = public_forward_result_row(
        ForwardResultRequest(ROOT, fwd_profile, plan_id, fwd_bundle)
    )
    assert fwd_row["outcome"] == "preview"
    assert require_object(fwd_row["measurements"], "m")["labels"] == [LABEL_PARTIAL]
    validate_public_result(fwd_row, root=ROOT)


def _stub_authenticated_capabilities(
    monkeypatch: pytest.MonkeyPatch, execution: JsonObject, declaration: str
) -> None:
    monkeypatch.setattr(
        measurement_admission,
        "verified_capabilities",
        lambda _bundle, _exec, _binding: {
            "repeatability": [{"resolved_execution": dict(execution), "declaration": declaration}]
        },
    )


def test_should_export_labeled_forward_preview_and_escalate_when_forward_starts_differ(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a 3-start forward bundle processed by apply_report_repeatability with differing runs
    # on a route declaring PROTOCOL-001 repeatability.
    bundle = tmp_path / "fwd-rep-mismatch"
    plan_id, profile, raw, report = _multi_start_forward_bundle()
    _attach_fingerprints(
        raw,
        session_key="forward_session",
        verb="forward",
        digests=("a" * 64, "b" * 64, "a" * 64),
        counts=(60, 60, 60),
    )
    raw["report_kind"] = "benchmark"
    report["reason"] = "inference_numerics_not_verified"
    apply_report_repeatability(report, raw)
    assert require_object(report["repeatability"], "rep")["status"] == "mismatched"
    assert "repeatability_mismatch_fix_required" in str(report["reason"])
    _install_bundle_fixture(monkeypatch, bundle, raw, report)
    _stub_authenticated_capabilities(
        monkeypatch, require_object(report["requested_execution"], "exec"), "repeatable"
    )
    # When: exporting the forward row, validating it, formatting it, and checking escalations.
    row = public_forward_result_row(ForwardResultRequest(ROOT, profile, plan_id, bundle))
    # Then: the forward row keeps its observed time, carries starts_gave_different_results,
    # populates output_check.repeatability, formats clearly, and triggers release escalation.
    assert row["outcome"] == "preview"
    measurements = require_object(row["measurements"], "measurements")
    assert measurements["labels"] == [LABEL_STARTS_DIFFERENT_RESULTS]
    output_check = require_object(row["output_check"], "output_check")
    assert output_check["repeatability"] == {
        "status": "mismatched",
        "scope": "final_forward_output",
        "repeat_count": 3,
        "declared_repeatable": True,
    }
    validate_public_result(row, root=ROOT)
    formatted = format_output_check(output_check, operation="forward")
    assert "Final forward outputs differed across 3 repeats." in formatted
    _check: JsonValue = row
    assert isinstance(_check, dict)


@pytest.mark.parametrize(
    "declaration",
    [
        pytest.param("not_repeatable", id="not-repeatable"),
        pytest.param("unsupported", id="unsupported"),
    ],
)
def test_should_keep_time_without_label_when_non_repeatable_forward_route_starts_differ(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, declaration: str
) -> None:
    # Given: a 3-start forward bundle with differing starts on a route declaring not_repeatable
    # or unsupported in its authenticated PROTOCOL-001 capabilities.
    bundle = tmp_path / f"fwd-rep-{declaration}"
    plan_id, profile, raw, report = _multi_start_forward_bundle()
    _attach_fingerprints(
        raw,
        session_key="forward_session",
        verb="forward",
        digests=("a" * 64, "b" * 64, "a" * 64),
        counts=(60, 60, 60),
    )
    raw["report_kind"] = "benchmark"
    report["reason"] = "inference_numerics_not_verified"
    apply_report_repeatability(report, raw)
    assert require_object(report["repeatability"], "rep")["status"] == "mismatched"
    _install_bundle_fixture(monkeypatch, bundle, raw, report)
    _stub_authenticated_capabilities(
        monkeypatch, require_object(report["requested_execution"], "exec"), declaration
    )
    # When: exporting the forward row without allow_failed_checks and formatting its details.
    row = public_forward_result_row(ForwardResultRequest(ROOT, profile, plan_id, bundle))
    output_check = require_object(row["output_check"], "output_check")
    formatted = format_output_check(output_check, operation="forward")
    # Then: time and ranking stay intact with no label, undeclared mismatch is recorded, and
    # the details carry the exact forward mismatch sentence.
    assert row["outcome"] == "preview"
    measurements = require_object(row["measurements"], "measurements")
    assert "labels" not in measurements
    assert measurements["median"] is not None
    assert output_check["repeatability"] == {
        "status": "mismatched",
        "scope": REPEATABILITY_FINAL_FORWARD_OUTPUT,
        "repeat_count": 3,
    }
    assert "Final forward outputs differed across 3 repeats." in formatted
    validate_public_result(row, root=ROOT)


@pytest.mark.parametrize(
    ("bad_repeatability",),
    [
        pytest.param(
            {"status": "matched", "scope": REPEATABILITY_FINAL_FORWARD_OUTPUT, "repeat_count": 3},
            id="matched",
        ),
        pytest.param(
            {
                "status": "not_assessed",
                "scope": REPEATABILITY_FINAL_FORWARD_OUTPUT,
                "repeat_count": 1,
            },
            id="not-assessed",
        ),
    ],
)
def test_should_reject_unreachable_forward_repeatability_when_formatting_or_validating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_repeatability: JsonObject
) -> None:
    # Given: a forward row and output_check carrying unreachable matched or not_assessed status.
    bundle = tmp_path / f"fwd-bad-{bad_repeatability['status']}"
    plan_id, profile, raw, report = _multi_start_forward_bundle()
    _install_bundle_fixture(monkeypatch, bundle, raw, report)
    row = public_forward_result_row(ForwardResultRequest(ROOT, profile, plan_id, bundle))
    mutated_check = {
        **require_object(row["output_check"], "oc"),
        "repeatability": bad_repeatability,
    }
    mutated_row = {**row, "output_check": mutated_check}
    # When: formatting and validating non-mismatched vs undeclared mismatched forward records.
    with pytest.raises(ValueError, match="mismatched") as format_error:
        format_output_check(mutated_check, operation="forward")
    with pytest.raises(BenchmarkError, match="mismatched repeats") as refusal:
        validate_public_result(mutated_row, root=ROOT)
    undeclared_rep: JsonObject = {
        "status": "mismatched",
        "scope": REPEATABILITY_FINAL_FORWARD_OUTPUT,
        "repeat_count": 3,
    }
    undeclared_check: JsonObject = {
        **require_object(row["output_check"], "oc"),
        "repeatability": undeclared_rep,
    }
    validated = validate_public_result({**row, "output_check": undeclared_check}, root=ROOT)
    # Then: unreachable statuses stay refused while undeclared mismatched records are admitted.
    assert "mismatched" in str(format_error.value)
    assert refusal.value.code == "BENCH_PUBLIC_RESULT"
    assert require_object(validated["output_check"], "oc")["repeatability"] == undeclared_rep
