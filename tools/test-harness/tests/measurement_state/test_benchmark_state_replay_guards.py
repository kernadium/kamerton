"""Replay negatives over synthetic state records, never qualification or retained raw states."""

from __future__ import annotations

import shutil
from pathlib import Path

import jsonschema
import pytest
from kamerton_benchmark.forward_session.parameters import SESSION_BASIS
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
)
from kamerton_benchmark.machine.measurement_memory import memory_path
from kamerton_benchmark.measurement.measurement_inference_inputs import (
    MAXIMUM_FORWARD_COUNT,
    MAXIMUM_SESSION_FORWARD_COUNT,
    inference_input_references,
)
from kamerton_benchmark.measurement.measurement_replay import ReplayContext, _verify_scope
from kamerton_benchmark.measurement.measurement_state_observations import verify_unprepared_failure
from kamerton_benchmark.measurement.measurement_state_records import state_file_records
from kamerton_benchmark.measurement.measurement_state_replay import (
    _verify_prefix_inputs,
    sample_completion,
    verify_point_record,
    verify_sample_record,
)
from kamerton_benchmark.ordinary.ordinary_train import INITIAL_ROLES

from measurement_state.state_records_support import records_bundle

__all__ = ["records_bundle"]


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param("none", id="cyclic-session-beyond-profile"),
        pytest.param("missing", id="missing-cycle-input"),
        pytest.param("order", id="wrong-input-order"),
        pytest.param("hash", id="changed-cycle-input"),
        pytest.param("ordinary", id="ordinary-count-limit-retained"),
        pytest.param("maximum", id="session-count-limit-retained"),
        pytest.param("short", id="count-smaller-than-cycle"),
    ],
)
def test_should_authenticate_cyclic_inputs_when_session_count_exceeds_profile(fault: str) -> None:
    # Given: two distinct stored inputs, reused beyond the ordinary forward limit.
    profile: JsonObject = {
        "steps": [
            {"input": {"byte_count": 4, "sha256": "1" * 64}},
            {"input": {"byte_count": 4, "sha256": "2" * 64}},
        ]
    }
    count = MAXIMUM_FORWARD_COUNT + 1
    maximum = MAXIMUM_SESSION_FORWARD_COUNT
    references = inference_input_references(profile, count, maximum=maximum)
    inputs: dict[str, JsonObject] = {"parameters": {}}
    inputs.update(
        (name, {"byte_count": str(value["byte_count"]), "sha256": value["sha256"]})
        for name, value in references.items()
    )
    if fault == "missing":
        del inputs["step_00000001_input"]
    elif fault == "order":
        inputs = dict(reversed(list(inputs.items())))
    elif fault == "hash":
        inputs["step_00000001_input"]["sha256"] = "3" * 64
    elif fault == "ordinary":
        maximum = MAXIMUM_FORWARD_COUNT
    elif fault == "maximum":
        count = MAXIMUM_SESSION_FORWARD_COUNT + 1
    elif fault == "short":
        count = 1
    # When: replay authenticates the bounded count and exact ordered cyclic input references.
    if fault == "none":
        _verify_prefix_inputs(inputs, profile, count, inference=True, maximum=maximum)
    else:
        with pytest.raises(BenchmarkError):
            _verify_prefix_inputs(inputs, profile, count, inference=True, maximum=maximum)
    # Then: accepting repeated inference never requires or manufactures extra input files.
    assert list(references) == [
        "forward_sequence_control",
        "step_00000000_input",
        "step_00000001_input",
    ]


def test_should_refuse_short_training_prefix_when_only_inference_may_cycle() -> None:
    # Given: all initial training roles but no steps for a requested training update.
    profile: JsonObject = {"steps": [], "freeze_selection": {}}
    inputs: dict[str, JsonObject] = {name: {} for name in INITIAL_ROLES}
    inputs["freeze_selection"] = {}
    # When: training replay sees an input list with the expected names but an incomplete prefix.
    with pytest.raises(BenchmarkError, match="recorded input denominator/order differs"):
        _verify_prefix_inputs(inputs, profile, 1)
    # Then: the inference correction cannot admit partial training input sets.
    assert profile["steps"] == []


@pytest.mark.parametrize(
    "kind",
    [
        pytest.param("timeBudgetSessionSample", id="forward-session-sample"),
        pytest.param("trainSessionSample", id="train-session-sample"),
    ],
)
def test_should_admit_empty_artifact_when_session_sample_inventory_contains_zero_bytes(
    tmp_path: Path, kind: str
) -> None:
    # Given: a real empty owned file, rather than a nonempty comparison control artifact.
    (tmp_path / "TEST_ONLY-empty").write_bytes(b"")
    artifacts = state_file_records(tmp_path, tmp_path)
    schema = load_json(
        Path(__file__).resolve().parents[4] / "benchmarks/schemas/command-envelope.schema.json",
        "schema",
    )
    validator = jsonschema.Draft202012Validator(
        {"$ref": f"#/$defs/{kind}/properties/artifact_files", "$defs": schema["$defs"]}
    )
    # When: the public sample definitions validate the actual inventory.
    validator.validate(artifacts)
    comparison = jsonschema.Draft202012Validator(
        {"$ref": "#/$defs/comparisonArtifact", "$defs": schema["$defs"]}
    )
    with pytest.raises(jsonschema.ValidationError):
        comparison.validate(artifacts[0])
    require_object(artifacts[0], "artifact")["byte_count"] = -1
    # Then: zero is admitted, but invalid counts still fail the closed artifact contract.
    with pytest.raises(jsonschema.ValidationError):
        validator.validate(artifacts)


def copied_sample(source: Path, destination: Path) -> tuple[Path, JsonObject, JsonObject]:
    sample = next((source / "samples").iterdir())
    target = destination / "samples" / sample.name
    shutil.copytree(sample, target)
    sidecar = memory_path(destination, target)
    sidecar.parent.mkdir(parents=True)
    shutil.copyfile(memory_path(source, sample), sidecar)
    initial = load_json(source / "preparation/outputs/report.json", "initial")
    return target, initial, load_json(source / "profile.json", "profile")


@pytest.mark.parametrize(
    "status", [pytest.param("failed", id="failed"), pytest.param("interrupted", id="interrupted")]
)
def test_should_preserve_failed_history_when_completed_timing_evidence_rejects_it(
    records_bundle: Path,
    tmp_path: Path,
    status: str,
) -> None:
    # Given: an ordinary report retained for diagnosis after a non-successful sample outcome.
    sample, initial, profile = copied_sample(records_bundle, tmp_path)
    record_path = sample / "state-record.json"
    record = load_json(record_path, "record")
    record.update(status=status, checks={"status": "failed", "reason": "TEST_ONLY postcheck"})
    record_path.write_bytes(canonical_json_bytes(record))
    request = load_json(sample / "request.json", "request")
    assert verify_sample_record(tmp_path, sample, request, initial, profile)
    raw = load_json(records_bundle / "raw.json", "raw")
    context = ReplayContext(tmp_path, raw, profile, initial, {}, set())
    # When: a completed warmup/calibration/scoring consumer tries to reuse that attempt.
    with pytest.raises(
        BenchmarkError, match="completed timing evidence lacks successful state record"
    ):
        sample_completion(
            context,
            {},
            require_object(record["position"], "position"),
            int(str(record["step_count"])),
            lambda *_args: None,
        )
    # Then: failed history survives without contributing a completed timing observation.
    assert load_json(record_path, "retained failure")["status"] == status


@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param("retained", id="disposed-state-retained"),
        pytest.param("disposition", id="bad-disposition"),
        pytest.param("outcome", id="worker-outcome"),
        pytest.param("version", id="invented-sample-version"),
    ],
)
def test_should_reject_disposition_and_worker_mutations_when_their_own_joins_differ(
    records_bundle: Path,
    tmp_path: Path,
    mutation: str,
) -> None:
    # Given: a completed records-only sample with no discarded state bytes available.
    sample, initial, profile = copied_sample(records_bundle, tmp_path)
    record = load_json(sample / "state-record.json", "record")
    if mutation == "retained":
        reference = require_object(require_array(record["transient_files"], "files")[0], "file")
        path = tmp_path / str(reference["path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"TEST_ONLY retained disposed state")
    elif mutation == "disposition":
        (sample / "state-disposition.json").write_bytes(
            canonical_json_bytes({"status": "retained"})
        )
    elif mutation == "version":
        record["schema"] = "kamerton.measurement-state-record/v2"
        (sample / "state-record.json").write_bytes(canonical_json_bytes(record))
    else:
        response = load_json(sample / "worker-response.json", "response")
        response["status"] = "failed"
        record["worker_response"] = response
        (sample / "worker-response.json").write_bytes(canonical_json_bytes(response))
        (sample / "state-record.json").write_bytes(canonical_json_bytes(record))
    diagnostics = {
        "retained": "disposed state unexpectedly retained",
        "disposition": "state disposition differs",
        "outcome": "record and worker terminal outcome differ",
        "version": "unknown or publishable state record",
    }
    # When: replay checks the corresponding custody/outcome join directly.
    with pytest.raises(BenchmarkError, match=diagnostics[mutation]):
        verify_sample_record(
            tmp_path, sample, load_json(sample / "request.json", "request"), initial, profile
        )
    # Then: none of those mutations is merely caught by a stale bundle manifest.
    assert (sample / "state-record.json").is_file()


@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param("field", id="unknown-point-field"),
        pytest.param("retained", id="retained-initial"),
        pytest.param("version", id="invented-point-version"),
        pytest.param("memory", id="point-not-pending-memory"),
        pytest.param("peak", id="point-not-pending-untimed-peak"),
        pytest.param("finished", id="finished-record-reference-mismatch"),
        pytest.param("repeatability", id="forged-matching-reruns"),
    ],
)
def test_should_reject_a_completed_point_when_its_closed_record_or_disposal_differs(
    records_bundle: Path,
    tmp_path: Path,
    mutation: str,
) -> None:
    # Given: a copied authentic synthetic point, independent of manifest verification.
    target = tmp_path / "bundle"
    shutil.copytree(records_bundle, target)
    if mutation == "field":
        point = load_json(target / "state-point.json", "point")
        point["TEST_ONLY_unknown"] = True
        (target / "state-point.json").write_bytes(canonical_json_bytes(point))
    elif mutation == "retained":
        initial = load_json(target / "preparation/outputs/report.json", "initial")
        reference = require_object(require_array(initial["outputs"], "outputs")[0], "initial")
        (target / "preparation" / str(reference["path"])).write_bytes(b"TEST_ONLY retained initial")
    elif mutation in {"finished", "repeatability"}:
        finished = load_json(target / "state-point-finished.json", "finished")
        finished["peak_memory_run" if mutation == "finished" else "matching_reruns"] = {}
        (target / "state-point-finished.json").write_bytes(canonical_json_bytes(finished))
    else:
        point = load_json(target / "state-point.json", "point")
        if mutation == "version":
            point["schema"] = "kamerton.measurement-state-record/v2"
        else:
            point["memory" if mutation == "memory" else "peak_memory_run"] = {"status": "observed"}
        (target / "state-point.json").write_bytes(canonical_json_bytes(point))
    diagnostic = {
        "field": "point state record fields differ",
        "retained": "completed point retained an initial state",
        "version": "point recipe, identity or observation scope differs",
        "memory": "point recipe, identity or observation scope differs",
        "peak": "point recipe, identity or observation scope differs",
        "finished": "initial-state disposition differs",
        "repeatability": "initial-state disposition differs",
    }[mutation]
    # When: point replay checks the exact record and final state disposition.
    with pytest.raises(BenchmarkError, match=diagnostic):
        verify_point_record(
            target,
            load_json(target / "raw.json", "raw"),
            load_json(target / "profile.json", "profile"),
        )
    # Then: extra meaning or residual initial states cannot silently enter a completed point.
    assert (target / "state-point-finished.json").is_file()


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param("outcome", id="not-a-failed-terminal"),
        pytest.param("response", id="response-without-request"),
        pytest.param("errors", id="invented-fingerprint-error-custody"),
        pytest.param("checks", id="checks-did-not-fail"),
    ],
)
def test_should_reject_missing_request_custody_when_a_failed_preparation_claim_is_changed(
    fault: str,
) -> None:
    # Given: the exact unknown-launch/unsafe-to-fingerprint preparation-failure boundary.
    record: JsonObject = {
        "fingerprint_errors": [],
        "status": "failed",
        "launch_status": "unknown",
        "worker_response": None,
        "transient_files": [],
        "cleanup": "retained_for_recovery",
        "checks": {"status": "failed"},
    }
    verify_unprepared_failure(record)
    if fault == "outcome":
        record["status"] = "succeeded"
    elif fault == "response":
        record["worker_response"] = {}
    elif fault == "errors":
        record["fingerprint_errors"] = [
            {"path": "TEST_ONLY", "code": "BENCH_FILE_READ", "message": "forged"}
        ]
    else:
        record["checks"] = {"status": "passed"}

    # When: one planted failed-preparation custody clause is violated.
    with pytest.raises(BenchmarkError) as caught:
        verify_unprepared_failure(record)

    # Then: request absence cannot stand in for an authenticated successful/prepared sample.
    assert caught.value.code == "BENCH_STATE_RECORD"


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param("untimed", id="memory-on-nonbenchmark"),
        pytest.param("retained", id="memory-without-records-only"),
        pytest.param("unsupported", id="memory-on-unsupported-inference"),
    ],
)
def test_should_reject_memory_scope_when_raw_observation_cannot_own_a_memory_run(
    tmp_path: Path,
    fault: str,
) -> None:
    # Given: a minimal raw scope which must be refused before any engine/bundle identity read.
    raw: JsonObject = {
        "memory_run": {},
        "report_kind": "benchmark",
        "measurement_parameters": {"state_retention": "records_only_diagnostic_v1"},
    }
    if fault == "untimed":
        raw["report_kind"] = "correctness"
    elif fault == "retained":
        raw["measurement_parameters"] = {}
    else:
        raw["resident_forward_sequence"] = None
        raw["requested_execution"] = {}
        require_object(raw["measurement_parameters"], "parameters")["measurement_basis"] = (
            SESSION_BASIS
        )

    # When: the ordinary replay scope guard sees the planted incompatible memory observation.
    with pytest.raises(BenchmarkError) as caught:
        _verify_scope(tmp_path, raw, {})

    # Then: this branch fails directly, not incidentally on stale file inventories or hashes.
    assert caught.value.code == "BENCH_MEAS_REPLAY"
