"""Training records distinguish observed PyTorch weights from complete ranked optimizer state."""

from __future__ import annotations

from copy import deepcopy

import jsonschema
import pytest
from kamerton_benchmark.comparison.identity import PYTORCH_ENGINE_ID, UNRANKED_STATUS
from kamerton_benchmark.comparison.trained_weights import (
    TRAINED_WEIGHTS_LABEL,
    TrainedWeightsProof,
    comparison_training_engine,
)
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    require_array,
    require_object,
)
from kamerton_benchmark.measurement.measurement_completion import verify_recorded_training
from kamerton_benchmark.repeatability.assessment import apply_report_repeatability
from kamerton_benchmark.results.report import IDENTITY_FIELDS
from kamerton_benchmark.train_session.parameters import (
    TrainTimeBudget,
    train_session_observations,
)
from kamerton_benchmark.train_session.policy import (
    TrainExchange,
    TrainSessionPlan,
    assess_train_repeatability,
)
from kamerton_benchmark.train_session.report import derive_train_session_report
from kamerton_benchmark.train_session.session import (
    TrainSessionOutcome,
    derive_train_session_record,
)

from train_session.test_pytorch_trained_weights import _documents, _finished
from train_session.test_train_session_policy import valid_train_parameters
from train_session.test_train_session_report import _synthetic_interval, _synthetic_raw_point
from train_session.test_train_session_step_safety_live import _validate_train_schema_def

_START_COUNT = 3


@pytest.mark.parametrize(
    "selected", [None, "dotnet_educational", PYTORCH_ENGINE_ID], ids=("absent", "ranked", "eager")
)
def test_should_select_weights_only_when_the_unranked_engine_matches_its_binding(
    selected: str | None,
) -> None:
    # Given: an independently bound unranked engine.
    binding: JsonObject = {"engine_id": PYTORCH_ENGINE_ID, "engine_status": UNRANKED_STATUS}
    # When: resolve the evidence scope for the selected engine.
    # Then: the selection and binding must agree.
    assert comparison_training_engine(selected, binding) == (
        PYTORCH_ENGINE_ID if selected == PYTORCH_ENGINE_ID else None
    )
    for broken in (
        {**binding, "engine_id": "dotnet_educational"},
        {**binding, "engine_status": "implemented"},
    ):
        with pytest.raises(BenchmarkError, match="unranked route"):
            comparison_training_engine(PYTORCH_ENGINE_ID, broken)


def test_should_separate_weights_from_complete_state_when_reporting_repeatability() -> None:
    # Given: identical training counts and digest values for both proof scopes.
    plan = TrainSessionPlan(
        "correctness", TrainTimeBudget.from_parameters(valid_train_parameters())
    )
    history = [TrainExchange("correctness", 1, 100)]
    digest = "a" * 64
    for weights_only in (False, True):
        # When: derive a record with the declared scope.
        record = derive_train_session_record(
            plan,
            history,
            TrainSessionOutcome("policy_complete", None, 10, 100, 10, digest, weights_only),
        )
        key = "trained_weights_digest" if weights_only else "final_state_digest"
        other = "final_state_digest" if weights_only else "trained_weights_digest"
        # Then: the schema and repeatability check admit only the corresponding digest field.
        assert record[key] == digest and other not in record
        _validate_train_schema_def(record, "trainSessionRecord")
        with pytest.raises(jsonschema.ValidationError):
            _validate_train_schema_def({**record, other: digest}, "trainSessionRecord")
        for copies in ([], [record, {**record, key: "b" * 64}]):
            comparison = assess_train_repeatability(
                copies, declared_repeatable=False, weights_only=weights_only
            )
            assert comparison[key + "s"] == [row[key] for row in copies]
            assert comparison["mismatch_observed"] is bool(copies)
            assert comparison.get("training_proof_scope") == (
                TRAINED_WEIGHTS_LABEL if weights_only else None
            )
            _validate_train_schema_def(comparison, "trainSessionRepeatabilityObservation")
            corrupted = {**comparison, "training_proof_scope": "complete optimizer state"}
            with pytest.raises(jsonschema.ValidationError):
                _validate_train_schema_def(corrupted, "trainSessionRepeatabilityObservation")


def test_should_verify_the_acknowledged_prefix_when_replaying_retained_training() -> None:
    # Given: a session whose cyclic input pairs can repeat.
    request, report, inputs = _documents()
    report["inputs"] = list(inputs.values())
    proof = TrainedWeightsProof.for_finished_session(PYTORCH_ENGINE_ID, "train", _finished(request))
    assert proof is not None
    record: JsonObject = {
        "step_count": 10,
        "last_training_loss": {"status": "observed", "value": 0.5},
        "worker_response": {"session_time_budget": {"completed_total_work": 5}},
    }
    # When: verify the record against the actual acknowledgements.
    verify_recorded_training(record, report, proof)
    # Then: a changed prefix, loss or step count fails even if the final pair matches.
    # Counts 5 and 7 select the same pair. Only the replayed ACK stream distinguishes them.
    changed_records: list[JsonObject] = [
        {**record, "worker_response": {"session_time_budget": {"completed_total_work": 7}}},
        {**record, "step_count": 11},
        {**record, "last_training_loss": {"status": "observed", "value": 0.25}},
    ]
    for changed in changed_records:
        with pytest.raises(BenchmarkError):
            verify_recorded_training(changed, report, proof)
    with pytest.raises(BenchmarkError):
        verify_recorded_training(record, report)


def test_should_label_weights_only_when_reporting_an_unranked_training_point() -> None:
    # Given: the same synthetic score starts for both types of training report.
    intervals: list[JsonValue] = [
        _synthetic_interval("score", index, 10_000_000_000, 1) for index in range(_START_COUNT)
    ]
    raw = _synthetic_raw_point(
        _synthetic_interval("calibration", 0, 10_000_000_000, 1),
        intervals,
        {"W": 1, "R_warm": 6, "N": 1, "L": 9},
    )
    for comparison in (False, True):
        point = deepcopy(raw)
        if comparison:
            require_object(point["requested_execution"], "execution").update(
                engine_id=PYTORCH_ENGINE_ID,
                backend_id="pytorch",
                provider_id="torch",
                configuration_id="pytorch_cpu_fp32",
                device_id="cpu",
            )
            require_object(point["binding"], "binding").update(
                engine_id=PYTORCH_ENGINE_ID, backend_id="pytorch", engine_status=UNRANKED_STATUS
            )
            with pytest.raises(BenchmarkError, match="training evidence scope"):
                derive_train_session_report(
                    point, "kamerton.benchmark-measurement-report/v1", IDENTITY_FIELDS
                )
            metadata = require_object(point["train_session"], "metadata")
            for item in train_session_observations(metadata):
                sample = require_object(require_object(item, "interval")["sample"], "sample")
                record = require_object(sample["session_time_budget"], "session record")
                record.update(
                    trained_weights_digest=record.pop("final_state_digest"),
                    training_proof_scope=TRAINED_WEIGHTS_LABEL,
                )
            repeat = require_object(metadata["repeatability_observation"], "repeatability")
            repeat.update(
                digest_scope="trained_weights_only",
                trained_weights_digests=repeat.pop("final_state_digests"),
                training_proof_scope=TRAINED_WEIGHTS_LABEL,
            )
            for group in require_array(repeat["step_groups"], "step_groups"):
                group_obj = require_object(group, "group")
                group_obj["trained_weights_digests"] = group_obj.pop("final_state_digests")
        # When: derive the report with its own evidence binding.
        report = apply_report_repeatability(
            derive_train_session_report(
                point, "kamerton.benchmark-measurement-report/v1", IDENTITY_FIELDS
            ),
            point,
        )
        # Then: only the comparison has the weights-only label; timing remains unchanged.
        assert report.get("training_proof_scope") == (TRAINED_WEIGHTS_LABEL if comparison else None)
        assert require_object(report["training_speed"], "speed")["median_ns"] == "10000000000"
        if comparison:
            assert (
                require_object(report["route_identity"], "route")["result_class"] == UNRANKED_STATUS
            )
        _validate_train_schema_def(report, "trainSessionCellReport")
        if comparison:
            del report["training_proof_scope"]
        else:
            report["training_proof_scope"] = TRAINED_WEIGHTS_LABEL
        with pytest.raises(jsonschema.ValidationError):
            _validate_train_schema_def(report, "trainSessionCellReport")
