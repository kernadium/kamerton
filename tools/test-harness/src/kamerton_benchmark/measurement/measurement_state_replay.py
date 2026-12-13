"""Records-only measurement replay; discarded fingerprints are never raw-state evidence."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from ..comparison.trained_weights import TrainedWeightsProof
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    load_json,
    require_array,
    require_exact_fields,
    require_object,
    validate_relative_path,
)
from ..machine.measurement_memory import MEMORY_POSITION, verify_sample_memory
from ..ordinary.ordinary_train import INITIAL_ROLES, consume_completion, verify_report_envelope
from ..repeatability.assessment import assess_point
from ..results.report import derived_sample_id
from ..storage.artifacts import file_record, verify_consumed_outputs
from ..storage.payload_records import recorded_identities
from ..supervision.process_supervision import descendants_are_gone, has_clean_descendants
from ..time_budget.train_sequence_inputs import (
    TRAIN_SEQUENCE_CONTROL_ROLE,
    train_cycle_steps,
    train_input_references,
)
from ..train_session.parameters import is_train_session
from ..tuning.tuning_history import raw_tuning_context
from .measurement_completion import (
    reported_last_loss,
    retained_report,
    verify_recorded_forward,
    verify_recorded_training,
)
from .measurement_inference_inputs import (
    MAXIMUM_FORWARD_COUNT,
    MAXIMUM_SESSION_FORWARD_COUNT,
    inference_input_references,
    is_time_budget_response,
)
from .measurement_parameters import STATE_RECORDS_MODE, records_only
from .measurement_state_observations import (
    POINT_STATE_FIELDS as _POINT_FIELDS,
)
from .measurement_state_observations import (
    SAMPLE_STATE_FIELDS as _SAMPLE_FIELDS,
)
from .measurement_state_observations import (
    verify_observations,
    verify_unprepared_failure,
)
from .measurement_state_records import (
    NOT_MEASURED,
    PENDING_MEMORY,
    RECORD_SCHEMA,
    peak_memory_intent,
    point_counts,
)

if TYPE_CHECKING:
    from .measurement_replay import ReplayContext


@dataclass(frozen=True, slots=True)
class _SampleEvidence:
    initial: JsonObject
    profile: JsonObject
    proof: TrainedWeightsProof | None = None
    time_budget: bool = False


def verify_sample_record(
    bundle: Path,
    sample: Path,
    request: JsonObject | None,
    initial: JsonObject,
    profile: JsonObject,
) -> JsonObject:
    """Authenticate retained joins and fingerprints only; never claim discarded-state replay."""
    return _verify_sample_record(
        bundle, sample, request, _SampleEvidence(initial, profile), has_clean_descendants
    )


def verify_step_safety_sample_record(
    bundle: Path, sample: Path, request: JsonObject | None, initial: JsonObject, profile: JsonObject
) -> JsonObject:
    """Verify a step-safety-stopped sample record, admitting terminated-survivor timeout."""
    return _verify_sample_record(
        bundle, sample, request, _SampleEvidence(initial, profile), descendants_are_gone
    )


def verify_point_wall_sample_record(
    bundle: Path, sample: Path, request: JsonObject | None, initial: JsonObject, profile: JsonObject
) -> JsonObject:
    """Verify a point-wall-stopped sample record, admitting cancelled or terminated cleanup."""
    return _verify_sample_record(
        bundle,
        sample,
        request,
        _SampleEvidence(initial, profile, time_budget=True),
        lambda response: descendants_are_gone(response, allow_cancelled=True),
    )


def _verify_sample_record(
    bundle: Path,
    sample: Path,
    request: JsonObject | None,
    evidence: _SampleEvidence,
    cleanup_complete: Callable[[JsonObject | None], bool],
) -> JsonObject:
    initial, profile = evidence.initial, evidence.profile
    record = load_json(sample / "state-record.json", "state record", canonical=True)
    inference = (
        request.get("verb") == "forward" if request is not None else "sample_output_loss" in record
    )
    require_exact_fields(
        record, _SAMPLE_FIELDS | ({"sample_output_loss"} if inference else set()), "state record"
    )
    if (
        record["schema"] != RECORD_SCHEMA
        or record["kind"] != "sample"
        or record["retention_mode"] != STATE_RECORDS_MODE
        or record["publication_eligible"] is not False
    ):
        raise BenchmarkError("BENCH_STATE_RECORD", "unknown or publishable state record")
    if record["replay_scope"] != "records_only_not_raw_states" or record["energy"] != NOT_MEASURED:
        raise BenchmarkError("BENCH_STATE_RECORD", "record scope or deferred observations differ")
    verify_sample_memory(bundle, sample, record)
    verify_observations(sample, record)
    if request is None:
        verify_unprepared_failure(record)
        return {}
    inputs = _recorded_inputs(request)
    _verify_initial_inputs(inputs, initial, inference=inference)
    count = int(str(record["step_count"]))
    _verify_prefix_inputs(
        inputs,
        profile,
        count,
        inference=inference,
        maximum=MAXIMUM_SESSION_FORWARD_COUNT
        if evidence.time_budget or is_time_budget_response(record["worker_response"])
        else MAXIMUM_FORWARD_COUNT,
    )
    transient = _recorded_files(bundle, sample, record)
    _verify_input_fingerprints(bundle, sample, inputs, transient, record)
    response_path = sample / "worker-response.json"
    response = (
        load_json(response_path, "response", canonical=True) if response_path.exists() else None
    )
    if response != record["worker_response"]:
        raise BenchmarkError("BENCH_STATE_RECORD", "recorded terminal response differs")
    _verify_launch(record, response, cleanup_complete)
    report_path = sample / "outputs/report.json"
    report = (
        load_json(report_path, "report", canonical=True)
        if record["status"] == "succeeded"
        else retained_report(report_path)
    ) or {}
    expected_loss = (
        {"status": "not_measured", "reason": "inference_not_training"}
        if inference
        else reported_last_loss(report)
    )
    if record["last_training_loss"] != expected_loss:
        raise BenchmarkError("BENCH_STATE_RECORD", "recorded last loss differs")
    if record["status"] == "succeeded":
        if record["checks"] != {"status": "passed", "reason": None}:
            raise BenchmarkError("BENCH_STATE_RECORD", "success lacks completed checks")
        verify_report_envelope(request, report, proof=evidence.proof)
        _verify_output_fingerprints(
            bundle, sample, report, transient, require_object(response, "response")
        )
        if inference:
            verify_recorded_forward(bundle, sample, record, profile, report)
        else:
            verify_recorded_training(record, report, evidence.proof)
    elif record["status"] not in {"failed", "interrupted"}:
        raise BenchmarkError("BENCH_STATE_RECORD", "sample has no terminal outcome")
    return report


def _verify_input_fingerprints(
    bundle: Path,
    sample: Path,
    inputs: dict[str, JsonObject],
    transient: dict[str, JsonObject],
    record: JsonObject,
) -> None:
    errors = require_array(record["fingerprint_errors"], "fingerprint errors")
    for value in errors:
        require_exact_fields(
            require_object(value, "fingerprint error"),
            frozenset({"path", "code", "message"}),
            "fingerprint error",
        )
    if record["status"] == "succeeded" and errors:
        raise BenchmarkError("BENCH_STATE_RECORD", "success contains fingerprint errors")
    for reference in inputs.values():
        path = (sample / str(reference["path"])).relative_to(bundle).as_posix()
        value = transient.get(path)
        if (
            value is None
            and record["status"] != "succeeded"
            and (
                errors
                or record["launch_status"] == "unknown"
                or record["cleanup"] == "retained_for_recovery"
            )
        ):
            continue  # Explicit failed-attempt custody is not completed timing evidence.
        if value is None or (str(value["byte_count"]), value["sha256"]) != (
            reference["byte_count"],
            reference["sha256"],
        ):
            raise BenchmarkError("BENCH_STATE_RECORD", "recorded input fingerprint differs")


def _verify_launch(
    record: JsonObject,
    response: JsonObject | None,
    cleanup_complete: Callable[[JsonObject | None], bool],
) -> None:
    if record["launch_status"] == "not_started":
        if (
            response is not None
            or record["status"] != "interrupted"
            or record["checks"] != {"status": "not_claimed", "reason": "wall_time_seconds"}
        ):
            raise BenchmarkError("BENCH_STATE_RECORD", "pre-launch interruption evidence differs")
    elif record["launch_status"] == "terminal_response":
        if response is None:
            raise BenchmarkError("BENCH_STATE_RECORD", "terminal response is absent")
        if (record["status"] == "succeeded" and response.get("status") != "succeeded") or (
            response.get("status") in {"timed_out", "cancelled"}
            and record["status"] != "interrupted"
        ):
            raise BenchmarkError("BENCH_STATE_RECORD", "record and worker terminal outcome differ")
    elif (
        record["launch_status"] != "unknown"
        or response is not None
        or record["status"] == "succeeded"
    ):
        raise BenchmarkError("BENCH_STATE_RECORD", "unknown launch marked as complete")
    if (
        record["cleanup"] == "eligible_after_record"
        and record["launch_status"] != "not_started"
        and not cleanup_complete(response)
    ):
        raise BenchmarkError("BENCH_STATE_RECORD", "cleanup lacks no-consumer evidence")


def sample_completion(
    context: ReplayContext,
    sample: JsonObject,
    position: JsonObject,
    count: int,
    verify_prefix: Callable[[Path, JsonObject, JsonObject, JsonObject, int], None],
) -> JsonObject:
    root, raw, profile, initial = context.root, context.raw, context.profile, context.initial
    directory = root / "samples" / derived_sample_id(raw, position)
    proof = context.trained_weight_proofs.get(directory)
    relative = directory.relative_to(root)
    response = load_json(directory / "worker-response.json", "worker response", canonical=True)
    request = load_json(directory / "request.json", "ordinary request", canonical=True)
    parameters = require_object(raw["measurement_parameters"], "parameters")
    recording = records_only(parameters) and not (
        is_train_session(parameters) and raw["report_kind"] != "benchmark"
    )
    if recording:
        state_record = load_json(directory / "state-record.json", "state record", canonical=True)
        if state_record["position"] != position or state_record["step_count"] != count:
            raise BenchmarkError("BENCH_STATE_RECORD", "state record position/count differs")
        if state_record["status"] != "succeeded":
            raise BenchmarkError(
                "BENCH_STATE_RECORD", "completed timing evidence lacks successful state record"
            )
        completion = _verify_sample_record(
            root,
            directory,
            request,
            _SampleEvidence(initial, profile, proof),
            has_clean_descendants,
        )
    else:
        verify_consumed_outputs(
            response,
            [
                *require_array(sample["artifact_files"], "sample files"),
                *recorded_identities(root, directory),
            ],
            relative,
            expected_file_count=len(require_array(request["expected_outputs"], "outputs")) + 1,
        )
        completion = consume_completion(directory, generic=True, accept_records=True, proof=proof)
        verify_prefix(directory, request, profile, initial, count)
    return completion


def _recorded_inputs(request: JsonObject) -> dict[str, JsonObject]:
    inputs: dict[str, JsonObject] = {}
    for value in require_array(request["inputs"], "inputs"):
        row = require_object(value, "input")
        name = str(row["name"])
        path = validate_relative_path(str(row["path"]), "input path")
        if name in inputs or not path.startswith("inputs/"):
            raise BenchmarkError("BENCH_STATE_RECORD", "duplicate or unowned input")
        inputs[name] = row
    return inputs


def _verify_initial_inputs(
    inputs: dict[str, JsonObject], initial: JsonObject, *, inference: bool = False
) -> None:
    outputs = {
        str(require_object(value, "output")["name"]): require_object(value, "output")
        for value in require_array(initial["outputs"], "outputs")
    }
    leases = {"parameters": INITIAL_ROLES["parameters"]} if inference else INITIAL_ROLES
    for role, original in leases.items():
        observed = require_object(inputs.get(role), "recorded starting state")
        if any(
            observed.get(name) != outputs[original][name]
            for name in ("byte_count", "sha256", "contract_id", "media_type")
        ):
            raise BenchmarkError("BENCH_STATE_RECORD", "recorded starting state differs")


def _verify_prefix_inputs(
    inputs: dict[str, JsonObject],
    profile: JsonObject,
    count: int,
    *,
    inference: bool = False,
    maximum: int = MAXIMUM_FORWARD_COUNT,
) -> None:
    steps = require_array(profile["steps"], "steps")
    cyclic_train = not inference and TRAIN_SEQUENCE_CONTROL_ROLE in inputs
    expected = (
        inference_input_references(profile, count, maximum=maximum)
        if inference
        else {
            "freeze_selection": require_object(profile["freeze_selection"], "freeze"),
            **(
                train_input_references(profile, count, len(train_cycle_steps(profile)))
                if cyclic_train
                else {}
            ),
        }
    )
    for ordinal, value in enumerate(() if (inference or cyclic_train) else steps[:count]):
        step = require_object(value, "step")
        expected.update(
            {
                f"step_{ordinal:08d}_{role}": require_object(step[role], "fixture")
                for role in (("input",) if inference else ("input", "target"))
            }
        )
    initial_roles = ("parameters",) if inference else tuple(INITIAL_ROLES)
    if (not inference and not cyclic_train and len(steps) < count) or list(inputs) != [
        *initial_roles,
        *expected,
    ]:
        raise BenchmarkError("BENCH_STATE_RECORD", "recorded input denominator/order differs")
    for name, reference in expected.items():
        if (str(reference["byte_count"]), reference["sha256"]) != (
            inputs[name]["byte_count"],
            inputs[name]["sha256"],
        ):
            raise BenchmarkError("BENCH_STATE_RECORD", "recorded workload prefix differs")


def _recorded_files(bundle: Path, sample: Path, record: JsonObject) -> dict[str, JsonObject]:
    files: dict[str, JsonObject] = {}
    prefix = sample.relative_to(bundle).as_posix() + "/"
    for value in require_array(record["transient_files"], "transient files"):
        row = require_object(value, "transient file")
        require_exact_fields(row, frozenset({"path", "byte_count", "sha256"}), "fingerprint")
        path = validate_relative_path(str(row["path"]), "transient path")
        if path in files or not any(
            path.startswith(prefix + part) for part in ("inputs/", "outputs/")
        ):
            raise BenchmarkError("BENCH_STATE_RECORD", "duplicate or unowned transient")
        files[path] = row
    if record["cleanup"] == "eligible_after_record" and any(
        (bundle / path).exists() for path in files
    ):
        raise BenchmarkError("BENCH_STATE_RECORD", "disposed state unexpectedly retained")
    return files


def _verify_output_fingerprints(
    bundle: Path,
    directory: Path,
    report: JsonObject,
    transient: dict[str, JsonObject],
    response: JsonObject,
) -> None:
    expected: list[JsonValue] = []
    for value in require_array(report["outputs"], "outputs"):
        reference = require_object(value, "output")
        relative = validate_relative_path(str(reference["path"]), "output path")
        path = (directory / relative).relative_to(bundle).as_posix()
        row = transient.get(path)
        if row is None or (str(row["byte_count"]), row["sha256"]) != (
            reference["byte_count"],
            reference["sha256"],
        ):
            raise BenchmarkError("BENCH_STATE_RECORD", "recorded output fingerprint differs")
        expected.append(
            {"path": relative, "byte_count": row["byte_count"], "sha256": row["sha256"]}
        )
    report_record = file_record(directory, directory / "outputs/report.json")
    expected.append(report_record)
    if response["completion_files"] != expected:
        raise BenchmarkError("BENCH_STATE_RECORD", "consumed output fingerprints differ")


def verify_point_record(bundle: Path, raw: JsonObject, profile: JsonObject) -> JsonObject:
    point = load_json(bundle / "state-point.json", "point record", canonical=True)
    require_exact_fields(point, _POINT_FIELDS, "point state record")
    initial = load_json(
        bundle / "preparation/outputs/report.json", "initial report", canonical=True
    )
    request = load_json(bundle / "preparation/request.json", "initial request", canonical=True)
    verify_report_envelope(request, initial)
    response = load_json(
        bundle / "preparation/worker-response.json", "init response", canonical=True
    )
    fingerprints = {
        "preparation/" + str(row["path"]): {
            "byte_count": int(str(row["byte_count"])),
            "sha256": row["sha256"],
        }
        for value in require_array(initial["outputs"], "initial outputs")
        if (row := require_object(value, "initial output"))
    }
    _verify_output_fingerprints(bundle, bundle / "preparation", initial, fingerprints, response)
    if (
        point["schema"] != RECORD_SCHEMA
        or point["kind"] != "point"
        or point["retention_mode"] != STATE_RECORDS_MODE
        or point["recipe"]
        != {
            "profile": profile,
            "initialization_input": load_json(
                bundle / "preparation/seed.json", "seed", canonical=True
            ),
        }
        or point["source"] != raw["binding"]
        or point["machine_state"] != raw["session_start"]
        or point["initial_state"] != initial["outputs"]
        or point["measurement_parameters"] != raw["measurement_parameters"]
        or point["point_record_complete"] is not False
        or point["publication_eligible"] is not False
        or point["recreation"]
        != {"status": "not_claimed", "reason": "requires_original_fixture_sources"}
        or point["matching_reruns"]
        != {"status": "pending", "reason": "observations_follow_independent_executions"}
        or point["energy_run"] != NOT_MEASURED
        or point["memory"] != PENDING_MEMORY
        or point["peak_memory_run"]
        != peak_memory_intent(
            raw_tuning_context(raw) if "tuning" in raw else None,
            train_session=is_train_session(
                require_object(raw["measurement_parameters"], "parameters")
            ),
        )
    ):
        raise BenchmarkError(
            "BENCH_STATE_RECORD", "point recipe, identity or observation scope differs"
        )
    finished = load_json(bundle / "state-point-finished.json", "point disposition", canonical=True)
    if finished != {
        "schema": RECORD_SCHEMA,
        "status": "completed",
        "initial_state": initial["outputs"],
        "step_counts": point_counts(raw),
        "matching_reruns": assess_point(raw),
        "point_record": file_record(bundle, bundle / "state-point.json"),
        "peak_memory_run": file_record(
            bundle,
            bundle / "samples" / derived_sample_id(raw, MEMORY_POSITION) / "state-record.json",
        )
        if "memory_run" in raw
        else None,
    }:
        raise BenchmarkError("BENCH_STATE_RECORD", "initial-state disposition differs")
    for value in require_array(initial["outputs"], "initial outputs"):
        reference = require_object(value, "initial output")
        if (
            bundle / "preparation" / validate_relative_path(str(reference["path"]), "initial path")
        ).exists():
            raise BenchmarkError("BENCH_STATE_RECORD", "completed point retained an initial state")
    return initial
