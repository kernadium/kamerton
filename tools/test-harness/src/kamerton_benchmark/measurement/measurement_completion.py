"""General ordinary completion validation, without relaxing development fixture schemas."""

from __future__ import annotations

from copy import deepcopy
from importlib import import_module
from pathlib import Path
from typing import Any, cast

import jsonschema

from ..adaptive.adaptive_collection import AdaptiveLimitError
from ..comparison.trained_weights import TrainedWeightsProof
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_array,
    require_integer,
    require_object,
    sha256_bytes,
)
from ..storage.store_io import load_owned_json
from ..time_budget.train_sequence_inputs import (
    MAXIMUM_CYCLIC_TRAIN_PAIRS,
    TRAIN_SEQUENCE_CONTROL_ROLE,
    verify_cyclic_train_work,
)
from .measurement_output_loss import final_output_loss
from .measurement_parameters import MAX_TRAIN_STEPS

_WEIGHTS_ONLY_INIT_ROLES = ("initial_parameters", "initialization_record")
# 6 shared + 2 optional + 1 train_sequence_control + 2 * 2045 distinct cyclic step pairs.
_MAXIMUM_ORDINARY_INPUTS = 9 + 2 * MAXIMUM_CYCLIC_TRAIN_PAIRS


def terminal_record(
    recovery: JsonObject, evidence: JsonObject, failure: BaseException | None
) -> JsonObject:
    """The durable attempt outcome never turns cancellation or failed checks into success."""
    response = evidence["worker_response"]
    interrupted = (
        isinstance(failure, (KeyboardInterrupt, AdaptiveLimitError))
        or (isinstance(failure, BenchmarkError) and failure.code == "BENCH_CANCELLED")
        or (isinstance(response, dict) and response.get("status") in {"timed_out", "cancelled"})
    )
    return {
        **recovery,
        **evidence,
        "status": "succeeded" if failure is None else "interrupted" if interrupted else "failed",
        "checks": {
            "status": "passed"
            if failure is None
            else "not_claimed"
            if evidence["launch_status"] == "not_started"
            else "failed",
            "reason": None if failure is None else str(failure),
        },
        "replay_scope": "records_only_not_raw_states",
    }


def _inputs_by_name(document: JsonObject) -> dict[str, JsonObject]:
    return {
        str(require_object(item, "input")["name"]): require_object(item, "input")
        for item in require_array(document["inputs"], "inputs")
    }


def verify_arm_step_count(
    completion: JsonObject,
    count: int,
    *,
    expected_completed: int | None = None,
    proof: TrainedWeightsProof | None = None,
) -> None:
    """Check forward has no training state, or join the admitted training count to the report."""
    provenance = require_object(completion["provenance"], "train provenance")
    train_steps = require_array(provenance["train_steps"], "actual train steps")
    if completion["verb"] == "forward":
        if proof is not None or train_steps or provenance["snapshots"]:
            raise BenchmarkError("BENCH_MEAS_PHASE", "inference published training/cache authority")
        return
    inputs = _inputs_by_name(completion)
    if proof is not None:
        if (
            TRAIN_SEQUENCE_CONTROL_ROLE not in inputs
            or proof.completed != expected_completed
            or proof.work_limit != count
        ):
            raise BenchmarkError(
                "BENCH_TRAIN_COUNT",
                "comparison count or allowance differs from the replayed session",
            )
        proof.verify_steps(inputs, completion)
        return
    if TRAIN_SEQUENCE_CONTROL_ROLE in inputs:
        completed = verify_cyclic_train_work(
            inputs, completion, expected_completed=expected_completed
        )
        if not 1 <= completed <= count:
            raise BenchmarkError(
                "BENCH_TRAIN_COUNT", "cyclic train completed updates exceed session work allowance"
            )
        return
    if len(train_steps) != count:
        raise BenchmarkError("BENCH_TRAIN_COUNT", "report train-step count differs from this arm")


def retained_report(path: Path, bundle: Path | None = None) -> JsonObject | None:
    try:
        return load_owned_json(bundle or path.parent.parent, path, "ordinary report")
    except BenchmarkError:
        return None  # Failed/malformed reports remain on disk; do not lose the terminal record.


def reported_last_loss(report: JsonObject | None) -> JsonObject:
    try:
        steps = require_array(
            require_object((report or {})["provenance"], "provenance")["train_steps"], "steps"
        )
        if steps:
            return {"status": "observed", "value": require_object(steps[-1], "last step")["loss"]}
    except BenchmarkError, KeyError:
        pass
    return {"status": "not_measured", "reason": "engine_report_not_available"}


def verify_recorded_forward(
    bundle: Path, sample: Path, record: JsonObject, profile: JsonObject, report: JsonObject
) -> None:
    """Recalculate loss from the final observed output; inference never claims training state."""
    count = int(str(record["step_count"]))
    provenance = require_object(report["provenance"], "provenance")
    steps = require_array(provenance["train_steps"], "steps")
    if steps or provenance["snapshots"]:
        raise BenchmarkError("BENCH_STATE_RECORD", "inference retained training/cache authority")
    expected = final_output_loss(
        bundle, sample, profile, require_object(report["requested_execution"], "execution"), count
    )
    retained = load_json(sample / "output-loss.json", "post-clock loss", canonical=True)
    if record["sample_output_loss"] != expected or retained != expected:
        raise BenchmarkError("BENCH_STATE_RECORD", "actual final-prefix output loss differs")


def verify_recorded_training(
    record: JsonObject, report: JsonObject, proof: TrainedWeightsProof | None = None
) -> None:
    """Join the retained loss and work count to the terminal ordinary training report."""
    count = int(str(record["step_count"]))
    provenance = require_object(report["provenance"], "provenance")
    steps = require_array(provenance["train_steps"], "steps")
    cyclic = TRAIN_SEQUENCE_CONTROL_ROLE in _inputs_by_name(report)
    loss_matches = bool(steps) and record["last_training_loss"] == {
        "status": "observed",
        "value": require_object(steps[-1], "last step")["loss"],
    }
    if not cyclic:
        if proof is not None or len(steps) != count or not loss_matches:
            raise BenchmarkError("BENCH_STATE_RECORD", "recorded step count or loss differs")
        return
    response = record.get("worker_response")
    expected_completed = count
    if isinstance(response, dict) and "session_time_budget" in response:
        session_record = require_object(
            response["session_time_budget"], "session time budget record"
        )
        expected_completed = require_integer(
            session_record["completed_total_work"], 1, count, "acknowledged completed_total_work"
        )
    verify_arm_step_count(report, count, expected_completed=expected_completed, proof=proof)
    if not loss_matches:
        raise BenchmarkError("BENCH_STATE_RECORD", "recorded cyclic loss differs")


def validate_ordinary_document(
    root: Path, document: JsonObject, *, report: bool, proof: TrainedWeightsProof | None = None
) -> None:
    """Reuse all closed wire fields; replace only the diagnostic's tiny-profile limits."""
    schema = deepcopy(
        load_json(
            root / "benchmarks/schemas/cell-artifact-manifest.schema.json", "ordinary wire schema"
        )
    )
    definitions = cast(dict[str, Any], schema["$defs"])
    kind = "ordinaryReport" if report else "ordinaryRequest"
    schema["oneOf"] = [{"$ref": "#/$defs/" + kind}]
    properties = definitions[kind]["properties"]
    refused = report and document.get("status") == "capability_refused"
    if proof is not None:
        proof.verify_document(document, report=report)
        key = "outputs" if report else "expected_outputs"
        properties[key]["minItems"] = properties[key]["maxItems"] = 1
    elif refused:
        _refusal_wire_limits(properties)
    elif document.get("verb") == "forward":
        _forward_wire_limits(properties, document, report=report)
    elif document.get("verb") == "init":
        _weights_only_init_limits(properties, document, report=report)
    # Resource bounds follow the existing JSON reader and cyclic pair bound.
    properties["inputs"]["maxItems"] = _MAXIMUM_ORDINARY_INPUTS
    if report and not refused:
        properties["provenance"]["properties"]["train_steps"]["maxItems"] = MAX_TRAIN_STEPS
    elif not report:
        properties["configuration"] = {"type": "object"}
        validate_configuration_bytes(canonical_json_bytes(document["configuration"]))
    try:
        jsonschema.Draft202012Validator(schema).validate(document)
    except jsonschema.ValidationError as error:
        raise BenchmarkError(
            "BENCH_PUBLIC_SCHEMA", "generic ordinary wire document differs: " + error.message[:512]
        ) from error


def _refusal_wire_limits(properties: dict[str, Any]) -> None:
    """Admit the existing exit-5 report shape, never a successful or partial transaction."""
    properties["status"] = {"const": "capability_refused"}
    properties["exit_code"] = {"const": 5}
    properties["verb"] = {"enum": ["init", "train", "forward"]}
    properties["outputs"]["minItems"] = properties["outputs"]["maxItems"] = 0
    provenance = properties["provenance"]["properties"]
    provenance["train_steps"]["maxItems"] = 0
    provenance["update_evidence"] = {"type": "null"}
    properties["refusal"] = {
        "type": "object",
        "additionalProperties": False,
        "required": ["reason_code", "explanation", "capability_predicate_id", "predicate_value"],
        "properties": {
            field: {"type": "string", "minLength": 1}
            for field in ("reason_code", "explanation", "capability_predicate_id")
        }
        | {"predicate_value": {"const": False}},
    }


def _weights_only_init_limits(
    properties: dict[str, Any], document: JsonObject, *, report: bool
) -> None:
    """The ordinary no-optimizer init publishes only weights and their record.

    Its exact two roles are distinct from the original optimizer-bearing init;
    request/report joins still authenticate every declared role and byte identity.
    """
    key = "outputs" if report else "expected_outputs"
    declarations = document.get(key)
    if not isinstance(declarations, list) or len(declarations) != len(_WEIGHTS_ONLY_INIT_ROLES):
        return  # Existing optimizer-bearing init keeps its original closed limits.
    names = [row.get("name") if isinstance(row, dict) else None for row in declarations]
    if tuple(names) != _WEIGHTS_ONLY_INIT_ROLES:
        raise BenchmarkError("BENCH_PUBLIC_SCHEMA", "weights-only init output roles differ")
    configuration = document.get("configuration")
    if not report and (
        not isinstance(configuration, dict)
        or configuration.get("optimizer_configuration", "missing") is not None
    ):
        raise BenchmarkError("BENCH_PUBLIC_SCHEMA", "two-output init must not select an optimizer")
    properties[key]["minItems"] = properties[key]["maxItems"] = len(_WEIGHTS_ONLY_INIT_ROLES)


def _forward_wire_limits(properties: dict[str, Any], document: JsonObject, *, report: bool) -> None:
    """Keep the cache probe exact while admitting ordinary output-only completion.

    The report/request joins still authenticate every declared output after the
    clock. Only the explicitly present cache can require a retained snapshot.
    """
    properties["verb"] = {"const": "forward"}
    key = "outputs" if report else "expected_outputs"
    declarations = document.get(key)
    if not isinstance(declarations, list):
        raise BenchmarkError("BENCH_PUBLIC_SCHEMA", "forward output declarations differ")
    names: list[str] = []
    for row in declarations:
        name = row.get("name") if isinstance(row, dict) else None
        if not isinstance(name, str):
            raise BenchmarkError("BENCH_PUBLIC_SCHEMA", "forward output role is not a string")
        names.append(name)
    failed = report and document.get("status") != "success"
    if (failed and names) or (
        not failed
        and (
            "output" not in names
            or len(set(names)) != len(names)
            or any(name not in {"output", "loss", "activation_cache"} for name in names)
        )
    ):
        raise BenchmarkError("BENCH_PUBLIC_SCHEMA", "forward output roles differ")
    outputs = properties[key]
    outputs["minItems"] = outputs["maxItems"] = len(names)
    if report:
        snapshots = properties["provenance"]["properties"]["snapshots"]
        snapshots["minItems"] = snapshots["maxItems"] = int("activation_cache" in names)
        snapshots["items"] = {"type": "object"}


def validate_configuration_bytes(payload: bytes) -> None:
    try:
        codec = import_module("kamerton_canonical.configuration")
    except ModuleNotFoundError as error:
        raise BenchmarkError(
            "BENCH_WORKLOAD_CONFIGURATION_UNAVAILABLE",
            "activate the existing backend-free configuration codec for generic transactions",
        ) from error
    try:
        codec.validate_configuration(
            codec.parse_configuration(
                payload, expected_byte_count=len(payload), expected_sha256=sha256_bytes(payload)
            )
        )
    except codec.ConfigurationError as error:
        raise BenchmarkError(
            "BENCH_WORKLOAD_CONFIGURATION", "ordinary configuration is invalid"
        ) from error
