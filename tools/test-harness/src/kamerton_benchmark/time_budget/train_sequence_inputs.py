"""Bounded cyclic training inputs and train_sequence_control wire validation."""

from __future__ import annotations

import os
import re
from pathlib import PurePosixPath

from ..adaptive.adaptive_parameters import MAXIMUM_ORDINARY_TRAIN_STEPS
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    open_parent_at,
    parse_json_bytes,
    require_array,
    require_exact_fields,
    require_integer,
    require_object,
    require_sha256,
    require_string,
    sha256_bytes,
    validate_relative_path,
)
from ..storage.completion_bytes import read_captured_file

TRAIN_SESSION_BASIS = "ordinary_train_session_completed_work_v1"
TRAIN_SEQUENCE_CONTROL_ROLE = "train_sequence_control"
TRAIN_SEQUENCE_CONTROL_SCHEMA = "kamerton.train-sequence-control/v1"
MAXIMUM_CYCLIC_TRAIN_PAIRS = MAXIMUM_ORDINARY_TRAIN_STEPS
MAXIMUM_SESSION_TRAIN_STEPS = 2_147_483_647


def is_train_session(parameters: JsonObject) -> bool:
    """Return whether measurement_parameters select ordinary_train_session_completed_work_v1."""
    return parameters.get("measurement_basis") == TRAIN_SESSION_BASIS


_SHARED_TRAIN_ROLES = frozenset(
    {
        "parameters",
        "optimizer_state_tensorpack",
        "optimizer_state",
        "neuron_reset_ledger",
        "freeze_selection",
        "initialization_record",
    }
)
_OPTIONAL_TRAIN_ROLES = frozenset({"last_reset_event", "parameter_state_report"})
_UNSIGNED_DECIMAL = re.compile(r"(?:0|[1-9][0-9]*)\Z", re.ASCII)
_PROTOCOL_CONTRACT = "kamerton:engine_protocol:1.0"
_TENSORPACK_CONTRACT = "kamerton:tensorpack:1.0"
_TENSORPACK_MEDIA_TYPE = "application/vnd.kamerton.tensorpack.v1"


def _parse_update_count(value: JsonValue, label: str) -> int:
    text = require_string(value, label)
    if _UNSIGNED_DECIMAL.fullmatch(text) is None:
        raise BenchmarkError("BENCH_TRAIN_COUNT", f"{label} must be a canonical unsigned integer")
    return int(text)


def _require_format(reference: JsonObject, contract: str, media_type: str, label: str) -> None:
    if reference.get("contract_id") != contract or reference.get("media_type") != media_type:
        raise BenchmarkError("BENCH_TRAIN_INPUTS", f"{label} contract_id or media_type differs")


def train_sequence_control(step_count: int, *, cycle_length: int) -> bytes:
    """Serialize closed RFC 8785 kamerton.train-sequence-control/v1 bytes."""
    require_integer(cycle_length, 1, MAXIMUM_CYCLIC_TRAIN_PAIRS, "cyclic train pair count")
    require_integer(step_count, cycle_length, MAXIMUM_SESSION_TRAIN_STEPS, "train step count")
    return canonical_json_bytes({"schema": TRAIN_SEQUENCE_CONTROL_SCHEMA, "step_count": step_count})


def _pair_identity(step: JsonObject) -> tuple[tuple[int, str], tuple[int, str]]:
    result: list[tuple[int, str]] = []
    for role in ("input", "target"):
        reference = require_object(step[role], f"cyclic train {role}")
        result.append(
            (
                require_integer(reference["byte_count"], 1, (1 << 64) - 1, f"{role} byte count"),
                require_sha256(
                    reference["sha256"],
                    f"{role} SHA-256",
                    error_code="BENCH_TRAIN_INPUTS",
                ),
            )
        )
    return result[0], result[1]


def train_cycle_steps(profile: JsonObject) -> list[JsonValue]:
    """Return the contiguous distinct (input, target) prefix bounded by K <= 2045."""
    steps: list[JsonValue] = []
    identities: set[tuple[tuple[int, str], tuple[int, str]]] = set()
    for value in require_array(profile["steps"], "cyclic training steps"):
        step = require_object(value, "cyclic training step")
        pair = _pair_identity(step)
        if pair in identities:
            break
        identities.add(pair)
        steps.append(value)
    if not 1 <= len(steps) <= MAXIMUM_CYCLIC_TRAIN_PAIRS:
        raise BenchmarkError("BENCH_TRAIN_INPUTS", "distinct training pair bound exceeded")
    return steps


def validate_train_cycle(profile: JsonObject, cycle_length: int) -> list[JsonValue]:
    """Require K distinct (input, target) pairs and exact cyclic repetition in profile.steps."""
    steps = require_array(profile["steps"], "ordered training data")
    require_integer(cycle_length, 1, min(len(steps), MAXIMUM_CYCLIC_TRAIN_PAIRS), "K")
    pairs = [_pair_identity(require_object(value, "training step")) for value in steps]
    if len(set(pairs[:cycle_length])) != cycle_length:
        raise BenchmarkError(
            "BENCH_TRAIN_INPUTS", "cyclic training pairs must have distinct (input, target) bytes"
        )
    if any(pair != pairs[index % cycle_length] for index, pair in enumerate(pairs)):
        raise BenchmarkError(
            "BENCH_TRAIN_INPUTS", "ordered training steps differ from declared cyclic prefix"
        )
    return list(steps[:cycle_length])


def cyclic_train_pair_count(inputs: dict[str, JsonObject]) -> int:
    """Validate contiguous paired step roles alongside train_sequence_control and return K."""
    if TRAIN_SEQUENCE_CONTROL_ROLE not in inputs:
        raise BenchmarkError("BENCH_TRAIN_COUNT", "missing train_sequence_control input")
    names = set(inputs)
    optional = _OPTIONAL_TRAIN_ROLES & names
    if not _SHARED_TRAIN_ROLES.issubset(names):
        raise BenchmarkError("BENCH_TRAIN_COUNT", "missing mandatory shared training inputs")
    step_roles = names - _SHARED_TRAIN_ROLES - optional - {TRAIN_SEQUENCE_CONTROL_ROLE}
    pair_count = len(step_roles) // 2
    if len(step_roles) % 2 != 0 or not 1 <= pair_count <= MAXIMUM_CYCLIC_TRAIN_PAIRS:
        raise BenchmarkError("BENCH_TRAIN_COUNT", "cyclic train step roles exceed or miss bounds")
    expected = {
        f"step_{ordinal:08d}_{role}"
        for ordinal in range(pair_count)
        for role in ("input", "target")
    }
    if step_roles != expected:
        raise BenchmarkError("BENCH_TRAIN_COUNT", "cyclic train step roles are not contiguous")
    _require_format(
        inputs[TRAIN_SEQUENCE_CONTROL_ROLE],
        _PROTOCOL_CONTRACT,
        "application/json",
        TRAIN_SEQUENCE_CONTROL_ROLE,
    )
    for ordinal in range(pair_count):
        for role in ("input", "target"):
            step_name = f"step_{ordinal:08d}_{role}"
            _require_format(
                inputs[step_name], _TENSORPACK_CONTRACT, _TENSORPACK_MEDIA_TYPE, step_name
            )
    seen_pairs = {
        (
            require_string(inputs[f"step_{ordinal:08d}_input"]["byte_count"], "input bytes"),
            require_string(inputs[f"step_{ordinal:08d}_input"]["sha256"], "input sha256"),
            require_string(inputs[f"step_{ordinal:08d}_target"]["byte_count"], "target bytes"),
            require_string(inputs[f"step_{ordinal:08d}_target"]["sha256"], "target sha256"),
        )
        for ordinal in range(pair_count)
    }
    if len(seen_pairs) != pair_count:
        raise BenchmarkError(
            "BENCH_TRAIN_INPUTS", "cyclic train request repeats an (input, target) pair identity"
        )
    return pair_count


def _verify_cyclic_generation_chain(
    step: JsonObject, before: JsonObject, after: JsonObject, completed: int
) -> None:
    incoming = require_string(step["incoming_parameter_generation_id"], "incoming generation")
    outgoing = require_string(step["outgoing_parameter_generation_id"], "outgoing generation")
    if incoming == outgoing or outgoing != after["parameter_generation_id"]:
        raise BenchmarkError("BENCH_TRAIN_STATE", "cyclic train generation join differs")
    if completed == 1 and incoming != before["parameter_generation_id"]:
        raise BenchmarkError("BENCH_TRAIN_STATE", "single-step cyclic incoming generation differs")
    if completed > 1 and incoming == before["parameter_generation_id"]:
        raise BenchmarkError("BENCH_TRAIN_STATE", "multi-step cyclic incoming generation stalled")
    if before["parameter_generation_id"] == after["parameter_generation_id"]:
        raise BenchmarkError("BENCH_TRAIN_STATE", "cyclic train did not advance parameter state")


def verify_cyclic_train_work(
    inputs: dict[str, JsonObject],
    report: JsonObject,
    *,
    expected_completed: int | None = None,
) -> int:
    """Verify final-step provenance and exact update_count join under train_sequence_control."""
    provenance = require_object(report["provenance"], "provenance")
    evidence = require_object(provenance["update_evidence"], "update evidence")
    before = require_object(evidence["before"], "before state")
    after = require_object(evidence["after"], "after state")
    completed = _parse_update_count(after["update_count"], "final count") - _parse_update_count(
        before["update_count"], "source count"
    )
    if not 1 <= completed <= MAXIMUM_SESSION_TRAIN_STEPS:
        raise BenchmarkError("BENCH_TRAIN_COUNT", "cyclic train completed update count is invalid")
    if expected_completed is not None and completed != expected_completed:
        raise BenchmarkError(
            "BENCH_TRAIN_COUNT",
            f"cyclic train completed update_count {completed} differs from acknowledged work "
            f"{expected_completed}",
        )
    step = cyclic_final_step(inputs, report, completed)
    _verify_cyclic_generation_chain(step, before, after, completed)
    verify_state_artifact_joins(inputs, report, before, after)
    return completed


def cyclic_final_step(
    inputs: dict[str, JsonObject], report: JsonObject, completed: int
) -> JsonObject:
    """Join the final step to its actual position and ordered input/target identities."""
    pair_count = cyclic_train_pair_count(inputs)
    provenance = require_object(report["provenance"], "provenance")
    steps = require_array(provenance["train_steps"], "train steps")
    if len(steps) != 1:
        raise BenchmarkError(
            "BENCH_TRAIN_COUNT", "cyclic train report must carry exactly one final step record"
        )
    expected_ordinal = (completed - 1) % pair_count
    step = require_object(steps[0], "final step")
    if step["step_ordinal"] != f"{expected_ordinal:08d}":
        raise BenchmarkError("BENCH_TRAIN_COUNT", "cyclic train final step ordinal differs")
    for role in ("input", "target"):
        reference = inputs[f"step_{expected_ordinal:08d}_{role}"]
        identity = {
            name: reference[name]
            for name in ("name", "contract_id", "media_type", "byte_count", "sha256")
        }
        if step[f"{role}_artifact_identity"] != identity:
            raise BenchmarkError("BENCH_TRAIN_COUNT", "cyclic train step identity differs")
    return step


def verify_state_artifact_joins(
    inputs: dict[str, JsonObject],
    report: JsonObject,
    before: JsonObject,
    after: JsonObject,
) -> None:
    """Verify before/after update_evidence state artifact joins against request/report refs."""
    outputs = {
        require_string(require_object(value, "output")["name"], "name"): require_object(
            value, "output"
        )
        for value in require_array(report["outputs"], "outputs")
    }
    for side, references, prefix in ((before, inputs, ""), (after, outputs, "next_")):
        for role in (
            "parameters",
            "optimizer_state_tensorpack",
            "optimizer_state",
            "neuron_reset_ledger",
        ):
            reference = references[prefix + role]
            identity = {
                name: reference[name]
                for name in ("name", "contract_id", "media_type", "byte_count", "sha256")
            }
            if side[role] != identity:
                raise BenchmarkError("BENCH_TRAIN_STATE", "update evidence artifact join differs")


def verify_cyclic_train_control_file(
    root_fd: int,
    inputs: dict[str, JsonObject],
    report: JsonObject,
    *,
    acknowledged_prefix: tuple[int, int] | None = None,
) -> int:
    """Authenticate train_sequence_control JSON and enforce completed update_count bounds."""
    pair_count = cyclic_train_pair_count(inputs)
    reference = inputs[TRAIN_SEQUENCE_CONTROL_ROLE]
    relative = validate_relative_path(
        require_string(reference["path"], "train control"), "train control"
    )
    parent, leaf = open_parent_at(root_fd, PurePosixPath(relative).parts, create=False)
    try:
        captured = read_captured_file(relative, parent, leaf)
    finally:
        os.close(parent)
    document = parse_json_bytes(captured.payload, "train sequence control")
    require_exact_fields(document, frozenset({"schema", "step_count"}), "train sequence control")
    if document["schema"] != TRAIN_SEQUENCE_CONTROL_SCHEMA:
        raise BenchmarkError("BENCH_TRAIN_COUNT", "train_sequence_control schema differs")
    step_count = require_integer(
        document["step_count"], pair_count, MAXIMUM_SESSION_TRAIN_STEPS, "train step count"
    )
    expected_bytes = train_sequence_control(step_count, cycle_length=pair_count)
    if (
        captured.payload != expected_bytes
        or reference["sha256"] != sha256_bytes(captured.payload)
        or reference["byte_count"] != str(len(captured.payload))
    ):
        raise BenchmarkError("BENCH_TRAIN_COUNT", "train_sequence_control bytes differ")
    if acknowledged_prefix is None:
        evidence = require_object(
            require_object(report["provenance"], "provenance")["update_evidence"], "update evidence"
        )
        completed = _parse_update_count(
            require_object(evidence["after"], "after")["update_count"], "final count"
        ) - _parse_update_count(
            require_object(evidence["before"], "before")["update_count"], "source count"
        )
    else:
        completed, work_limit = acknowledged_prefix
        if step_count != work_limit:
            raise BenchmarkError("BENCH_TRAIN_COUNT", "comparison OPEN and control limits differ")
    if not 1 <= completed <= step_count:
        raise BenchmarkError("BENCH_TRAIN_COUNT", "cyclic completed steps exceed declared limit")
    return step_count


def train_input_references(
    profile: JsonObject, step_count: int, cycle_length: int
) -> dict[str, JsonObject]:
    """Expected cyclic K (input, target) identities and train_sequence_control digest."""
    cycle = validate_train_cycle(profile, cycle_length)
    payload = train_sequence_control(step_count, cycle_length=cycle_length)
    references: dict[str, JsonObject] = {
        TRAIN_SEQUENCE_CONTROL_ROLE: {
            "byte_count": len(payload),
            "sha256": sha256_bytes(payload),
        }
    }
    for ordinal, value in enumerate(cycle):
        step = require_object(value, "cyclic step")
        require_exact_fields(step, frozenset({"input", "target"}), "cyclic step")
        for role in ("input", "target"):
            references[f"step_{ordinal:08d}_{role}"] = require_object(step[role], role)
    return references


def training_input_summary(profile: JsonObject) -> JsonObject:
    """Derive exact distinct-example, batch, and staged-input byte counts from a profile."""
    cycle = train_cycle_steps(profile)
    workload = require_object(profile["workload_configuration"], "workload configuration")
    batch_size = require_integer(workload["batch_size"], 1, MAXIMUM_SESSION_TRAIN_STEPS, "batch")
    input_bytes = sum(
        require_integer(
            require_object(require_object(step, "step")[role], role)["byte_count"],
            1,
            (1 << 63) - 1,
            f"cyclic train {role} byte count",
        )
        for step in cycle
        for role in ("input", "target")
    )
    batch_count = len(cycle)
    return {
        "distinct_example_count": batch_count * batch_size,
        "batch_count": batch_count,
        "input_byte_count": input_bytes,
    }


__all__ = [
    "MAXIMUM_CYCLIC_TRAIN_PAIRS",
    "MAXIMUM_SESSION_TRAIN_STEPS",
    "TRAIN_SEQUENCE_CONTROL_ROLE",
    "TRAIN_SEQUENCE_CONTROL_SCHEMA",
    "TRAIN_SESSION_BASIS",
    "cyclic_train_pair_count",
    "is_train_session",
    "train_cycle_steps",
    "train_input_references",
    "train_sequence_control",
    "training_input_summary",
    "validate_train_cycle",
    "verify_cyclic_train_control_file",
    "verify_cyclic_train_work",
    "verify_state_artifact_joins",
]
