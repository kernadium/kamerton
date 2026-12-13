"""Bounded cyclic forward datasets and shape-bounded streaming copies of large initial states."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from ..adaptive.adaptive_parameters import (
    MAXIMUM_ORDINARY_TRAIN_STEPS,
    maximum_workload_steps,
)
from ..forward_session.parameters import is_session
from ..jsonio import (
    MAXIMUM_JSON_BYTES,
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    require_array,
    require_exact_fields,
    require_integer,
    require_object,
    require_sha256,
    require_string,
    sha256_bytes,
    validate_relative_path,
)
from ..ordinary.ordinary_requests import configuration
from ..storage.completion_bytes import (
    forward_parameter_identity,
    forward_parameter_limit,
    forward_tensor_extent,
    read_streamed_file,
    train_optimizer_state_identity,
    train_optimizer_state_limit,
    train_parameter_identity,
    train_parameter_limit,
    verify_captured_identity,
)
from ..storage.store_io import load_owned_json, owned_parent
from ..time_budget.train_sequence_inputs import is_train_session

if TYPE_CHECKING:
    from .measurement_work import StorageContext

INFERENCE_CONTROL_ROLE = "forward_sequence_control"
INFERENCE_CONTROL_SCHEMA = "kamerton.forward-sequence-control/v1"
# Final-only-output forward COUNT is independent of input files.
MAXIMUM_FORWARD_COUNT = 4096
# Derived: the protocol forward-session safety bound. Only an admitted
# time-budget session OPEN may declare it; single requests and training keep their limits.
MAXIMUM_SESSION_FORWARD_COUNT = 2_147_483_647
# Conservative training-derived allowance: 4096 is MEAS's retained-file limit,
# six are shared training input files and two are input/target files per step.
# Reused for inference K, not its tight file count or a math limit.
MAXIMUM_CYCLE_INPUTS = MAXIMUM_ORDINARY_TRAIN_STEPS
RESIDENT_FORWARD_SEQUENCE = "resident_forward_sequence"


def measurement_raw_fields(
    raw: JsonObject, base: frozenset[str], *, recording: bool
) -> frozenset[str]:
    """Inference support is retained even when the valid terminal has no execution fields."""
    fields = base
    parameters = require_object(raw["measurement_parameters"], "parameters")
    inference = is_session(parameters)
    train_session = is_train_session(parameters)
    unsupported = unsupported_inference(raw)
    if inference and raw["report_kind"] != "build":
        fields |= {RESIDENT_FORWARD_SEQUENCE}
    if is_session(parameters) and not unsupported and raw["report_kind"] != "build":
        fields |= {"forward_session"}
    if train_session and "tuning" not in raw and raw["report_kind"] != "build":
        fields |= {"train_session", "external_memory"}
    if raw["report_kind"] == "benchmark":
        fields |= {"session_start"}
        if not unsupported:
            if (
                recording
                and (not train_session or "tuning" in raw)
                and (
                    "tuning" not in raw
                    or require_object(
                        require_object(raw["tuning"], "tuning")["context"], "context"
                    )["supplemental_run"]
                    != "deferred"
                )
            ):
                fields |= {"memory_run"}
            fields |= {"warmup_stability_observed"}
            if "tuning" in raw:
                fields |= {"tuning"}
    return fields


def resident_forward_observation(
    capabilities: JsonObject, execution: JsonObject
) -> JsonObject | None:
    """Read only authenticated capabilities; absence is not affirmative support."""
    if RESIDENT_FORWARD_SEQUENCE not in capabilities:
        return None
    rows = require_array(capabilities[RESIDENT_FORWARD_SEQUENCE], "resident forward rows")
    matches = []
    digests = []
    for value in rows:
        row = require_object(value, "resident forward row")
        require_exact_fields(
            row, frozenset({"resolved_execution", "status"}), "resident forward row"
        )
        route = require_object(row["resolved_execution"], "resident forward execution")
        if row["status"] not in {"implemented", "not_started"}:
            raise BenchmarkError("BENCH_ROUTE_CAPABILITY", "malformed resident forward status")
        digests.append(sha256_bytes(canonical_json_bytes(route)))
        if route == execution:
            matches.append(row)
    if digests != sorted(set(digests)) or len(matches) > 1:
        raise BenchmarkError(
            "BENCH_ROUTE_CAPABILITY", "resident forward routes are not unique/sorted"
        )
    return matches[0] if matches else None


def unsupported_inference(raw: JsonObject) -> bool:
    """Explicit authenticated nonaffirmative observation, never an exception fallback."""
    if RESIDENT_FORWARD_SEQUENCE not in raw:
        return False
    if not is_session(require_object(raw["measurement_parameters"], "parameters")):
        raise BenchmarkError(
            "BENCH_ROUTE_CAPABILITY", "resident forward observation on non-inference work"
        )
    observation = raw[RESIDENT_FORWARD_SEQUENCE]
    if observation is None:
        return True
    row = require_object(observation, "resident forward observation")
    require_exact_fields(
        row, frozenset({"resolved_execution", "status"}), "resident forward observation"
    )
    if row["resolved_execution"] != raw["requested_execution"] or row["status"] not in {
        "implemented",
        "not_started",
    }:
        raise BenchmarkError("BENCH_ROUTE_CAPABILITY", "malformed resident forward observation")
    return row["status"] != "implemented"


def forward_count_maximum(adaptive_context: JsonObject | None) -> int:
    """A pilot time-budget session declares up to the safety bound; any other request keeps 4096.

    The post-timing memory run of a pilot plan is an ordinary single request, so it keeps 4096.
    """
    if adaptive_context is not None and adaptive_context.get("policy") == "session_time_budget":
        return MAXIMUM_SESSION_FORWARD_COUNT
    return MAXIMUM_FORWARD_COUNT


def forward_fixture_limit(profile: JsonObject, execution: JsonObject, role: str) -> int:
    """Read bound of one forward workload input or target: its shape extent, never below 16 MiB.

    The profile's own loss recipe fixes the target layout; small fixtures keep the JSON budget.
    """
    return max(
        forward_tensor_extent(configuration(profile, execution, training=True), role),
        MAXIMUM_JSON_BYTES,
    )


def final_target_reference(profile: JsonObject, count: int) -> JsonObject:
    """The target of the forward at position count, cycling the K distinct inputs (MEAS-001)."""
    cycle = inference_cycle_steps(profile)
    return require_object(
        require_object(cycle[(count - 1) % len(cycle)], "final step")["target"], "target"
    )


def is_time_budget_response(response: JsonValue) -> bool:
    """A retained worker response of a pilot time-budget session carries its session record."""
    return isinstance(response, dict) and isinstance(response.get("session_time_budget"), dict)


def loss_count(response: JsonValue, count: int) -> int:
    """The final output follows the actual completed prefix: a time-budget session's total."""
    if isinstance(response, dict) and is_time_budget_response(response):
        record = require_object(response["session_time_budget"], "time-budget record")
        return require_integer(
            record["completed_total_work"], 1, MAXIMUM_SESSION_FORWARD_COUNT, "completed work"
        )
    return count


def inference_control(count: int, *, maximum: int = MAXIMUM_FORWARD_COUNT) -> bytes:
    """Authenticated forward-count control payload."""
    require_integer(maximum, 1, MAXIMUM_SESSION_FORWARD_COUNT, "forward count bound")
    require_integer(count, 1, maximum, "actual forward count")
    return canonical_json_bytes({"schema": INFERENCE_CONTROL_SCHEMA, "forward_count": count})


def inference_cycle_steps(profile: JsonObject) -> list[JsonValue]:
    """Recover the authenticated distinct prefix after full plan/cycle validation."""
    result: list[JsonValue] = []
    identities: set[tuple[int, str]] = set()
    for value in require_array(profile["steps"], "cyclic steps"):
        step = require_object(value, "cyclic step")
        identity = _content(require_object(step["input"], "input"))
        if identity in identities:
            break
        identities.add(identity)
        result.append(value)
    if not 1 <= len(result) <= MAXIMUM_CYCLE_INPUTS:
        raise BenchmarkError("BENCH_INFERENCE_INPUTS", "distinct input resource bound exceeded")
    return result


def inference_input_references(
    profile: JsonObject, count: int, *, maximum: int = MAXIMUM_FORWARD_COUNT
) -> dict[str, JsonObject]:
    """Expected identical K input identities and the arm's exact count control."""
    cycle = inference_cycle_steps(profile)
    if len(cycle) > count:
        raise BenchmarkError("BENCH_INFERENCE_INPUTS", "K exceeds arm count")
    payload = inference_control(count, maximum=maximum)
    return {
        INFERENCE_CONTROL_ROLE: {"byte_count": len(payload), "sha256": sha256_bytes(payload)},
        **{
            f"step_{ordinal:08d}_input": require_object(
                require_object(value, "step")["input"], "input"
            )
            for ordinal, value in enumerate(cycle)
        },
    }


def _content(reference: JsonObject) -> tuple[int, str]:
    return (
        require_integer(reference["byte_count"], 1, (1 << 64) - 1, "cyclic operand byte count"),
        require_sha256(
            reference["sha256"], "cyclic operand SHA-256", error_code="BENCH_INFERENCE_INPUTS"
        ),
    )


def validate_inference_cycle(profile: JsonObject, parameters: JsonObject) -> None:
    """Require distinct input members and exact input/target content repetition.

    K is the plan's bounded list length. References with different paths but the
    same bytes are the same input for this check.
    """
    steps = require_array(profile["steps"], "ordered inference data")
    longest = require_integer(
        maximum_workload_steps(parameters), 2, len(steps), "maximum forward count"
    )
    length = require_integer(parameters["inference_cycle_length"], 1, longest, "cyclic input count")
    cycle = []
    for value in steps[:longest]:
        step = require_object(value, "cyclic step")
        cycle.append(
            tuple(
                _content(require_object(step[role], "cyclic operand"))
                for role in ("input", "target")
            )
        )
    if len({row[0] for row in cycle[:length]}) != length:
        raise BenchmarkError(
            "BENCH_INFERENCE_INPUTS", "cyclic members must have distinct input bytes"
        )
    if any(row != cycle[index % length] for index, row in enumerate(cycle)):
        raise BenchmarkError(
            "BENCH_INFERENCE_INPUTS", "ordered input/target prefix differs from declared cycle"
        )


type _StateBoundsResolver = Callable[[JsonObject, JsonObject], tuple[tuple[int, str], int | None]]


def _copy_initial_state_pack(
    storage: StorageContext,
    bundle: Path,
    source_spec: tuple[str, JsonObject],
    inputs: list[JsonValue],
    resolve_bounds: _StateBoundsResolver,
) -> None:
    """Stream-copy one authenticated large initial TensorPack within its exact model extent."""
    store, sample = storage
    role, reference = source_spec
    preparation = bundle / "preparation"
    initial_request = load_owned_json(preparation, preparation / "request.json", "initial request")
    target = {**reference, "name": role, "path": f"inputs/{role}"}
    expected, limit = resolve_bounds(initial_request, target)
    relative = validate_relative_path(
        require_string(reference["path"], "initial path"), "initial path"
    )
    with owned_parent(preparation, preparation / relative) as (parent, leaf):
        captured = read_streamed_file(relative, parent, leaf, maximum_bytes=limit)
        try:
            if captured.record()["sha256"] != expected[1] or captured.metadata[2] != expected[0]:
                raise BenchmarkError(
                    "BENCH_TRAIN_ARTIFACT", f"initial {role} changed before staging"
                )
            if captured.streamed_descriptor is None:
                raise BenchmarkError(
                    "BENCH_TRAIN_ARTIFACT", f"initial {role} source descriptor absent"
                )
            store.create_once_descriptor(
                sample / f"inputs/{role}", captured.streamed_descriptor, expected
            )
            verify_captured_identity(captured)
        finally:
            if captured.streamed_descriptor is not None:
                os.close(captured.streamed_descriptor)
    inputs.append(target)


def copy_forward_parameters(
    storage: StorageContext,
    bundle: Path,
    reference: JsonObject,
    inputs: list[JsonValue],
    *,
    forward_request: JsonObject | None = None,
) -> None:
    """Copy authenticated masters within the init or destination forward model's extent."""

    def _resolve_forward_bounds(
        initial_request: JsonObject, target: JsonObject
    ) -> tuple[tuple[int, str], int | None]:
        _require_declared_initial_parameters(initial_request, reference)
        admitted, declared = (
            (initial_request, reference) if forward_request is None else (forward_request, target)
        )
        return (
            forward_parameter_identity(admitted, declared),
            forward_parameter_limit(admitted, declared),
        )

    _copy_initial_state_pack(
        storage, bundle, ("parameters", reference), inputs, _resolve_forward_bounds
    )


def _require_declared_initial_parameters(
    initial_request: JsonObject, reference: JsonObject
) -> None:
    """Bind the copied source to the one initial_parameters output its init request declared."""
    declarations = initial_request.get("expected_outputs")
    declared = [
        row
        for row in (declarations if isinstance(declarations, list) else [])
        if isinstance(row, dict) and row.get("name") == "initial_parameters"
    ]
    if (
        initial_request.get("verb") != "init"
        or len(declared) != 1
        or any(
            reference.get(key) != declared[0].get(key)
            for key in ("name", "path", "contract_id", "media_type")
        )
    ):
        raise BenchmarkError(
            "BENCH_TRAIN_ARTIFACT", "initial parameters differ from their init declaration"
        )


def copy_initial_training_state(
    storage: StorageContext,
    bundle: Path,
    role: str,
    reference: JsonObject,
    inputs: list[JsonValue],
) -> None:
    """Stream-copy an authenticated large initial training TensorPack within its exact extent."""
    resolvers = {
        "parameters": (train_parameter_identity, train_parameter_limit),
        "optimizer_state_tensorpack": (train_optimizer_state_identity, train_optimizer_state_limit),
    }
    if role not in resolvers:
        raise BenchmarkError("BENCH_TRAIN_ARTIFACT", f"unsupported streamed training role {role}")
    identity_fn, limit_fn = resolvers[role]

    def _resolve_training_bounds(
        initial_request: JsonObject, _target: JsonObject
    ) -> tuple[tuple[int, str], int | None]:
        return identity_fn(initial_request, reference), limit_fn(initial_request, reference)

    _copy_initial_state_pack(storage, bundle, (role, reference), inputs, _resolve_training_bounds)
