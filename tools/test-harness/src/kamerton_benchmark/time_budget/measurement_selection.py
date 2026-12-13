"""Authenticated MEAS-001 policy selection and cell-phase admission."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..forward_session.parameters import SESSION_BASIS, is_session
from ..forward_session.time_budget import validate_time_budget
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    parse_json_bytes,
    read_regular_file,
    require_array,
    require_object,
    require_string,
    sha256_bytes,
)
from ..measurement.measurement_timeouts import validate_phase_timeouts
from ..train_session.parameters import TRAIN_SESSION_BASIS, validate_train_session_parameters
from .time_budget_core import SAMPLING_FIELDS, is_train_session

STATE_RECORDS_MODE = "records_only_diagnostic_v1"
INFERENCE_REFUSAL_REASON = "inference_measurement_not_selected"
_PRECISION_FIELDS = ("metric", "maximum_ratio", "positive_estimates_required")


def authenticated_meas(root: Path, digests: JsonObject) -> JsonObject:
    """Read the exact plan-bound policy, including from retained replay inputs."""
    path = root / "spec/decisions/MEAS-001.json"
    payload = read_regular_file(path)
    if sha256_bytes(payload) != digests["MEAS-001"]:
        raise BenchmarkError("BENCH_DECISION_DRIFT", "MEAS-001 differs from the plan binding")
    return require_object(
        parse_json_bytes(payload, "authenticated MEAS")["normative_value"], "MEAS value"
    )


def parse_cell_phase(document: JsonObject, *, inference: bool) -> tuple[str, str]:
    """Keep operation/phase admission with the selected measurement procedure."""
    operation = require_string(document["operation"], "operation")
    if operation == "forward" and not inference:
        raise BenchmarkError("BENCH_MEAS_PHASE", INFERENCE_REFUSAL_REASON)
    phase_id = require_string(document["phase_id"], "phase_id")
    expected = ("forward", SESSION_BASIS) if inference else ("train", TRAIN_SESSION_BASIS)
    if (operation, phase_id) != expected:
        raise BenchmarkError(
            "BENCH_MEAS_PHASE",
            "route requires ordinary forward basis"
            if inference
            else "route requires ordinary train basis",
        )
    return operation, phase_id


def _selected_procedures(policy: JsonObject) -> JsonObject:
    return {
        require_string(require_object(row, "procedure")["id"], "procedure id"): require_object(
            row, "procedure"
        )["selected_procedure"]
        for row in require_array(policy["selected_procedures"], "selected procedures")
    }


def _selected_fitness_parameters(fitness: JsonObject) -> JsonObject:
    """Project the selected fitness inputs, leaving machine observations to preparation."""
    before = require_object(fitness["before_start"], "before start")
    boundaries = require_object(fitness["both_boundaries"], "both boundaries")
    selected: JsonObject = {
        "gpu_busy_percent_max": str(before["gpu_busy_percent_max"]),
        "competing_accelerator_processes_max": str(boundaries["other_gpu_programs_max"]),
        "mains_required": fitness["mains_required"],
    }
    if "cpu_busy_percent_max" in before:
        selected.update(
            cpu_busy_percent_max=str(before["cpu_busy_percent_max"]),
            cpu_observation_seconds=before["cpu_observation_seconds"],
        )
    else:
        selected["load_average_1m_max"] = before["system_load_average_1m_max"]
    return selected


def _expected_selected_sampling(procedure: JsonObject) -> JsonObject:
    selected_sampling = require_object(procedure["selected_sampling"], "selected interval sampling")
    missing = sorted(SAMPLING_FIELDS - set(selected_sampling))
    if missing:
        raise BenchmarkError(
            "BENCH_MEAS_SELECTION",
            "selected_sampling missing required MEAS fields: " + ", ".join(missing),
        )
    return {name: selected_sampling[name] for name in sorted(SAMPLING_FIELDS)}


@dataclass(frozen=True, slots=True)
class _ProcedureSpec:
    procedure_key: str
    cycle_field: str
    cycle_length: JsonValue


def _session_procedure_parameters(
    policy: JsonObject,
    spec: _ProcedureSpec,
    *,
    change: JsonObject | None,
    timeouts: JsonValue | None,
) -> JsonObject:
    procedure = require_object(policy[spec.procedure_key], f"selected {spec.procedure_key}")
    procedures = _selected_procedures(policy)
    selected_time_budget = dict(
        require_object(procedure["selected_time_budget"], "selected time budget")
    )
    parameters: JsonObject = {
        "measurement_basis": procedure["basis_id"],
        "state_retention": procedure["state_retention"],
        spec.cycle_field: spec.cycle_length,
        "fitness": _selected_fitness_parameters(
            require_object(procedures["MEAS-FITNESS"], "selected fitness")
        ),
        "sampling": _expected_selected_sampling(procedure),
        "precision": {
            name: require_object(procedure["selected_precision"], "selected precision")[name]
            for name in _PRECISION_FIELDS
        },
        "session_time_budget": {
            **selected_time_budget,
            "change": change,
        },
    }
    if timeouts is not None:
        parameters["timeouts"] = validate_phase_timeouts(timeouts)
    return parameters


def forward_session_parameters(
    policy: JsonObject,
    *,
    inference_cycle_length: JsonValue,
    change: JsonObject,
    timeouts: JsonValue | None = None,
) -> JsonObject:
    """Resolve forward inputs from their authenticated numeric owner."""
    parameters = _session_procedure_parameters(
        policy,
        _ProcedureSpec(
            "ordinary_forward_session_completed_work",
            "inference_cycle_length",
            inference_cycle_length,
        ),
        change=change,
        timeouts=timeouts,
    )
    validate_time_budget(parameters)
    return parameters


def train_session_parameters(
    policy: JsonObject,
    *,
    train_cycle_length: JsonValue,
    change: JsonObject | None = None,
    timeouts: JsonValue | None = None,
) -> JsonObject:
    """Resolve ordinary_train_session_completed_work_v1 parameters from authenticated MEAS-001."""
    parameters = _session_procedure_parameters(
        policy,
        _ProcedureSpec(
            "ordinary_train_session_completed_work",
            "train_cycle_length",
            train_cycle_length,
        ),
        change=change,
        timeouts=timeouts,
    )
    validate_train_session_parameters(parameters)
    return parameters


def _select_policy_procedure(
    policy: JsonObject, *, session: bool, train_session: bool
) -> JsonObject:
    if session:
        if "ordinary_forward_session_completed_work" not in policy:
            raise BenchmarkError(
                "BENCH_MEAS_SELECTION", "forward session procedure is not installed"
            )
        return require_object(
            policy["ordinary_forward_session_completed_work"], "selected forward session"
        )
    if train_session:
        if "ordinary_train_session_completed_work" not in policy:
            raise BenchmarkError("BENCH_MEAS_SELECTION", "train session procedure is not installed")
        return require_object(
            policy["ordinary_train_session_completed_work"], "selected train session"
        )
    raise BenchmarkError("BENCH_MEAS_PHASE", "unknown explicit measurement basis")


def _expected_selected_fitness(parameters: JsonObject, selected_fitness: JsonObject) -> JsonObject:
    actual_fitness = require_object(parameters["fitness"], "explicit machine fitness")
    if ("cpu_busy_percent_max" in selected_fitness) != ("cpu_busy_percent_max" in actual_fitness):
        raise BenchmarkError(
            "BENCH_MEAS_SELECTION",
            "machine fitness CPU/load procedure differs from selected policy",
        )
    expected_fitness = dict(selected_fitness)
    for plan_key in ("power_profile", "fitness_overrides"):
        if plan_key in actual_fitness:
            expected_fitness[plan_key] = actual_fitness[plan_key]
    return expected_fitness


def validate_selected_measurement_parameters(
    parameters: JsonObject,
    policy: JsonObject,
) -> None:
    """Refuse every nonselected input; outcome failures are retained separately."""
    rows = _selected_procedures(policy)
    selected_fitness = _selected_fitness_parameters(
        require_object(rows["MEAS-FITNESS"], "selected fitness")
    )
    session = is_session(parameters)
    train_session = is_train_session(parameters)
    procedure = _select_policy_procedure(policy, session=session, train_session=train_session)
    recording = parameters.get("state_retention") == STATE_RECORDS_MODE
    if recording and procedure.get("state_retention") != STATE_RECORDS_MODE:
        raise BenchmarkError("BENCH_MEAS_SELECTION", "records-only states are not installed")
    if procedure.get("state_retention") == STATE_RECORDS_MODE and not recording:
        raise BenchmarkError("BENCH_MEAS_SELECTION", "records-only measurement states are selected")
    mode = "train_session" if train_session else "forward_session"
    expected: dict[str, JsonObject] = {
        "sampling": _expected_selected_sampling(procedure),
        "fitness": _expected_selected_fitness(parameters, selected_fitness),
        "precision": {
            name: require_object(procedure["selected_precision"], "selected precision")[name]
            for name in _PRECISION_FIELDS
        },
    }
    _validate_selected_counts(parameters, procedure, expected, mode=mode)
    mismatches = [
        f"{group}.{name}"
        for group, selected in expected.items()
        for actual_group in (require_object(parameters[group], group),)
        for name in (set(selected) | set(actual_group))
        if name not in selected or name not in actual_group or actual_group[name] != selected[name]
    ]
    if mismatches:
        raise BenchmarkError(
            "BENCH_MEAS_SELECTION", "nonselected MEAS settings: " + ", ".join(sorted(mismatches))
        )


def _expected_train_session_budget(train: JsonObject, parameters: JsonObject) -> JsonObject:
    selected_budget = dict(require_object(train["selected_time_budget"], "selected time budget"))
    actual_budget = require_object(parameters["session_time_budget"], "budget")
    selected_budget["change"] = actual_budget["change"]
    change = actual_budget["change"]
    if isinstance(change, dict):
        selected_budget["scored_run_budget_seconds"] = actual_budget["scored_run_budget_seconds"]
        if "answer_wait_limit_seconds" in actual_budget:
            selected_budget["answer_wait_limit_seconds"] = actual_budget[
                "answer_wait_limit_seconds"
            ]
    return selected_budget


def _validate_selected_counts(
    parameters: JsonObject,
    procedure: JsonObject,
    expected: dict[str, JsonObject],
    *,
    mode: str,
) -> None:
    if mode == "train_session":
        validate_train_session_parameters(parameters)
        if "selected_time_budget" not in procedure:
            raise BenchmarkError(
                "BENCH_MEAS_SELECTION", "train session policy lacks selected_time_budget"
            )
        expected["session_time_budget"] = _expected_train_session_budget(procedure, parameters)
        return
    validate_time_budget(parameters)
    if "selected_time_budget" not in procedure:
        raise BenchmarkError(
            "BENCH_MEAS_SELECTION", "forward session policy lacks selected_time_budget"
        )
    selected_budget = dict(
        require_object(procedure["selected_time_budget"], "selected time budget")
    )
    actual_budget = require_object(parameters["session_time_budget"], "budget")
    selected_budget["change"] = actual_budget["change"]
    expected["session_time_budget"] = selected_budget


def energy_required_for_speed(raw: JsonObject, policy_root: Path | None) -> bool:
    """Read the result's authenticated policy, never reinterpret another bound policy."""
    policy = authenticated_meas(
        policy_root if policy_root is not None else Path(__file__).resolve().parents[5],
        require_object(raw["decision_digests"], "decision digests"),
    )
    states = require_object(policy["benchmark_measurement_states"], "measurement states")
    partial = require_object(states["partial_implementation"], "partial implementation")
    required = partial.get("speed_requires_energy", True)
    if type(required) is not bool:
        raise BenchmarkError(
            "BENCH_MEAS_SELECTION", "energy qualification dependency must be Boolean"
        )
    return required
