"""Diagnostic wall-clock anchors; these never turn untimed work into scored samples."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    load_json,
    parse_json_bytes,
    require_exact_fields,
    require_integer,
    require_object,
    require_string,
    sha256_bytes,
    validate_relative_path,
)
from ..runtime.route_inputs import authenticated_reference
from ..runtime.source_binding import SOURCE_BINDING_ARTIFACT_PATH
from ..storage.artifacts import file_record
from ..supervision.session_evidence import (
    EXCHANGE_INDEX,
    RECEIVED_STREAM,
    first_indexed_record,
    read_session_evidence,
)

if TYPE_CHECKING:
    from ..measurement.measurement_execution import MeasurementContext

SCHEMA = "kamerton.ordinary-wall-observation/v1"
ORDINARY_BASIS = "existing_ordinary_worker_start_stop_boundary"
SESSION_BASIS = "existing_ordinary_session_ack_roundtrip_boundary"
SESSION_PREPARATION_BASIS = "worker_session_preparation_through_ready"
SESSION_LOAD_BASIS = "worker_process_launch_through_ready"
SESSION_LOAD_SCOPE = (
    "harness_before_Popen_through_fully_received_READY_"
    "including_spawn_guard_exec_and_engine_loading"
)
_FIELDS = frozenset(
    {"schema", "basis", "clock", "started_ns", "completed_ns", "duration_ns", "measurement_claim"}
)
_MAXIMUM_NS = (1 << 63) - 1


class ObservedSessionError(BenchmarkError):
    """An unchanged ordinary failure carrying this session's diagnostic READY custody."""

    def __init__(
        self,
        error: BenchmarkError,
        observations: list[JsonObject],
        evidence: list[JsonValue],
        *,
        failing_load_recorded: bool = True,
    ) -> None:
        super().__init__(
            error.code,
            str(error),
            exit_status=error.exit_status,
            has_valid_failed_report=error.has_valid_failed_report,
        )
        self.observations = observations
        self.evidence = evidence
        self.failing_load_recorded = failing_load_recorded

    @property
    def observation(self) -> JsonObject:
        return self.observations[-1]

    def verify(self, root: Path, job_id: str, attempt_id: str) -> None:
        for value in self.evidence:
            authenticated_reference(root, require_object(value, "failed session evidence"))
        for observation in self.observations:
            _verify_ready_custody(root, observation, self.evidence, job_id, attempt_id)


def _verify_ready_custody(
    root: Path, observation: JsonObject, evidence: list[JsonValue], job_id: str, attempt_id: str
) -> None:
    if (
        observation["ready_reference"] not in evidence
        or observation["request_reference"] not in evidence
    ):
        raise BenchmarkError("BENCH_SESSION_REPLAY", "failed session references differ")
    ready = first_indexed_record(
        authenticated_reference(
            root, require_object(observation["ready_reference"], "READY reference")
        )
    )
    request = authenticated_reference(
        root, require_object(observation["request_reference"], "request reference")
    )
    binding = require_object(ready["session_binding"], "session binding")
    verify_session_load(ready)
    if (
        observation["job_id"] != job_id
        or observation["cell_attempt_id"] != f"{attempt_id}.{observation['cell_id']}"
        or observation["observation"] != ready["load_wall_observation"]
        or observation["session_id"] != binding["session_id"]
        or binding["initial_request_sha256"] != sha256_bytes(request)
        or observation["request_id"] != parse_json_bytes(request, "failed request")["request_id"]
    ):
        raise BenchmarkError("BENCH_SESSION_REPLAY", "failed session READY custody differs")


def capture_session_load(
    root: Path, bundle: Path, directory: Path
) -> tuple[JsonObject, list[JsonValue]] | None:
    """Capture only the exact session directory supplied by its existing invocation owner.

    The session may have died mid-way: its evidence verifies up to the last complete exchange,
    and READY is the first of those.
    """
    index_path = directory / EXCHANGE_INDEX
    if not index_path.exists():
        return None
    retained = read_session_evidence(directory, sealed=False)
    if not retained:
        return None
    ready = retained[0].record
    if "load_wall_observation" not in ready:
        return None
    verify_session_load(ready)
    request_path = directory / "request.json"
    request = load_json(request_path, "failed session request", canonical=True)
    evidence: list[JsonValue] = [
        file_record(root, path)
        for path in (
            index_path,
            request_path,
            directory / RECEIVED_STREAM,
            directory / SOURCE_BINDING_ARTIFACT_PATH,
            bundle / "binding.json",
            bundle / "plan.json",
        )
    ]
    return {
        "sample_id": directory.name,
        "request_id": request["request_id"],
        "session_id": require_object(ready["session_binding"], "session binding")["session_id"],
        "status": "observed",
        "observation": ready["load_wall_observation"],
        "measurement_claim": "none",
        "ready_reference": evidence[0],
        "request_reference": evidence[1],
    }, evidence


def prepend_session_loads(
    error: BenchmarkError,
    root: Path,
    bundle: Path,
    samples: list[JsonValue],
    identity: JsonObject,
) -> BenchmarkError:
    """Use only already-completed samples owned by this same collector and failed attempt."""
    observations: list[JsonObject] = []
    evidence: list[JsonValue] = []
    for value in samples:
        sample = require_object(value, "completed session sample")
        sample_id = validate_relative_path(
            require_string(sample["sample_id"], "completed sample id"), "completed sample id"
        )
        if Path(sample_id).name != sample_id:
            raise BenchmarkError("BENCH_SESSION_REPLAY", "completed sample id is not a leaf")
        captured = capture_session_load(root, bundle, bundle / "samples" / sample_id)
        if captured is None:
            raise BenchmarkError("BENCH_SESSION_REPLAY", "completed prefix lacks load observation")
        observation, references = captured
        if observation["observation"] != sample.get("load_to_ready"):
            raise BenchmarkError("BENCH_SESSION_REPLAY", "completed prefix load differs")
        observation.update(identity)
        observation.update(stage=sample["stage"], ordinal=sample["ordinal"])
        observations.append(observation)
        evidence.extend(references)
    if not observations:
        return error
    if isinstance(error, ObservedSessionError):
        error.observations = [*observations, *error.observations]
        error.evidence = [*evidence, *error.evidence]
        return error
    return ObservedSessionError(error, observations, evidence, failing_load_recorded=False)


def session_load_identity(context: MeasurementContext) -> JsonObject:
    """Use the admitted invocation's owner, never a path spelling or failed-row inference."""
    return {
        "job_id": context.expected["job_id"],
        "cell_attempt_id": context.attempt_id,
        "cell_id": context.cell.cell_id,
        "engine_id": context.cell.engine_id,
        "profile_id": context.cell.profile_id,
        "requested_execution": context.cell.requested_execution,
    }


def observe_wall(started: int, completed: int, basis: str) -> JsonObject:
    return {
        "schema": SCHEMA,
        "basis": basis,
        "clock": "perf_counter_ns",
        "started_ns": started,
        "completed_ns": completed,
        "duration_ns": completed - started,
        "measurement_claim": "none",
    }


def wall_interval(value: JsonValue, expected_duration: JsonValue = None) -> tuple[int, int]:
    record = require_object(value, "ordinary wall observation")
    require_exact_fields(record, _FIELDS, "ordinary wall observation")
    if (
        record["schema"] != SCHEMA
        or record["basis"]
        not in (ORDINARY_BASIS, SESSION_BASIS, SESSION_PREPARATION_BASIS, SESSION_LOAD_BASIS)
        or record["clock"] != "perf_counter_ns"
        or record["measurement_claim"] != "none"
    ):
        raise BenchmarkError("BENCH_WALL_OBSERVATION", "ordinary wall observation scope differs")
    started = require_integer(record["started_ns"], 0, _MAXIMUM_NS, "wall start")
    completed = require_integer(record["completed_ns"], started, _MAXIMUM_NS, "wall completion")
    if record["duration_ns"] != completed - started or (
        expected_duration is not None and record["duration_ns"] != expected_duration
    ):
        raise BenchmarkError("BENCH_WALL_OBSERVATION", "ordinary wall duration does not replay")
    return started, completed


def session_load_report(samples: list[JsonValue]) -> JsonObject:
    """Keep each launch observation attached to its existing session sample identity."""
    observations: list[JsonValue] = []
    for value in samples:
        sample = require_object(value, "session sample")
        observation = sample.get("load_to_ready")
        observations.append(
            {
                **{name: sample[name] for name in ("sample_id", "request_id", "stage", "ordinal")},
                "status": "observed" if "load_to_ready" in sample else "not_recorded",
                "observation": observation,
            }
        )
    return {"load_scope": SESSION_LOAD_SCOPE, "load_to_ready": observations}


def verify_session_load(ready: JsonObject) -> None:
    """Validate the required launch interval on a READY exchange."""
    if "load_wall_observation" not in ready:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "load observation differs or is missing")
    load = require_object(ready["load_wall_observation"], "load observation")
    preparation = require_object(
        ready.get("preparation_wall_observation"), "preparation observation"
    )
    opened = require_object(ready["wall_observation"], "OPEN observation")
    launch_start, ready_end = wall_interval(load)
    preparation_start, preparation_end = wall_interval(preparation)
    open_start, open_end = wall_interval(opened, ready["duration_ns"])
    if (
        load["basis"] != SESSION_LOAD_BASIS
        or preparation["basis"] != SESSION_PREPARATION_BASIS
        or opened["basis"] != SESSION_BASIS
        or not preparation_start
        <= launch_start
        <= open_start
        <= open_end
        == ready_end
        == preparation_end
    ):
        raise BenchmarkError("BENCH_SESSION_REPLAY", "load/READY wall boundaries differ")


def verify_session_load_sample(ready: JsonObject, sample: JsonObject, response: JsonObject) -> None:
    """Require exact presence and value across READY, sample and worker completion."""
    verify_session_load(ready)
    if (
        "load_to_ready" not in sample
        or sample["load_to_ready"] != ready["load_wall_observation"]
        or "load_to_ready" not in response
        or response["load_to_ready"] != sample["load_to_ready"]
    ):
        raise BenchmarkError("BENCH_SESSION_REPLAY", "load observation differs or is missing")
