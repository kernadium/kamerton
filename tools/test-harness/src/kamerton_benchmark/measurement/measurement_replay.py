"""Hardware-free generic replay, retaining all ordinary artifact and state joins."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

from ..comparison.trained_weights import TrainedWeightsProof
from ..forward_session.parameters import is_session
from ..forward_session.time_budget import (
    CORRECTNESS_TIMING_SCOPE,
    is_time_budget,
)
from ..forward_session.time_budget_replay import (
    time_budget_positions,
    verify_time_budget_metadata,
    verify_time_budget_sample,
)
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    read_regular_file,
    require_array,
    require_exact_fields,
    require_integer,
    require_object,
    sha256_bytes,
)
from ..machine.measurement_memory import (
    MEMORY_DIRECTORY,
    memory_path,
    unavailable_memory_record,
    verify_memory_record,
)
from ..models import BenchmarkCell, _parse_cells
from ..ordinary.ordinary_requests import configuration, inference_configuration
from ..ordinary.ordinary_train import INITIAL_ROLES, consume_completion
from ..publication.child_observation import require_bound_observations
from ..repeatability.assessment import completed_work_count, verify_fingerprint
from ..results.report import IDENTITY_FIELDS, derived_request_id, derived_sample_id
from ..runtime.route_inputs import verify_reference_bytes
from ..storage.artifacts import (
    sample_artifact_records,
    verify_consumed_outputs,
    verify_environment_sidecar,
    verify_utilization,
    verify_utilization_role,
)
from ..storage.payload_records import recorded_identities
from ..streams import verify_stream_record
from ..time_budget.later_start_stop import verify_later_start_stop
from ..time_budget.train_sequence_inputs import MAXIMUM_CYCLIC_TRAIN_PAIRS, validate_train_cycle
from ..train_session.parameters import TRAIN_CORRECTNESS_TIMING_SCOPE, is_train_session
from ..train_session.replay import train_session_positions, verify_train_session_metadata
from ..train_session.step_safety import verify_point_wall_stop, verify_step_safety_stop
from ..tuning.tuning_invocation import tuning_positions
from .measurement_admission import (
    verify_measurement_binding,
    verify_resident_support_observation,
    verify_route_probe,
    verify_untimed_response,
    verify_untimed_terminal,
)
from .measurement_completion import verify_arm_step_count
from .measurement_inference_inputs import (
    measurement_raw_fields,
    unsupported_inference,
    validate_inference_cycle,
)
from .measurement_inputs import (
    verify_measurement_prefix,
    verify_route_inputs,
    verify_workload_sample_request,
)
from .measurement_memory_run import verify_memory_run
from .measurement_parameters import records_only, validate_measurement_parameters
from .measurement_report import derive_measurement_report
from .measurement_state_replay import sample_completion, verify_point_record
from .session_measurement import verify_session_sample

_RAW_FIELDS = frozenset(
    (
        *IDENTITY_FIELDS,
        "schema",
        "report_kind",
        "binding",
        "readiness",
        "binding_sha256",
        "requested_execution",
        "requested_execution_sha256",
        "measurement_parameters",
        "measurement_lock",
        "timing_scope",
        "publication_eligible",
        "qualification",
        "warmup",
        "pairs",
        "correctness_samples",
        "ipc_diagnostics",
    )
)


@dataclass(frozen=True, slots=True)
class ReplayContext:
    root: Path
    raw: JsonObject
    profile: JsonObject
    initial: JsonObject
    inventory: dict[str, JsonObject]
    seen: set[str]
    trained_weight_proofs: dict[Path, TrainedWeightsProof] = field(default_factory=dict)


def verify_measurement_bundle(
    root: Path, raw: JsonObject, identity: JsonObject, inventory: dict[str, JsonObject]
) -> int:
    try:
        return _verify_measurement_bundle(root, raw, identity, inventory)
    except (KeyError, TypeError, ValueError, IndexError) as error:
        raise BenchmarkError(
            "BENCH_MEAS_REPLAY", "generic evidence is incomplete or malformed"
        ) from error


def _verify_measurement_bundle(
    root: Path, raw: JsonObject, identity: JsonObject, inventory: dict[str, JsonObject]
) -> int:
    require_exact_fields(
        raw,
        measurement_raw_fields(
            raw,
            _RAW_FIELDS,
            recording=records_only(require_object(raw["measurement_parameters"], "parameters")),
        ),
        "generic raw observations",
    )
    selected = _verify_scope(root, raw, identity)
    inference = is_session(require_object(raw["measurement_parameters"], "parameters"))
    if inference and raw["report_kind"] != "build":
        verify_resident_support_observation(root, raw)
    if verify_untimed_terminal(raw, inventory):
        _verify_derived_report(root, raw)
        return 0
    profile = _verify_workload(root, selected)
    parameters = require_object(raw["measurement_parameters"], "parameters")
    if selected.operation == "forward":
        validate_inference_cycle(profile, parameters)
    elif is_train_session(parameters):
        validate_train_cycle(
            profile,
            require_integer(parameters["train_cycle_length"], 1, MAXIMUM_CYCLIC_TRAIN_PAIRS, "K"),
        )
    if not inference:
        verify_route_probe(
            root,
            require_object(raw["requested_execution"], "execution"),
            require_object(raw["binding"], "binding"),
        )
    initial = _initial_completion(root, raw, profile)
    samples = _positions(raw)
    proofs = _verify_collection_metadata(root, raw, profile, selected.engine_id)
    context = ReplayContext(root, raw, profile, initial, inventory, set(), proofs)
    _verify_derived_report(root, raw)
    for value, position, count in samples:
        _verify_sample(context, require_object(value, "sample"), position, count)
    if "memory_run" in raw:
        verify_memory_run(
            context,
            partial(_verify_sample, context, untimed=True),
            partial(verify_workload_sample_request, raw, profile, verify_loss=False),
        )
    _verify_interrupted_samples(context, raw)
    if context.seen != {
        path for path in inventory if path.startswith(("samples/", MEMORY_DIRECTORY + "/"))
    }:
        raise BenchmarkError("BENCH_SAMPLE_FILES", "unconsumed sample files")
    return len(samples)


def _verify_interrupted_samples(context: ReplayContext, raw: JsonObject) -> None:
    if "train_session" in raw:
        metadata = require_object(raw["train_session"], "train_session")
        verify_step_safety_stop(context)
        verify_point_wall_stop(context, metadata)
        verify_later_start_stop(context, metadata)
    elif "forward_session" in raw:
        metadata = require_object(raw["forward_session"], "forward_session")
        verify_point_wall_stop(context, metadata)
        verify_later_start_stop(context, metadata)


def _verify_derived_report(root: Path, raw: JsonObject) -> None:
    derived = derive_measurement_report(raw, policy_root=root / "route-inputs")
    if canonical_json_bytes(derived) != read_regular_file(root / "report.json"):
        raise BenchmarkError("BENCH_REPORT_REPLAY", "measurement report differs byte-for-byte")


def _verify_collection_metadata(
    root: Path, raw: JsonObject, profile: JsonObject, selected_engine: str
) -> dict[Path, TrainedWeightsProof]:
    if "train_session" in raw:
        return verify_train_session_metadata(root, raw, selected_engine=selected_engine)
    if "forward_session" in raw:
        verify_time_budget_metadata(root, raw, profile)
    return {}


def _initial_completion(root: Path, raw: JsonObject, profile: JsonObject) -> JsonObject:
    parameters = require_object(raw["measurement_parameters"], "parameters")
    recording = records_only(parameters) and not (
        is_train_session(parameters) and raw["report_kind"] != "benchmark"
    )
    initial = (
        verify_point_record(root, raw, profile)
        if recording
        else consume_completion(root / "preparation", generic=True, accept_records=True)
    )
    preparation = verify_untimed_response(root / "preparation")
    if not recording:
        verify_consumed_outputs(
            preparation,
            [
                *sample_artifact_records(root, root / "preparation"),
                *recorded_identities(root, root / "preparation"),
            ],
            Path("preparation"),
            expected_file_count=3
            if is_session(require_object(raw["measurement_parameters"], "parameters"))
            else len(INITIAL_ROLES) + 1,
        )
    return initial


def _verify_scope(root: Path, raw: JsonObject, identity: JsonObject) -> BenchmarkCell:
    if "memory_run" in raw and (
        raw["report_kind"] != "benchmark"
        or unsupported_inference(raw)
        or not records_only(require_object(raw["measurement_parameters"], "parameters"))
    ):
        raise BenchmarkError(
            "BENCH_MEAS_REPLAY", "memory observation requires recorded benchmark work"
        )
    if any(raw[field] != identity[field] for field in IDENTITY_FIELDS):
        raise BenchmarkError("BENCH_RAW_IDENTITY", "raw identity differs")
    for name in ("binding", "readiness"):
        if canonical_json_bytes(raw[name]) != read_regular_file(root / (name + ".json")):
            raise BenchmarkError("BENCH_BINDING_REPLAY", name + " retained bytes differ")
    if raw["binding_sha256"] != sha256_bytes(canonical_json_bytes(raw["binding"])) or raw[
        "requested_execution_sha256"
    ] != sha256_bytes(canonical_json_bytes(raw["requested_execution"])):
        raise BenchmarkError("BENCH_BINDING_REPLAY", "scope hashes differ")
    plan = load_json(root / "plan.json", "retained real plan")
    if (
        raw["plan_sha256"] != sha256_bytes(read_regular_file(root / "plan.json"))
        or plan["decision_digests"] != raw["decision_digests"]
    ):
        raise BenchmarkError("BENCH_PLAN_DRIFT", "retained plan identity differs")
    validate_measurement_parameters(plan["measurement_parameters"])
    parameters = require_object(plan["measurement_parameters"], "parameters")
    cells = _parse_cells(
        plan["cells"],
        inference=is_session(parameters),
        parameters=parameters,
    )
    selected = [cell for cell in cells if cell.cell_id == raw["cell_id"]]
    if (
        len(selected) != 1
        or selected[0].requested_execution != raw["requested_execution"]
        or plan["measurement_parameters"] != raw["measurement_parameters"]
        or plan["report_kind"] != raw["report_kind"]
    ):
        raise BenchmarkError("BENCH_PLAN_DRIFT", "raw route/policy differs from plan")
    if [cell.cell_id for cell in cells] != raw["declared_cell_ids"] or plan["plan_id"] != raw[
        "plan_id"
    ]:
        raise BenchmarkError("BENCH_PLAN_DRIFT", "plan cell closure differs")
    verify_measurement_binding(raw, selected[0])
    verify_route_inputs(
        root,
        require_object(raw["binding"], "binding"),
        selected[0],
        measured=raw["report_kind"] == "benchmark",
        result_identity=raw,
    )
    if raw["publication_eligible"] is not False or raw["qualification"] != "unqualified":
        raise BenchmarkError(
            "BENCH_MEAS_QUALIFICATION", "raw observations cannot assert qualification"
        )
    return selected[0]


def _verify_workload(root: Path, selected: BenchmarkCell) -> JsonObject:
    profile = load_json(root / "profile.json", "retained workload", canonical=True)
    reference = require_object(selected.training_profile, "plan profile")
    verify_reference_bytes(read_regular_file(root / "profile.json"), reference)
    verify_reference_bytes(
        read_regular_file(root / "scenario-manifest.json"),
        require_object(profile["scenario_manifest"], "scenario"),
    )
    verify_reference_bytes(
        read_regular_file(root / "preparation/seed.json"),
        require_object(profile["initialization_input"], "seed"),
    )
    request = load_json(root / "preparation/request.json", "init request", canonical=True)
    if (
        request["request_id"] != "init-" + sha256_bytes(read_regular_file(root / "profile.json"))
        or request["configuration"]
        != (
            inference_configuration(profile, selected.requested_execution, initialize=True)
            if selected.operation == "forward"
            else configuration(profile, selected.requested_execution, training=False)
        )
        or request["requested_execution"] != selected.requested_execution
    ):
        raise BenchmarkError("BENCH_WORKLOAD_IDENTITY", "init differs from bound workload")
    return profile


def _time_budget(raw: JsonObject) -> bool:
    return is_time_budget(require_object(raw["measurement_parameters"], "parameters"))


def _positions(raw: JsonObject) -> list[tuple[JsonValue, JsonObject, int]]:
    if "train_session" in raw:
        return train_session_positions(raw)
    if "forward_session" in raw:
        return time_budget_positions(raw)
    if "tuning" in raw:
        return tuning_positions(raw)
    raise BenchmarkError("BENCH_MEAS_REPLAY", "unknown measurement observation mode")


def _verify_sample_response(
    directory: Path, raw: JsonObject, sample: JsonObject, *, untimed: bool
) -> None:
    response = load_json(directory / "worker-response.json", "worker response", canonical=True)
    require_bound_observations(require_object(raw["binding"], "binding"), response)
    if (
        response["status"] != "succeeded"
        or response["exit_code"] != 0
        or response["duration_ns"] != sample["duration_ns"]
        or response["timing_scope"] != sample["timing_scope"]
        or response["descendant_cleanup_status"] != "linux_subreaper_procfs_no_survivor_observed"
    ):
        raise BenchmarkError("BENCH_ENGINE_EXIT", "ordinary transaction/cleanup did not succeed")
    parameters = require_object(raw["measurement_parameters"], "parameters")
    if (untimed or raw["report_kind"] == "correctness") and (
        sample["duration_ns"] is not None
        or sample["timing_scope"]
        != (
            TRAIN_CORRECTNESS_TIMING_SCOPE
            if not untimed and is_train_session(parameters)
            else CORRECTNESS_TIMING_SCOPE
            if not untimed and _time_budget(raw)
            else "untimed_functional_protocol_smoke"
        )
    ):
        raise BenchmarkError("BENCH_MEAS_MODE", "correctness result contains a clock")
    if (
        not untimed
        and not is_train_session(parameters)
        and (raw["report_kind"] == "benchmark" or is_session(parameters))
    ):
        if _time_budget(raw):
            verify_time_budget_sample(directory, raw, sample, response)
        else:
            verify_session_sample(directory, raw, sample, response)
    for name in ("stdout", "stderr"):
        verify_stream_record(directory, response[name], "worker " + name)


def _verify_sample(
    context: ReplayContext,
    sample: JsonObject,
    position: JsonObject,
    count: int,
    *,
    untimed: bool = False,
) -> None:
    root, raw, inventory, seen = (
        context.root,
        context.raw,
        context.inventory,
        context.seen,
    )
    sample_id = derived_sample_id(raw, position)
    if (
        any(sample[name] != value for name, value in position.items())
        or sample["sample_id"] != sample_id
        or sample["request_id"] != derived_request_id(raw, sample_id)
        or sample["step_count"] != count
    ):
        raise BenchmarkError("BENCH_SAMPLE_IDENTITY", "sample position/count differs")
    relative = Path("samples") / sample_id
    directory = root / relative
    _verify_sample_response(directory, raw, sample, untimed=untimed)
    records = require_array(sample["artifact_files"], "sample files")
    for value in records:
        record = require_object(value, "sample file")
        path = str(record["path"])
        if (
            path in seen
            or not (
                path.startswith(relative.as_posix() + "/")
                or path == memory_path(root, directory).relative_to(root).as_posix()
            )
            or inventory.get(path) != record
        ):
            raise BenchmarkError("BENCH_SAMPLE_FILES", "sample file closure differs")
        seen.add(path)
    verify_utilization(root, sample)
    verify_environment_sidecar(root, sample)
    verify_utilization_role(records, require_object(sample["utilization"], "utilization"))
    if "memory" in sample:
        verify_memory_record(
            root,
            directory,
            sample["memory"],
            unavailable=unavailable_memory_record("terminal_response"),
        )
    completion = sample_completion(context, sample, position, count, verify_measurement_prefix)
    expected_completed: int | None = None
    if "train_session" in raw:
        session_record = require_object(sample["session_time_budget"], "session record")
        expected_completed = require_integer(
            session_record["completed_total_work"],
            1,
            count,
            "acknowledged completed_total_work",
        )
    verify_arm_step_count(
        completion,
        count,
        expected_completed=expected_completed,
        proof=context.trained_weight_proofs.get(directory),
    )
    verify_workload_sample_request(raw, context.profile, sample, directory)
    verify_fingerprint(
        directory,
        require_object(raw["binding"], "binding"),
        sample,
        completion,
        completed_work_count(sample, count),
    )
