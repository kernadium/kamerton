"""Authenticate real workload bytes and prepare ordinary transactions outside the clock."""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

from ..adaptive.adaptive_budget import preflight_tuning_budget
from ..adaptive.adaptive_parameters import maximum_workload_steps
from ..comparison.identity import PYTORCH_ENGINE_ID, pytorch_device_identity
from ..forward_session.time_budget import is_time_budget
from ..forward_session.time_budget_collection import preflight_time_budget
from ..jsonio import (
    MAXIMUM_JSON_BYTES,
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    parse_json_bytes,
    read_regular_file,
    require_array,
    require_exact_fields,
    require_integer,
    require_object,
    require_string,
    sha256_bytes,
    validate_relative_path,
)
from ..models import BenchmarkCell, BenchmarkPlan
from ..ordinary.ordinary_requests import (
    artifact_reference,
    configuration,
    inference_configuration,
    initialization_outputs,
    ordinary_request,
    output_declaration,
)
from ..ordinary.ordinary_train import INITIAL_ROLES, consume_completion
from ..runtime.pytorch_fp32_guard import (
    PyTorchTimingRoute,
    require_pytorch_fp32_timing_admission,
)
from ..runtime.route_inputs import authenticated_reference
from ..storage.store import FileStore
from ..supervision.completion_check import require_successful_completion
from ..supervision.worker import WorkerClient
from ..time_budget.time_budget_shared import preflight_train_session
from ..time_budget.train_sequence_inputs import (
    MAXIMUM_CYCLIC_TRAIN_PAIRS,
    TRAIN_SEQUENCE_CONTROL_ROLE,
    is_train_session,
    train_cycle_steps,
    train_sequence_control,
    validate_train_cycle,
)
from ..tuning.tuning_parameters import context_total_work, tuning_context, tuning_protocol_budget
from .measurement_completion import validate_configuration_bytes
from .measurement_inference_inputs import (
    INFERENCE_CONTROL_ROLE,
    MAXIMUM_FORWARD_COUNT,
    copy_forward_parameters,
    copy_initial_training_state,
    final_target_reference,
    forward_fixture_limit,
    inference_control,
    inference_cycle_steps,
    validate_inference_cycle,
)
from .measurement_parameters import maximum_measurement_count, records_only
from .measurement_scenario_inputs import preflight_route_inputs
from .measurement_scenario_inputs import validate_diagnostic_scope as _validate_diagnostic_scope
from .measurement_state_records import lease_initial_state

_PROFILE_FIELDS = frozenset(
    {
        "schema",
        "model_configuration",
        "workload_configuration",
        "optimizer_configuration",
        "initialization_input",
        "freeze_selection",
        "steps",
        "scenario_manifest",
    }
)
_MAXIMUM_BUNDLE_DEPTH = 9

__all__ = [
    "PreparationContext",
    "SampleInvocation",
    "SampleWork",
    "StorageContext",
    "authenticate_workload",
    "copy_forward_parameters",
    "preflight_measurement",
    "prepare_measurement_sample",
    "prepare_workload",
    "require_successful_completion",
    "validate_diagnostic_scope",
]


def validate_diagnostic_scope(root: Path, cells: tuple[BenchmarkCell, ...]) -> None:
    """Retain the existing models import doorway to the one diagnostic scope owner."""
    _validate_diagnostic_scope(root, cells)


class StorageContext(NamedTuple):
    store: FileStore
    directory: Path


class PreparationContext(NamedTuple):
    worker: WorkerClient
    parameters: JsonObject
    deadline_ns: int | None = None
    forward_probe: bool = False


class SampleWork(NamedTuple):
    profile: JsonObject
    cell: BenchmarkCell
    records_only: bool = False
    # A pilot time-budget session declares its forward maximum up to the session safety bound
    # and cycles its K inputs; every other request keeps the ordered 4096-forward prefix.
    forward_maximum: int = MAXIMUM_FORWARD_COUNT
    train_session: bool = False


class SampleInvocation(NamedTuple):
    directory: Path
    step_count: int
    request_id: str


def prepare_workload(
    root: Path,
    storage: StorageContext,
    cell: BenchmarkCell,
    execution: PreparationContext,
) -> JsonObject:
    store, bundle = storage
    worker, parameters = execution.worker, execution.parameters
    profile = authenticate_workload(root, cell, parameters)
    profile_bytes = canonical_json_bytes(profile)
    scenario = require_object(profile["scenario_manifest"], "actual scenario manifest reference")
    store.create_once_bytes(
        bundle / "scenario-manifest.json", authenticated_reference(root, scenario)
    )
    steps = require_array(profile["steps"], "explicit ordered steps")
    longest = require_integer(
        _required_workload_steps(parameters), 1, len(steps), "available longer count"
    )
    limits = _fixture_limits(profile, cell)
    for value in steps[:longest]:
        row = require_object(value, "workload step")
        require_exact_fields(row, frozenset({"input", "target"}), "workload step")
        for role in ("input", "target"):
            authenticated_reference(
                root, require_object(row[role], "fixture reference"), maximum_bytes=limits[role]
            )
    store.create_once_bytes(bundle / "profile.json", canonical_json_bytes(profile))
    initial = require_object(profile["initialization_input"], "explicit initialization input")
    seed = authenticated_reference(root, initial)
    preparation = store.create_directory(
        bundle.relative_to(store.root) / "preparation/outputs"
    ).parent
    store.create_once_bytes(preparation / "seed.json", seed)
    request = ordinary_request(
        "init-" + sha256_bytes(profile_bytes),
        "init",
        cell.requested_execution,
        inference_configuration(profile, cell.requested_execution, initialize=True)
        if cell.operation == "forward" or execution.forward_probe
        else configuration(profile, cell.requested_execution, training=False),
        (
            [
                artifact_reference(
                    "initialization_input",
                    "seed.json",
                    seed,
                    "kamerton:engine_protocol:1.0",
                    "application/json",
                )
            ],
            [
                row
                for row in initialization_outputs()
                if require_object(row, "output")["name"]
                in {"initial_parameters", "initialization_record"}
            ]
            if cell.operation == "forward" or execution.forward_probe
            else initialization_outputs(),
        ),
    )
    store.create_once_json(preparation / "request.json", request)
    response = worker.execute(
        "preparation",
        cell.effective_preparation_timeout_seconds,
        "init",
        measure=False,
        **({"deadline_ns": execution.deadline_ns} if execution.deadline_ns is not None else {}),
    )
    store.create_once_json(preparation / "worker-response.json", response)
    require_successful_completion(response, work_dir=preparation)
    if not records_only(parameters):
        consume_completion(preparation, generic=True)
    return profile


def authenticate_workload(root: Path, cell: BenchmarkCell, parameters: JsonObject) -> JsonObject:
    """Cheap complete workload admission before any registry build is launched."""
    payload = authenticated_reference(root, require_object(cell.training_profile, "profile"))
    profile = parse_json_bytes(payload, "authenticated workload")
    if canonical_json_bytes(profile) != payload:
        raise BenchmarkError("BENCH_JSON_CANONICAL", "workload must be exact canonical JSON bytes")
    require_exact_fields(profile, _PROFILE_FIELDS, "authenticated workload")
    if profile["schema"] != "kamerton.benchmark-workload/v1":
        raise BenchmarkError("BENCH_WORKLOAD_SCHEMA", "unknown real workload")
    validate_configuration_bytes(
        canonical_json_bytes(configuration(profile, cell.requested_execution, training=True))
    )
    if cell.operation == "forward":
        if profile["optimizer_configuration"] is not None:
            raise BenchmarkError(
                "BENCH_MEAS_PHASE", "inference profile must not select an optimizer"
            )
        validate_configuration_bytes(
            canonical_json_bytes(inference_configuration(profile, cell.requested_execution))
        )
    steps = require_array(profile["steps"], "steps")
    longest = require_integer(_required_workload_steps(parameters), 1, len(steps), "available N")
    for name in ("initialization_input", "freeze_selection", "scenario_manifest"):
        authenticated_reference(root, require_object(profile[name], name))
    limits = _fixture_limits(profile, cell)
    for value in steps[:longest]:
        step = require_object(value, "step")
        require_exact_fields(step, frozenset({"input", "target"}), "step")
        for name in ("input", "target"):
            authenticated_reference(
                root, require_object(step[name], name), maximum_bytes=limits[name]
            )
    if cell.operation == "forward":
        validate_inference_cycle(profile, parameters)
    elif is_train_session(parameters):
        validate_train_cycle(
            profile,
            require_integer(parameters["train_cycle_length"], 1, MAXIMUM_CYCLIC_TRAIN_PAIRS, "K"),
        )
    return profile


def _required_workload_steps(parameters: JsonObject) -> int:
    """Cyclic training authenticates its K distinct cycle pairs; other modes authenticate max N."""
    if is_train_session(parameters):
        return require_integer(
            parameters["train_cycle_length"], 1, MAXIMUM_CYCLIC_TRAIN_PAIRS, "train cycle length"
        )
    return maximum_workload_steps(parameters)


def _fixture_limits(profile: JsonObject, cell: BenchmarkCell) -> dict[str, int]:
    """Forward fixtures are bounded by their shape extent; training keeps the 16 MiB budget."""
    return {
        role: forward_fixture_limit(profile, cell.requested_execution, role)
        if cell.operation == "forward"
        else MAXIMUM_JSON_BYTES
        for role in ("input", "target")
    }


def preflight_measurement(
    root: Path,
    plan: BenchmarkPlan,
    cell: BenchmarkCell,
    store: FileStore | None = None,
    adaptive_context: JsonObject | None = None,
) -> list[JsonValue]:
    """Refuse provably impossible bundle budgets and escaping/deep retained paths."""
    parameters = require_object(plan.measurement_parameters, "parameters")
    profile = authenticate_workload(root, cell, parameters)
    declaration = require_object(cell.route_binding, "route")
    # Binary bindings retain identities, not contents, matching capture's payload selection.
    # Build outputs remain separately authenticated by route admission and identity-only.
    references = preflight_route_inputs(root, cell, declaration)
    for reference in references:
        relative = validate_relative_path(
            require_string(reference["path"], "retained path"), "retained path"
        )
        if len(Path("route-inputs", relative).parts) > _MAXIMUM_BUNDLE_DEPTH:
            raise BenchmarkError(
                "BENCH_ARTIFACT_DEPTH", "retained route path exceeds bundle depth nine"
            )
    if plan.report_kind == "build":
        return []
    require_pytorch_fp32_timing_admission(
        root,
        PyTorchTimingRoute(cell.requested_execution, declaration["runtime_inputs"]),
        suite_root=root,
        measured=plan.report_kind == "benchmark",
    )
    tuning = tuning_context(adaptive_context)
    if tuning is not None:
        preflight_tuning_budget(
            parameters,
            profile,
            references,
            [context_total_work(tuning)]
            + (
                [
                    require_integer(
                        tuning["memory_work_count"],
                        1,
                        maximum_measurement_count(parameters),
                        "memory work",
                    ),
                ]
                if tuning["supplemental_run"] != "deferred"
                else []
            ),
            protocol=tuning_protocol_budget(tuning),
        )
        return []
    if is_train_session(parameters):
        return preflight_train_session((plan, cell), profile, references, adaptive_context)
    if is_time_budget(parameters):
        return preflight_time_budget((plan, cell), profile, references, store, adaptive_context)
    raise BenchmarkError("BENCH_MEAS_PHASE", "unknown explicit measurement basis")


def _stage_train_step_inputs(
    root: Path,
    sample_storage: StorageContext,
    work: SampleWork,
    inputs: list[JsonValue],
    count: int,
) -> None:
    if work.train_session:
        cycle = train_cycle_steps(work.profile)
        _sample_input(
            sample_storage,
            TRAIN_SEQUENCE_CONTROL_ROLE,
            train_sequence_control(count, cycle_length=len(cycle)),
            {"contract_id": "kamerton:engine_protocol:1.0", "media_type": "application/json"},
            inputs,
        )
        selected_steps = cycle
    else:
        selected_steps = require_array(work.profile["steps"], "ordered workload steps")[:count]
    tp_meta: JsonObject = {
        "contract_id": "kamerton:tensorpack:1.0",
        "media_type": "application/vnd.kamerton.tensorpack.v1",
    }
    for ordinal, value in enumerate(selected_steps):
        row = require_object(value, "workload step")
        for role in ("input", "target"):
            _sample_input(
                sample_storage,
                f"step_{ordinal:08d}_{role}",
                authenticated_reference(root, require_object(row[role], "workload reference")),
                tp_meta,
                inputs,
            )


def prepare_measurement_sample(
    root: Path,
    storage: StorageContext,
    work: SampleWork,
    invocation: SampleInvocation,
) -> JsonObject:
    store, bundle = storage
    profile, cell, records_only, _forward_maximum, _train_session = work
    sample, count, request_id = invocation
    if cell.operation == "forward":
        return _prepare_inference_sample(root, storage, work, invocation)
    initial = load_json(bundle / "preparation/outputs/report.json", "init report", canonical=True)
    outputs = {
        require_string(require_object(value, "initial output")["name"], "role"): require_object(
            value, "initial output"
        )
        for value in require_array(initial["outputs"], "outputs")
    }
    sample_storage = StorageContext(store=store, directory=sample)
    inputs: list[JsonValue] = []
    for role, original_role in INITIAL_ROLES.items():
        reference = outputs[original_role]
        if records_only:
            inputs.append(lease_initial_state(store, bundle, sample, role, reference))
            continue
        if int(str(reference["byte_count"])) > MAXIMUM_JSON_BYTES and role in {
            "parameters",
            "optimizer_state_tensorpack",
        }:
            copy_initial_training_state(sample_storage, bundle, role, reference, inputs)
            continue
        payload = read_regular_file(
            bundle / "preparation" / require_string(reference["path"], "output path")
        )
        if reference["byte_count"] != str(len(payload)) or reference["sha256"] != sha256_bytes(
            payload
        ):
            raise BenchmarkError(
                "BENCH_TRAIN_ARTIFACT", "initial-state bytes changed before sample preparation"
            )
        _sample_input(sample_storage, role, payload, reference, inputs)
    freeze = require_object(profile["freeze_selection"], "authenticated freeze selection")
    _sample_input(
        sample_storage,
        "freeze_selection",
        authenticated_reference(root, freeze),
        {"contract_id": "kamerton:engine_protocol:1.0", "media_type": "application/json"},
        inputs,
    )
    _stage_train_step_inputs(root, sample_storage, work, inputs, count)
    output_roles = [role for role in INITIAL_ROLES if role != "initialization_record"]
    if cell.engine_id == PYTORCH_ENGINE_ID:
        pytorch_device_identity(cell.requested_execution)
        if not work.train_session:
            raise BenchmarkError(
                "BENCH_MEAS_MODE", "comparison training requires a resident session"
            )
        output_roles = ["parameters"]
    request = ordinary_request(
        request_id,
        "train",
        cell.requested_execution,
        configuration(profile, cell.requested_execution, training=True),
        (
            inputs,
            [output_declaration("next_" + role) for role in output_roles],
        ),
    )
    store.create_once_json(sample / "request.json", request)
    return request


def _prepare_inference_sample(
    root: Path, storage: StorageContext, work: SampleWork, invocation: SampleInvocation
) -> JsonObject:
    """Read identical K distinct inputs once; the authenticated count alone differs."""
    store, bundle = storage
    profile, cell, recording, forward_maximum, _train_session = work
    sample, count, request_id = invocation
    initial = load_json(bundle / "preparation/outputs/report.json", "init report", canonical=True)
    outputs = {
        str(require_object(value, "initial output")["name"]): require_object(
            value, "initial output"
        )
        for value in require_array(initial["outputs"], "outputs")
    }
    reference = outputs["initial_parameters"]
    inputs: list[JsonValue] = []
    if recording:
        inputs.append(lease_initial_state(store, bundle, sample, "parameters", reference))
    elif int(str(reference["byte_count"])) > MAXIMUM_JSON_BYTES:
        copy_forward_parameters(StorageContext(store, sample), bundle, reference, inputs)
    else:
        payload = read_regular_file(bundle / "preparation" / str(reference["path"]))
        if reference["byte_count"] != str(len(payload)) or reference["sha256"] != sha256_bytes(
            payload
        ):
            raise BenchmarkError("BENCH_TRAIN_ARTIFACT", "inference initial weights changed")
        _sample_input(StorageContext(store, sample), "parameters", payload, reference, inputs)
    steps = require_array(profile["steps"], "ordered inference inputs")
    ordered = forward_maximum == MAXIMUM_FORWARD_COUNT
    if not 0 < count <= (len(steps) if ordered else forward_maximum):
        raise BenchmarkError("BENCH_MEAS_COUNT", "inference count exceeds ordered input prefix")
    cycle = inference_cycle_steps(profile)
    limits = _fixture_limits(profile, cell)
    if len(cycle) > count:
        raise BenchmarkError("BENCH_INFERENCE_INPUTS", "K exceeds this arm's forward count")
    if ordered:
        # A pilot session's final target follows its actual completed total, after FINISH.
        store.create_once_bytes(
            sample / "loss-target",
            authenticated_reference(
                root,
                final_target_reference(profile, count),
                maximum_bytes=limits["target"],
            ),
        )
    _sample_input(
        StorageContext(store, sample),
        INFERENCE_CONTROL_ROLE,
        inference_control(count, maximum=forward_maximum),
        {"contract_id": "kamerton:engine_protocol:1.0", "media_type": "application/json"},
        inputs,
    )
    for ordinal, value in enumerate(cycle):
        source = require_object(require_object(value, "step")["input"], "input reference")
        _sample_input(
            StorageContext(store, sample),
            f"step_{ordinal:08d}_input",
            authenticated_reference(
                root,
                source,
                maximum_bytes=limits["input"],
            ),
            {
                "contract_id": "kamerton:tensorpack:1.0",
                "media_type": "application/vnd.kamerton.tensorpack.v1",
            },
            inputs,
        )
    request = ordinary_request(
        request_id,
        "forward",
        cell.requested_execution,
        inference_configuration(profile, cell.requested_execution),
        (inputs, [output_declaration("output")]),
    )
    store.create_once_json(sample / "request.json", request)
    return request


def _sample_input(
    storage: StorageContext,
    role: str,
    payload: bytes,
    reference: JsonObject,
    inputs: list[JsonValue],
) -> None:
    store, sample = storage
    path = "inputs/" + role
    store.create_once_bytes(sample / path, payload)
    inputs.append(
        artifact_reference(
            role,
            path,
            payload,
            require_string(reference["contract_id"], "contract"),
            require_string(reference["media_type"], "media"),
        )
    )


__all_reexports = (require_successful_completion,)
