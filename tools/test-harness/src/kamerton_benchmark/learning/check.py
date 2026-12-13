"""One untimed release learning segment on an admitted ordinary route; the task is supplied."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_object,
    sha256_bytes,
)
from ..measurement.measurement_admission import (
    query_capabilities,
    verified_capabilities,
    verify_untimed_response,
)
from ..measurement.measurement_routes import reverify_route_inputs, verify_bound_launch
from ..measurement.measurement_work import (
    PreparationContext,
    SampleInvocation,
    SampleWork,
    StorageContext,
    authenticate_workload,
    prepare_measurement_sample,
    prepare_workload,
    require_successful_completion,
)
from ..models import BenchmarkCell
from ..ordinary.ordinary_requests import configuration, ordinary_request, output_declaration
from ..ordinary.ordinary_train import consume_completion
from ..runtime.route_inputs import authenticated_reference
from ..storage.store import FileStore
from ..supervision.worker import WorkerClient
from .artifacts import (
    LearningCompletion,
    compare_initial_state,
    consume_learning_outputs,
    input_declarations,
    read_loss,
    train_step_losses,
    verify_segment_start,
)
from .refusal import LearningPairRefusalError, raise_if_pair_refused
from .result import (
    LEARNING_STEP_COUNT,
    failed_result,
    learning_result,
    not_tested_result,
)
from .task import LearningTask, training_residency_status, validate_task


class RouteCheck(Protocol):
    """Verify the prepared route and return the retained record.

    ``run_completed`` is true only after a completed segment, never before it.
    """

    def __call__(self, log_directory: Path, *, run_completed: bool) -> JsonObject: ...


_PARAMETERS: JsonObject = {"workload_steps": LEARNING_STEP_COUNT}


@dataclass(frozen=True, slots=True)
class LearningInvocation:
    """Reuse the caller's prepared route: its worker, closed environment and artifact store.

    ``verify_route`` runs before and after the segment and returns the record it retains.
    """

    root: Path
    storage: StorageContext
    cell: BenchmarkCell
    worker: WorkerClient
    route_binding: JsonObject
    verify_route: RouteCheck


def prepared_route_check(
    root: Path, binding: JsonObject, store: FileStore, timeout_seconds: int
) -> RouteCheck:
    """The existing measurement-route reverification, for a route the harness prepared.

    Under the tuning phase a completed segment is the route's untimed fill: the recheck after
    it retains the saved choices before and after and refuses the run as a result.
    """

    def verify(log_directory: Path, *, run_completed: bool) -> JsonObject:
        reverify_route_inputs(
            root,
            binding,
            log_directory=log_directory,
            storage_owner=store,
            timeout_seconds=timeout_seconds,
        )
        verify_bound_launch(root, binding, log_directory, run_completed=run_completed)
        return {
            "kind": "prepared_measurement_route",
            "binding_sha256": sha256_bytes(canonical_json_bytes(binding)),
        }

    return verify


def run_learning_check(invocation: LearningInvocation, task: LearningTask) -> JsonObject:
    """Retain one observation or an explicit refusal; never a training or ranking claim."""
    store, bundle = invocation.storage
    execution = invocation.cell.requested_execution
    try:
        before = invocation.verify_route(bundle / "route-before", run_completed=False)
        try:
            result = _run_segment(invocation, task)
        except LearningPairRefusalError as refusal:
            result = not_tested_result(
                execution,
                "public_pair_capability_refused",
                refusal.evidence,
                completed_step_count=int(str(refusal.evidence["completed_training_step_count"])),
            )
        # A route that trained nothing, or a segment refused part way, is not a completed run:
        # it keeps its not-tested reason and is never recorded as an untimed tuning fill.
        after = invocation.verify_route(
            bundle / "route-after", run_completed=result["status"] != "not_tested"
        )
    except BenchmarkError as error:
        store.create_once_json(bundle / "learning-result.json", failed_result(execution, error))
        raise
    result["workload"] = invocation.cell.training_profile
    result["route_binding_sha256"] = sha256_bytes(canonical_json_bytes(invocation.route_binding))
    result["route_verification"] = [before, after]
    store.create_once_json(bundle / "learning-result.json", result)
    return result


def _run_segment(invocation: LearningInvocation, task: LearningTask) -> JsonObject:
    execution = invocation.cell.requested_execution
    try:
        capabilities = _discover(invocation)
    except BenchmarkError as error:
        if error.code != "BENCH_CAPABILITY_EVIDENCED_FALSE":
            raise
        evidence: JsonObject = {
            "admission_error": {"code": error.code, "message": str(error)},
            "capability_report_sha256": sha256_bytes(
                canonical_json_bytes(_capability_report(invocation.storage))
            ),
        }
        return not_tested_result(
            execution, "public_dtype_capability_false", evidence, completed_step_count=0
        )
    status = training_residency_status(
        require_object(capabilities["capabilities"], "capabilities"), execution
    )
    if status != "implemented":
        return not_tested_result(
            execution, "public_route_cannot_train", capabilities, completed_step_count=0
        )
    profile = authenticate_workload(invocation.root, invocation.cell, _PARAMETERS)
    validate_task(invocation.root, profile, task)
    start = _initialize(invocation, task, capabilities)
    trained = _train(invocation, profile, start, capabilities)
    losses = _evaluate(invocation, profile, task, trained.outputs["next_parameters"], capabilities)
    result = learning_result(
        execution, initial_state=start, losses=losses, threshold=task.threshold
    )
    result["capability_report_sha256"] = sha256_bytes(canonical_json_bytes(capabilities))
    result["train_report_sha256"] = sha256_bytes(canonical_json_bytes(trained.report))
    result["train_step_losses"] = train_step_losses(trained.report)
    result["heldout_batches"] = list(task.heldout_batches)
    return result


def _discover(invocation: LearningInvocation) -> JsonObject:
    """The full authenticated discovery, inspecting rather than requiring resident training."""
    storage, cell, binding = invocation.storage, invocation.cell, invocation.route_binding
    query_capabilities(storage, cell, invocation.worker, binding, None)
    verified_capabilities(storage.directory, cell.requested_execution, binding)
    return _capability_report(storage)


def _capability_report(storage: StorageContext) -> JsonObject:
    return load_json(
        storage.directory / "capabilities/outputs/report.json",
        "authenticated capability report",
        canonical=True,
    )


def _initialize(
    invocation: LearningInvocation, task: LearningTask, capabilities: JsonObject
) -> JsonObject:
    root, storage = invocation.root, invocation.storage
    directory = storage.directory / "preparation"
    try:
        prepare_workload(
            root, storage, invocation.cell, PreparationContext(invocation.worker, _PARAMETERS)
        )
    except BenchmarkError as error:
        if error.code in {"BENCH_ENGINE_EXIT", "BENCH_ENGINE_UNSUPPORTED"}:
            raise_if_pair_refused(directory, capabilities, completed_step_count=0)
        raise
    verify_untimed_response(directory)
    report = consume_completion(directory, generic=True)
    return compare_initial_state(root, directory, report, task.reference_initial_state)


def _train(
    invocation: LearningInvocation,
    profile: JsonObject,
    start: JsonObject,
    capabilities: JsonObject,
) -> LearningCompletion:
    store, bundle = invocation.storage
    train = store.create_directory(bundle.relative_to(store.root) / "train/outputs").parent
    prepare_measurement_sample(
        invocation.root,
        invocation.storage,
        SampleWork(profile, invocation.cell),
        SampleInvocation(train, LEARNING_STEP_COUNT, "release-learning-train"),
    )
    verify_segment_start(train, start)
    return _execute(invocation, train, ("train", 0), capabilities)


def _evaluate(
    invocation: LearningInvocation,
    profile: JsonObject,
    task: LearningTask,
    parameters: bytes,
    capabilities: JsonObject,
) -> tuple[float, ...]:
    """Public forward-with-targets on the trained parameters; the engine reports its loss."""
    store, bundle = invocation.storage
    losses: list[float] = []
    for ordinal, batch in enumerate(task.heldout_batches):
        directory = store.create_directory(
            bundle.relative_to(store.root) / f"heldout/{ordinal:04d}/outputs"
        ).parent
        _prepare_forward(invocation, profile, directory, batch, parameters)
        observed = _execute(invocation, directory, ("forward", LEARNING_STEP_COUNT), capabilities)
        losses.append(read_loss(observed.outputs["loss"]))
    return tuple(losses)


def _execute(
    invocation: LearningInvocation,
    directory: Path,
    phase: tuple[str, int],
    capabilities: JsonObject,
) -> LearningCompletion:
    verb, completed_step_count = phase
    store, bundle = invocation.storage
    response = invocation.worker.execute(
        directory.relative_to(bundle).as_posix(),
        invocation.cell.timeout_seconds,
        verb,
        measure=False,
    )
    store.create_once_json(directory / "worker-response.json", response)
    raise_if_pair_refused(directory, capabilities, completed_step_count=completed_step_count)
    require_successful_completion(response, work_dir=directory)
    verify_untimed_response(directory)
    return consume_learning_outputs(directory)


def _prepare_forward(
    invocation: LearningInvocation,
    profile: JsonObject,
    directory: Path,
    batch: JsonObject,
    parameters: bytes,
) -> None:
    payloads = {"parameters": parameters}
    for role in ("input", "target"):
        payloads[role] = authenticated_reference(invocation.root, require_object(batch[role], role))
    store = invocation.storage.store
    for role, payload in payloads.items():
        store.create_once_bytes(directory / "inputs" / role, payload)
    execution = invocation.cell.requested_execution
    request = ordinary_request(
        "release-learning-" + directory.name,
        "forward",
        execution,
        configuration(profile | {"optimizer_configuration": None}, execution, training=True),
        (input_declarations(payloads), [output_declaration(role) for role in ("output", "loss")]),
    )
    store.create_once_json(directory / "request.json", request)


__all__ = [
    "LearningInvocation",
    "LearningTask",
    "RouteCheck",
    "prepared_route_check",
    "run_learning_check",
]
