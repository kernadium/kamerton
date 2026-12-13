"""One supervised ordinary sample, with optional diagnostic state-record retention."""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from ..adaptive.adaptive_collection import AdaptiveLimitError, AdaptivePrelaunchLimitError
from ..forward_session.time_budget import TIME_BUDGET_POLICY
from ..forward_session.time_budget_session import run_time_budget_sample
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    read_regular_file,
    require_array,
    require_object,
    sha256_bytes,
)
from ..publication.child_observation import require_bound_observations
from ..publication.wall_observation import (
    ObservedSessionError,
    capture_session_load,
    session_load_identity,
)
from ..repeatability.assessment import (
    completed_work_count,
    execution_fingerprint,
    observed_invocation,
)
from ..results.report import derived_request_id, derived_sample_id
from ..runtime.route_inputs import authenticated_reference
from ..storage.artifacts import file_record, sample_artifact_records, verify_consumed_outputs
from ..storage.payload_records import recorded_identities, retain_payload_records
from ..storage.queue_control import require_not_cancelled
from ..train_session.parameters import TRAIN_SESSION_BASIS, is_train_session
from ..train_session.session import run_train_session_sample
from ..tuning.tuning_parameters import tuning_context
from .measurement_inference_inputs import (
    final_target_reference,
    forward_count_maximum,
    forward_fixture_limit,
    loss_count,
)
from .measurement_output_loss import final_output_loss, retain_final_output
from .measurement_parameters import records_only
from .measurement_state_records import run_recorded_sample, state_file_records
from .measurement_work import (
    SampleInvocation,
    SampleWork,
    StorageContext,
    prepare_measurement_sample,
    require_successful_completion,
)
from .session_measurement import (
    run_session_sample,
    session_configuration,
    session_context,
    session_sample_fields,
)

if TYPE_CHECKING:
    from .measurement_execution import MeasurementContext


class SampleObservation(NamedTuple):
    measure: bool
    request_binding: dict[str, str] | None = None


def sample_scope(context: MeasurementContext) -> JsonObject:
    return {
        **context.expected,
        "binding_sha256": sha256_bytes(canonical_json_bytes(context.binding)),
        "requested_execution_sha256": sha256_bytes(
            canonical_json_bytes(context.cell.requested_execution)
        ),
    }


def run_measurement_sample(
    context: MeasurementContext,
    scope: JsonObject,
    position: JsonObject,
    count: int,
    *,
    measure: bool,
) -> JsonObject:
    parameters = require_object(context.plan.measurement_parameters, "parameters")
    if records_only(parameters) and not (
        is_train_session(parameters) and context.plan.report_kind != "benchmark"
    ):
        return run_recorded_sample(
            context,
            scope,
            position,
            count,
            lambda binding: _run_measurement_sample(
                context, scope, position, count, observation=SampleObservation(measure, binding)
            ),
        )
    return _run_measurement_sample(
        context, scope, position, count, observation=SampleObservation(measure)
    )


def _run_measurement_sample(
    context: MeasurementContext,
    scope: JsonObject,
    position: JsonObject,
    count: int,
    *,
    observation: SampleObservation,
) -> JsonObject:
    measure, request_binding = observation
    store, bundle, cell = context.store, context.bundle, context.cell
    require_not_cancelled(store, str(scope["job_id"]))
    sample_id = derived_sample_id(scope, position)
    relative = Path("samples") / sample_id
    directory = store.create_directory(bundle.relative_to(store.root) / relative / "outputs").parent
    request_id = derived_request_id(scope, sample_id)
    started = time.perf_counter_ns()
    parameters = require_object(context.plan.measurement_parameters, "parameters")
    use_records = records_only(parameters) and not (
        is_train_session(parameters) and context.plan.report_kind != "benchmark"
    )
    request = prepare_measurement_sample(
        context.root,
        StorageContext(store=store, directory=bundle),
        SampleWork(
            profile=context.profile,
            cell=cell,
            records_only=use_records,
            forward_maximum=forward_count_maximum(context.adaptive_context),
            train_session=is_train_session(parameters),
        ),
        SampleInvocation(directory=directory, step_count=count, request_id=request_id),
    )
    if request_binding is not None:
        request_binding["sha256"] = sha256_bytes(canonical_json_bytes(request))
    response = _execute_sample(context, relative, directory, position, measure=measure)
    invocation = observed_invocation(started, time.perf_counter_ns(), response)
    store.create_once_json(directory / "invocation-observation.json", invocation)
    output_loss = _record_output_loss(context, directory, count)
    store.create_once_json(
        directory / "utilization.json", require_object(response.get("utilization"), "utilization")
    )
    consumed: list[JsonValue] = []
    if use_records:
        records = state_file_records(bundle, directory)
    else:
        # The engine has exited and its completion was consumed: a large input or output is
        # retained as its record from here on; its consumed identity is the record's payload.
        retain_payload_records(store, directory)
        records = sample_artifact_records(bundle, directory)
        consumed = recorded_identities(bundle, directory)
    verify_consumed_outputs(
        response,
        [*records, *consumed],
        relative,
        expected_file_count=len(require_array(request["expected_outputs"], "outputs")) + 1,
    )
    return {
        **position,
        "sample_id": sample_id,
        "request_id": request_id,
        "step_count": count,
        "duration_ns": response["duration_ns"],
        "timing_scope": response["timing_scope"],
        "repeatability_fingerprint": execution_fingerprint(
            context.binding,
            request,
            load_json(directory / "outputs/report.json", "bound ordinary report", canonical=True),
            completed_work_count(response, count),
            invocation,
        ),
        "artifact_files": records,
        "utilization": file_record(bundle, directory / "utilization.json"),
        "environment_diagnostics": require_object(response["utilization"], "utilization").get(
            "environment_diagnostics"
        ),
        **({"sample_output_loss": output_loss} if cell.operation == "forward" else {}),
        **session_sample_fields(response),
    }


def _execute_sample(
    context: MeasurementContext,
    relative: Path,
    directory: Path,
    position: JsonObject,
    *,
    measure: bool,
) -> JsonObject:
    cell = context.cell
    deadline_ns = context.deadline_ns
    is_train_session_sample = (
        context.adaptive_context is not None
        and context.adaptive_context.get("kind") == TRAIN_SESSION_BASIS
    )
    is_time_budget_sample = is_train_session_sample or (
        context.adaptive_context is not None
        and context.adaptive_context.get("policy") == TIME_BUDGET_POLICY
    )
    timeout = None if is_time_budget_sample else _sample_timeout(context)
    try:
        worker_options = {"deadline_ns": deadline_ns} if deadline_ns is not None else {}
        tuning = tuning_context(context.adaptive_context)
        if is_train_session_sample:
            response = run_train_session_sample(context, relative, directory, measure=measure)
        elif (
            context.adaptive_context is not None
            and context.adaptive_context.get("policy") == TIME_BUDGET_POLICY
        ):
            response = run_time_budget_sample(context, relative, directory, measure=measure)
        elif measure and (
            tuning is not None and session_configuration(tuning)["transport"] == "ordinary_session"
        ):
            response = run_session_sample(context, relative, directory, measure=measure)
        else:
            response = context.worker.execute(
                relative.as_posix(),
                cell.timeout_seconds,
                cell.operation,
                measure=measure,
                **worker_options,
            )
    except BenchmarkError as error:
        completion = directory / "session-completion.json"
        if completion.exists() and not (directory / "worker-response.json").exists():
            context.store.create_once_bytes(
                directory / "worker-response.json", read_regular_file(completion)
            )
        if error.code == "BENCH_ADAPTIVE_WALL_LIMIT":
            # WorkerClient emits this code only before its execute exchange.
            raise AdaptivePrelaunchLimitError("wall_time_seconds") from error
        failure = _failed_session_observation(context, directory, position, error)
        if failure is not None:
            raise failure from error
        raise
    context.store.create_once_json(directory / "worker-response.json", response)
    if (
        not is_time_budget_sample
        and deadline_ns is not None
        and response["status"] == "timed_out"
        and (timeout != cell.timeout_seconds * 1000 or time.perf_counter_ns() >= deadline_ns)
    ):
        raise AdaptiveLimitError("wall_time_seconds")
    require_successful_completion(response, work_dir=directory)
    require_bound_observations(context.binding, response)
    return response


def _failed_session_observation(
    context: MeasurementContext, directory: Path, position: JsonObject, error: BenchmarkError
) -> ObservedSessionError | None:
    """Use only this invocation's READY after its supervised session has closed."""
    captured = capture_session_load(context.store.root, context.bundle, directory)
    if captured is None:
        return None
    observation, evidence = captured
    invocation = session_context(require_object(context.adaptive_context, "session context"))
    observation.update(
        {
            **position,
            **session_load_identity(context),
            "stage": invocation["stage"],
        }
    )
    return ObservedSessionError(error, [observation], evidence)


def _record_output_loss(
    context: MeasurementContext, directory: Path, count: int
) -> JsonObject | None:
    if context.cell.operation != "forward":
        return None
    # WorkerClient has already stopped its external clock, consumed final
    # bytes and verified completion. Loss is deliberately outside that scope.
    retain_final_output(
        context.store, context.bundle, directory, context.profile, context.cell.requested_execution
    )
    if not (directory / "loss-target").exists():
        # A time-budget session's final ordinal is known only after FINISH: its actual completed
        # total, modulo K. Single-request invocations write their target before execution.
        response = load_json(directory / "worker-response.json", "worker response", canonical=True)
        context.store.create_once_bytes(
            directory / "loss-target",
            authenticated_reference(
                context.root,
                final_target_reference(context.profile, loss_count(response, count)),
                maximum_bytes=forward_fixture_limit(
                    context.profile, context.cell.requested_execution, "target"
                ),
            ),
        )
    output_loss = final_output_loss(
        context.bundle, directory, context.profile, context.cell.requested_execution, count
    )
    context.store.create_once_json(directory / "output-loss.json", output_loss)
    return output_loss


def _sample_timeout(context: MeasurementContext) -> int | None:
    if context.deadline_ns is None:
        return None
    timeout = min(
        context.cell.timeout_seconds * 1000,
        (context.deadline_ns - time.perf_counter_ns()) // 1_000_000,
    )
    if timeout < 1:
        raise AdaptivePrelaunchLimitError("wall_time_seconds")
    return timeout
