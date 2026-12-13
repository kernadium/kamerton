"""Owned measurement-state leases and durable records; fingerprints are not retained states."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from ..adaptive.adaptive_collection import AdaptivePrelaunchLimitError
from ..adaptive.adaptive_parameters import point_counts
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
    require_string,
    sha256_bytes,
    validate_relative_path,
)
from ..machine.measurement_memory import MEMORY_POSITION, memory_path, sample_memory
from ..machine.readiness import observe_readiness
from ..ordinary.ordinary_train import INITIAL_ROLES
from ..repeatability.assessment import assess_point
from ..results.report import derived_sample_id
from ..storage.artifacts import file_record
from ..storage.store import FileStore
from ..storage.store_io import dispose_owned_files, load_owned_json, stream_file_record
from ..supervision.process_supervision import descendants_are_gone, has_clean_descendants
from ..train_session.errors import PointWallStopError, StepSafetyLimitError
from ..train_session.parameters import is_train_session
from ..tuning.tuning_parameters import tuning_context
from .measurement_completion import reported_last_loss, retained_report, terminal_record
from .measurement_parameters import STATE_RECORDS_MODE

__all__ = ["point_counts", "stream_file_record"]

if TYPE_CHECKING:
    from .measurement_execution import MeasurementContext

RECORD_SCHEMA = "kamerton.measurement-state-record/v1"
NOT_MEASURED: JsonObject = {"status": "not_measured", "reason": "implementation_missing"}
PENDING_MEMORY: JsonObject = {"status": "pending", "reason": "observation_follows_invocation"}
PENDING_PEAK: JsonObject = {"status": "pending", "reason": "untimed_run_follows_timed_samples"}
DEFERRED_PEAK: JsonObject = {
    "status": "not_measured",
    "reason": "deferred_to_separate_comparison_arm_memory_after_final_score",
}


STEADY_STEP_PEAK: JsonObject = {
    "status": "not_measured",
    "reason": "observed_during_measured_train_sessions",
}


def peak_memory_intent(invocation: JsonObject | None, *, train_session: bool = False) -> JsonObject:
    """One-step diagnostics do not pretend to be the comparison's peak-memory collector."""
    if invocation is not None and invocation["supplemental_run"] != "arm_peak_memory":
        return DEFERRED_PEAK
    if train_session and invocation is None:
        return STEADY_STEP_PEAK
    return PENDING_PEAK


def state_file_records(bundle: Path, directory: Path) -> list[JsonValue]:
    """Stream artifact fingerprints without relaxing JSON or published-bundle caps."""
    paths = [path for path in sorted(directory.rglob("*")) if path.is_symlink() or path.is_file()]
    sidecar = memory_path(bundle, directory)
    if directory.parent == bundle / "samples" and (sidecar.exists() or sidecar.is_symlink()):
        paths.append(sidecar)
    return [stream_file_record(bundle, path) for path in sorted(paths)]


def initial_outputs(bundle: Path) -> dict[str, JsonObject]:
    report = load_owned_json(bundle, bundle / "preparation/outputs/report.json", "initial report")
    return {
        require_string(require_object(value, "initial output")["name"], "role"): require_object(
            value, "initial output"
        )
        for value in require_array(report["outputs"], "outputs")
    }


def record_point(context: MeasurementContext) -> None:
    """Keep the original recipe/source and point machine observations, without new promises."""
    initial = initial_outputs(context.bundle)
    seed = load_json(
        context.bundle / "preparation/seed.json", "initialization recipe", canonical=True
    )
    context.store.create_once_json(
        context.bundle / "state-point.json",
        {
            "schema": RECORD_SCHEMA,
            "kind": "point",
            "retention_mode": STATE_RECORDS_MODE,
            "recipe": {"profile": context.profile, "initialization_input": seed},
            "source": context.binding,
            "initial_state": list(initial.values()),
            "measurement_parameters": context.plan.measurement_parameters,
            "machine_state": context.session_start,
            "recreation": {"status": "not_claimed", "reason": "requires_original_fixture_sources"},
            "matching_reruns": {
                "status": "pending",
                "reason": "observations_follow_independent_executions",
            },
            "memory": PENDING_MEMORY,
            "peak_memory_run": peak_memory_intent(
                tuning_context(context.adaptive_context),
                train_session=is_train_session(
                    require_object(context.plan.measurement_parameters, "parameters")
                ),
            ),
            "energy_run": NOT_MEASURED,
            "point_record_complete": False,
            "publication_eligible": False,
        },
    )


def lease_initial_state(
    store: FileStore, bundle: Path, sample: Path, role: str, reference: JsonObject
) -> JsonObject:
    """Move, rather than copy, the single initial state; the recovery note precedes this call."""
    source = bundle / "preparation" / _state_path(reference.get("path"), "outputs")
    destination = sample / "inputs" / role
    expected = stream_file_record(bundle, source)
    if (str(expected["byte_count"]), expected["sha256"]) != (
        reference["byte_count"],
        reference["sha256"],
    ):
        raise BenchmarkError("BENCH_TRAIN_ARTIFACT", "initial state changed before lease")
    store.create_directory(destination.parent.relative_to(store.root))
    if destination.exists():
        raise BenchmarkError("BENCH_CREATE_ONCE", "state lease destination already exists")
    dispose_owned_files(bundle, {source: destination}, [])
    return {**reference, "name": role, "path": "inputs/" + role}


def _state_path(value: JsonValue, prefix: str) -> str:
    relative = validate_relative_path(require_string(value, "state path"), "state path")
    if not relative.startswith(prefix + "/"):
        raise BenchmarkError("BENCH_PATH", "state declaration escapes " + prefix)
    return relative


def _transient_files(
    bundle: Path, sample: Path, request_binding: dict[str, str]
) -> tuple[list[JsonValue], list[JsonValue]]:
    """Only declared paths are sampled; each unreadable path becomes an explicit error."""
    records: list[JsonValue] = []
    errors: list[JsonValue] = []
    try:
        request = load_owned_json(bundle, sample / "request.json", "owned state declarations")
        if sha256_bytes(canonical_json_bytes(request)) != request_binding.get("sha256"):
            raise BenchmarkError("BENCH_TRAIN_ARTIFACT", "harness-written request changed")
        declarations = [
            (field, _state_path(require_object(value, "state").get("path"), prefix))
            for field, prefix in (("inputs", "inputs"), ("expected_outputs", "outputs"))
            for value in require_array(request.get(field), "state declarations")
        ]
        for field, relative in declarations:
            path = sample / relative
            # Outputs may not exist on a failed or not-started invocation.
            try:
                records.append(stream_file_record(bundle, path))
            except BenchmarkError as error:
                if field == "expected_outputs" and isinstance(error.__cause__, FileNotFoundError):
                    continue
                errors.append(
                    {
                        "path": path.relative_to(bundle).as_posix(),
                        "code": error.code,
                        "message": str(error),
                    }
                )
    except BenchmarkError as error:
        errors.append(
            {
                "path": (sample / "request.json").relative_to(bundle).as_posix(),
                "code": error.code,
                "message": str(error),
            }
        )
    return records, errors


def _release_and_remove(
    store: FileStore,
    bundle: Path,
    sample: Path,
    records: list[JsonValue],
    *,
    inference: bool = False,
) -> None:
    """Called only after the terminal record is durable and the worker reports joined cleanup."""
    current = {
        str(row["path"]): stream_file_record(bundle, bundle / str(row["path"]))
        for value in records
        if (row := require_object(value, "transient"))
    }
    initial = initial_outputs(bundle)
    leases = {"parameters": INITIAL_ROLES["parameters"]} if inference else INITIAL_ROLES
    for value in records:
        row = require_object(value, "transient")
        if current.get(str(row["path"])) != row:
            raise BenchmarkError("BENCH_TRAIN_ARTIFACT", "transient changed after durable record")
    for role, original in leases.items():
        leased = sample / "inputs" / role
        reference = initial[original]
        observed = current.get(leased.relative_to(bundle).as_posix())
        if observed is None:
            raise BenchmarkError("BENCH_TRAIN_ARTIFACT", "leased initial state is absent")
        row = require_object(observed, "leased state")
        if (str(row["byte_count"]), row["sha256"]) != (
            reference["byte_count"],
            reference["sha256"],
        ):
            raise BenchmarkError("BENCH_TRAIN_ARTIFACT", "leased initial state changed")
    returns = {}
    for role, original in leases.items():
        leased = sample / "inputs" / role
        destination = bundle / "preparation" / _state_path(initial[original].get("path"), "outputs")
        returns[leased] = destination
    removals = [
        bundle / str(require_object(value, "owned transient")["path"])
        for value in records
        if bundle / str(require_object(value, "owned transient")["path"]) not in returns
    ]
    dispose_owned_files(bundle, returns, removals)
    store.create_once_json(
        sample / "state-disposition.json",
        {"status": "states_removed", "initial_state": "returned_for_next_sample"},
    )


def run_recorded_sample(
    context: MeasurementContext,
    scope: JsonObject,
    position: JsonObject,
    count: int,
    execute: Callable[[dict[str, str]], JsonObject],
) -> JsonObject:
    """Persist outcomes before cleanup; persistence errors chain the invocation failure."""
    bundle, store = context.bundle, context.store
    sample, recovery = _start_sample(context, scope, position, count)
    result: JsonObject | None = None
    failure: BaseException | None = None
    request_binding: dict[str, str] = {}
    try:
        result = execute(request_binding)
    except BaseException as caught:
        failure = caught
    try:
        loss_value = result.get("sample_output_loss") if result is not None else None
        evidence = _sample_evidence(
            context,
            sample,
            failure,
            request_binding,
            output_loss=loss_value if isinstance(loss_value, dict) else None,
        )
        if failure is None:
            failure = _completion_failure(evidence, inference=context.cell.operation == "forward")
        record = terminal_record(recovery, evidence, failure)
        # create_once_json fsyncs the file and its parent before state removal.
        store.create_once_json(sample / "state-record.json", record)
        if record["cleanup"] == "eligible_after_record":
            _release_and_remove(
                store,
                bundle,
                sample,
                require_array(record["transient_files"], "transient files"),
                inference=context.cell.operation == "forward",
            )
    except BaseException as persistence_error:
        if failure is not None:
            if persistence_error.__cause__ is not None:
                persistence_error.add_note(f"Original invocation failure: {failure!r}")
                persistence_error.__context__ = failure
                raise
            raise persistence_error from failure
        raise
    if failure is not None:
        raise failure
    if result is None:
        raise BenchmarkError("BENCH_STATE_RECORD", "sample lacks a terminal result")
    return {
        **result,
        "artifact_files": state_file_records(bundle, sample),
        **({"memory": record["memory"]} if position.get("arm") == "memory" else {}),
    }


def _completion_failure(evidence: JsonObject, *, inference: bool) -> BenchmarkError | None:
    if evidence["fingerprint_errors"]:
        return BenchmarkError("BENCH_STATE_RECORD", "declared artifact fingerprint failed")
    if evidence["last_training_loss"] == {
        "status": "not_measured",
        "reason": "engine_report_not_available",
    }:
        return BenchmarkError("BENCH_STATE_RECORD", "sample completion report unavailable")
    if inference and evidence.get("sample_output_loss") is None:
        return BenchmarkError("BENCH_STATE_RECORD", "post-clock inference loss unavailable")
    return None


def _sample_evidence(
    context: MeasurementContext,
    sample: Path,
    failure: BaseException | None,
    request_binding: dict[str, str],
    *,
    output_loss: JsonObject | None = None,
) -> JsonObject:
    bundle = context.bundle
    inference = context.cell.operation == "forward"
    response_path = sample / "worker-response.json"
    response = (
        load_json(response_path, "terminal response", canonical=True)
        if response_path.exists()
        else None
    )
    not_started = (
        isinstance(failure, AdaptivePrelaunchLimitError)
        or (isinstance(failure, PointWallStopError) and failure.terminal_record is None)
    ) and response is None
    safe = (
        descendants_are_gone(response, allow_cancelled=isinstance(failure, PointWallStopError))
        if isinstance(failure, (StepSafetyLimitError, PointWallStopError))
        else has_clean_descendants(response)
    ) or not_started
    transient, errors = _transient_files(bundle, sample, request_binding) if safe else ([], [])
    evidence: JsonObject = {
        "worker_response": response,
        "launch_status": "not_started"
        if not_started
        else "terminal_response"
        if response is not None
        else "unknown",
        "transient_files": transient,
        "fingerprint_errors": errors,
        "last_training_loss": (
            {"status": "not_measured", "reason": "inference_not_training"}
            if inference
            else (
                reported_last_loss(retained_report(sample / "outputs/report.json", bundle))
                if safe and not errors
                else reported_last_loss(None)
            )
        ),
        "cleanup": "eligible_after_record" if safe and not errors else "retained_for_recovery",
    }
    evidence["memory"] = sample_memory(bundle, sample, evidence["launch_status"])
    if inference:
        # This value originates from the harness's completed in-memory result,
        # not a sibling document the engine could have precreated/rewritten.
        evidence["sample_output_loss"] = output_loss if safe and not errors else None
    return evidence


def _start_sample(
    context: MeasurementContext, scope: JsonObject, position: JsonObject, count: int
) -> tuple[Path, JsonObject]:
    bundle, store = context.bundle, context.store
    sample = bundle / "samples" / derived_sample_id(scope, position)
    mains = require_object(
        require_object(observe_readiness()["observations"], "host")["mains"], "mains"
    )
    recovery: JsonObject = {
        "schema": RECORD_SCHEMA,
        "kind": "sample",
        "retention_mode": STATE_RECORDS_MODE,
        "position": position,
        "step_count": count,
        "scratch_location": str(sample.resolve()),
        "initial_source": str((bundle / "preparation/outputs").resolve()),
        "scratch_peak_basis": (
            "one_initial_state_plus_one_current_output_state_plus_current_input_prefix_and_records"
        ),
        "free_space_bytes": shutil.disk_usage(bundle).free,
        "free_space_gate": False,
        "power_source": {
            "state": "mains"
            if mains["status"] == "online"
            else "battery"
            if mains["status"] == "offline"
            else "unknown",
            "observation": mains,
        },
        "memory": PENDING_MEMORY,
        "energy": NOT_MEASURED,
        "publication_eligible": False,
    }
    store.create_once_json(
        sample / "state-recovery.json",
        recovery | {"status": "started", "recovery": "retain_scratch_if_terminal_record_missing"},
    )
    return sample, recovery


def finish_point(store: FileStore, bundle: Path, raw: JsonObject) -> None:
    """No later invocation consumes these initial states; record their disposition first."""
    initial = initial_outputs(bundle)
    current = {
        str(require_object(value, "initial state")["path"]): require_object(value, "initial state")
        for value in state_file_records(bundle, bundle / "preparation/outputs")
    }
    for reference in initial.values():
        observed = current.get("preparation/" + str(reference["path"]))
        if observed is None or (str(observed["byte_count"]), observed["sha256"]) != (
            reference["byte_count"],
            reference["sha256"],
        ):
            raise BenchmarkError(
                "BENCH_TRAIN_ARTIFACT", "initial state changed before final disposal"
            )
    store.create_once_json(
        bundle / "state-point-finished.json",
        {
            "schema": RECORD_SCHEMA,
            "status": "completed",
            "initial_state": list(initial.values()),
            "step_counts": point_counts(raw),
            "matching_reruns": assess_point(raw),
            "point_record": file_record(bundle, bundle / "state-point.json"),
            "peak_memory_run": file_record(
                bundle,
                bundle / "samples" / derived_sample_id(raw, MEMORY_POSITION) / "state-record.json",
            )
            if "memory_run" in raw
            else None,
        },
    )
    dispose_owned_files(
        bundle,
        {},
        [
            bundle / "preparation" / _state_path(reference.get("path"), "outputs")
            for reference in initial.values()
        ],
    )
