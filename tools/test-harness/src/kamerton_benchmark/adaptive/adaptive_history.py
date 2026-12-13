"""Recorded-count restart and authenticated custody within the immutable attempt store."""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
    sha256_bytes,
    validate_relative_path,
)
from ..storage.artifacts import file_record
from ..storage.store import FileStore
from .adaptive_checkpoints import attempt_heads, checkpoint_history_record
from .adaptive_parameters import (
    FAILED_ATTEMPT,
    calibration_history_exclusion,
    is_excluded_comparison,
    measurement_bounds,
    measurement_metadata,
    retained_counts,
)


def preflight_history(
    _parameters: JsonObject,
    scope: str,
    store: FileStore | None,
    adaptive_context: JsonObject | None,
) -> list[JsonValue]:
    if store is None:
        raise BenchmarkError(
            "BENCH_ADAPTIVE_HISTORY", "adaptive preflight requires an explicit history store"
        )
    return prior_measurements(
        store, scope, exclude_comparison=calibration_history_exclusion(adaptive_context)
    )


def scope_identity(
    execution: JsonObject, profile: JsonObject, parameters: JsonObject | None = None
) -> str:
    """A source change does not reset the same engine/scenario/device count history."""
    return sha256_bytes(
        canonical_json_bytes(
            {
                "requested_execution": execution,
                "workload": workload_identity(profile),
                **(
                    {"state_retention": parameters["state_retention"]}
                    if parameters is not None and "state_retention" in parameters
                    else {}
                ),
                **(
                    {"measurement_basis": parameters["measurement_basis"]}
                    if parameters is not None and "measurement_basis" in parameters
                    else {}
                ),
            }
        )
    )


def content_identity(value: JsonValue) -> JsonValue:
    """Authenticated bytes, not their repository locator, determine a value identity."""
    if isinstance(value, dict):
        return {
            name: content_identity(item)
            for name, item in value.items()
            if name != "path" or not {"byte_count", "sha256"} <= value.keys()
        }
    if isinstance(value, list):
        return [content_identity(item) for item in value]
    return value


def workload_identity(profile: JsonObject) -> JsonValue:
    """Bind configurations, initialization, freeze selection and every ordered batch."""
    return content_identity(
        {name: value for name, value in profile.items() if name != "profile_id"}
    )


class IdentityObservation(NamedTuple):
    machine: JsonObject


def change_identities(
    parameters: JsonObject,
    binding: JsonObject,
    execution: JsonObject,
    profile: JsonObject,
    observation: IdentityObservation,
) -> JsonObject:
    """Ignore fresh queue/plan names and the assertion of change itself."""
    declarations: dict[str, JsonObject] = {
        "engine": engine_byte_identity(binding),
        "machine_setup": {
            **observation.machine,
            "runtime_observations": runtime_setup_record(binding),
        },
        "plan": plan_change_identity(parameters, execution, workload_identity(profile)),
    }
    return {
        name: value if name == "machine_setup" else sha256_bytes(canonical_json_bytes(value))
        for name, value in declarations.items()
    }


def plan_change_identity(
    parameters: JsonObject, execution: JsonObject, workload: JsonValue
) -> JsonObject:
    """An actual corrected bound is a plan change, not an initial guess."""
    bounds = require_object(measurement_bounds(parameters), "bounds")
    return {
        "execution": execution,
        "workload": workload,
        "bounds": {name: value for name, value in bounds.items() if name != "change"},
        **(
            {"state_retention": parameters["state_retention"]}
            if "state_retention" in parameters
            else {}
        ),
        **(
            {"measurement_basis": parameters["measurement_basis"]}
            if "measurement_basis" in parameters
            else {}
        ),
    }


def engine_byte_identity(binding: JsonObject) -> JsonObject:
    """Authenticate actual execution inputs, never whole-tree or cosmetic metadata."""
    return {
        "executable_sha256": binding["executable_sha256"],
        **{
            name: sorted(
                [
                    {key: require_object(item, name)[key] for key in ("byte_count", "sha256")}
                    for item in require_array(binding[name], name)
                ],
                key=lambda row: (
                    str(require_object(row, name)["sha256"]),
                    int(str(require_object(row, name)["byte_count"])),
                ),
            )
            for name in ("build_outputs", "runtime_inputs")
        },
    }


def runtime_setup_record(binding: JsonObject) -> JsonObject:
    configuration = require_object(binding.get("build_configuration", {}), "configuration")
    runtime = require_object(configuration.get("runtime_identity", {}), "runtime")
    producer = require_object(runtime.get("producer", {}), "producer")
    return require_object(
        content_identity(
            {
                "executable": runtime.get("executable"),
                "packages": runtime.get("packages"),
                "toolchain": producer.get("toolchain"),
                "device_proof": producer.get("device_proof"),
            }
        ),
        "runtime observations",
    )


def verify_change_identities(
    raw: JsonObject, profile: JsonObject, metadata: JsonObject
) -> JsonObject:
    parameters = require_object(raw["measurement_parameters"], "parameters")
    execution = require_object(raw["requested_execution"], "execution")
    machine = machine_setup_record(require_object(metadata["initial_boundary"], "initial boundary"))
    identities = change_identities(
        parameters,
        require_object(raw["binding"], "binding"),
        execution,
        profile,
        IdentityObservation(machine),
    )
    if (
        metadata["scope_sha256"] != scope_identity(execution, profile, parameters)
        or metadata["machine_setup"] != machine
        or metadata["change_identities"] != identities
    ):
        raise BenchmarkError(
            "BENCH_ADAPTIVE_REPLAY", "recorded engine/scenario/device/setup differs"
        )
    return identities


def prior_measurements(
    store: FileStore,
    scope: str,
    *,
    exclude_comparison: str | None = None,
) -> list[JsonValue]:
    """Two authenticated heads; the durable predecessor chain retains every preceding attempt."""
    ordered = sorted(
        [
            (path, marker)
            for path, marker in attempt_heads(store.root, scope)
            if not is_excluded_comparison(marker["comparison"], exclude_comparison)
        ],
        key=lambda item: int(str(item[1]["queue_revision"])),
    )
    if not ordered:
        return []
    scored = [item for item in ordered if item[1]["scored_set_started"] is True]
    # Preserve the existing authenticated head projection, including the latest score.
    # Every intervening complete or failed attempt remains in the durable chain.
    selected = [scored[-1], ordered[-1]] if scored and scored[-1] != ordered[-1] else [ordered[-1]]
    return [_history_projection(store, path, marker) for path, marker in selected]


def _history_projection(store: FileStore, path: Path, marker: JsonObject) -> JsonObject:
    published = marker.get("published")
    if published is None:
        candidate = store.root / validate_relative_path(
            str(marker["result_bundle"]), "result bundle"
        )
        if (candidate / "manifest.json").is_file():
            raw = load_json(
                candidate / "raw.json", "published raw", canonical=True, document_kind="raw"
            )
            if measurement_metadata(raw)["attempt_id"] == marker["attempt_id"]:
                # Recovery of a crash between atomic directory publication and its catalog marker.
                published = {
                    name: file_record(store.root, candidate / (name + ".json"))
                    for name in ("raw", "report", "profile")
                }
    if published is not None:
        references = require_object(published, "published references")
        for value in references.values():
            reference = require_object(value, "published reference")
            if (
                file_record(
                    store.root,
                    store.root / validate_relative_path(str(reference["path"]), "published path"),
                )
                != reference
            ):
                raise BenchmarkError("BENCH_ADAPTIVE_HISTORY", "published predecessor bytes differ")
        raw_reference = require_object(references["raw"], "raw reference")
        report_reference = require_object(references["report"], "report reference")
        raw = load_json(
            store.root / str(raw_reference["path"]),
            "prior raw",
            canonical=True,
            document_kind="raw",
        )
        report = load_json(
            store.root / str(report_reference["path"]),
            "prior report",
            canonical=True,
            document_kind="report",
        )
        profile = load_json(
            store.root / str(require_object(references["profile"], "profile")["path"]),
            "prior profile",
            canonical=True,
        )
        if (
            measurement_metadata(raw)["attempt_id"] != marker["attempt_id"]
            or scope_identity(
                require_object(raw["requested_execution"], "execution"),
                profile,
                require_object(raw.get("measurement_parameters"), "parameters"),
            )
            != marker["scope_sha256"]
        ):
            raise BenchmarkError(
                "BENCH_ADAPTIVE_HISTORY", "published predecessor scope/attempt differs"
            )
        record = history_record(raw, report, report_reference)
        record["raw_reference"] = raw_reference
        record["source_bundle"] = (
            (store.root / str(raw_reference["path"])).parent.relative_to(store.root).as_posix()
        )
    else:
        record = checkpoint_history_record(marker, file_record(store.root, path))
        record["source_bundle"] = path.parent.relative_to(store.root).as_posix()
        record["checkpoint_references"] = [
            file_record(store.root, item) for item in sorted(path.parent.glob("*.json"))
        ]
    record["store_root"] = str(store.root.resolve())
    return record


def history_record(raw: JsonObject, report: JsonObject, reference: JsonObject) -> JsonObject:
    adaptive = measurement_metadata(raw)
    counts = retained_counts(raw)
    return {
        "result_identity": raw["result_identity"],
        "attempt_id": adaptive["attempt_id"],
        "scope_sha256": adaptive["scope_sha256"],
        "counts": counts,
        "outcome": adaptive["outcome"],
        "scored_set_started": adaptive["scored_set_started"],
        "change_identities": adaptive["change_identities"],
        "queue_revision": adaptive["queue_revision"],
        "report_reference": reference,
        "score_summary": score_summary(report),
    }


def machine_setup_record(boundary: JsonObject) -> JsonObject:
    host = require_object(boundary["host"], "observed host")
    return {
        name: host.get(name)
        for name in (
            "power_profile",
            "cpu_governors",
            "kernel_release",
            "gpu_driver_version",
            "gpu_firmware_version",
        )
    }


def score_summary(report: JsonObject) -> JsonObject:
    """Explicit projection, without rewriting or inheriting stale qualification evidence."""
    return {
        name: report[name]
        for name in (
            "qualification",
            "precision",
            "comparisons",
            "timing_scope",
            "measurement_claim",
            "publication_eligible",
        )
    }


def retain_history(history: list[JsonValue]) -> None:
    """Keep authenticated durable references; predecessor bundles are not copied or re-executed."""
    for value in history:
        record = require_object(value, "history")
        if record["outcome"] == FAILED_ATTEMPT:
            record["retained"] = record["checkpoint_references"]
            continue
        record["retained"] = {"raw": record["raw_reference"], "report": record["report_reference"]}
