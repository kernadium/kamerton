"""Known lower-bound reservations plus actual retained bundle accounting, never larger caps."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path

from ..forward_session.parameters import is_session, is_single_start_slow_calibration
from ..jsonio import (
    MAXIMUM_JSON_BYTES,
    BenchmarkError,
    JsonObject,
    JsonValue,
    document_json_bytes,
    load_json,
    require_array,
    require_integer,
    require_object,
    sha256_bytes,
    validate_relative_path,
)
from ..measurement.measurement_inference_inputs import inference_control, inference_cycle_steps
from ..measurement.measurement_parameters import maximum_measurement_count, records_only
from ..ordinary.ordinary_train import INITIAL_ROLES
from ..storage.payload_records import retained_bytes
from ..time_budget.train_sequence_inputs import is_train_session
from .adaptive_parameters import (
    MAXIMUM_EVIDENCE_BYTES,
    MAXIMUM_EVIDENCE_FILES,
    SCORED_OUTSIDE_LIMITS,
    UNMEASURABLE,
    adaptive_integer,
    measurement_bounds,
    measurement_metadata,
)


def bundle_usage(bundle: Path) -> JsonObject:
    paths = [path for path in bundle.rglob("*") if path.is_file()]
    return {"file_count": len(paths), "byte_count": sum(path.stat().st_size for path in paths)}


def pending_record_usage(bundle: Path) -> JsonObject:
    """Bundle usage as it will be published: each large payload counts as its bounded record."""
    paths = [path for path in bundle.rglob("*") if path.is_file()]
    return {"file_count": len(paths), "byte_count": sum(retained_bytes(path) for path in paths)}


def sample_file_count(count: int, *, inference_inputs: int | None = None) -> int:
    if inference_inputs is not None:
        # K inputs + weights/control, final output/report/request/worker/telemetry,
        # and the retained post-clock loss operands/document. Independent of N.
        return inference_inputs + 10
    # Ordinary sample: six inputs, two inputs/step, five outputs and four protocol/telemetry files.
    return 15 + 2 * count


def _sample_files(parameters: JsonObject, count: int) -> int:
    if records_only(parameters):
        return recorded_sample_files(parameters)
    length = int(str(parameters["inference_cycle_length"])) if is_session(parameters) else None
    return sample_file_count(count, inference_inputs=length)


def _input_bytes(profile: JsonObject, parameters: JsonObject, count: int) -> int:
    if is_session(parameters):
        return sum(
            fixture_size(
                require_object(require_object(step, "step")["input"], "input")["byte_count"], None
            )
            for step in inference_cycle_steps(profile)
        ) + len(inference_control(count))
    return sum(fixture_sizes(profile)[:count])


def recorded_sample_files(parameters: JsonObject) -> int:
    # Inference additionally keeps the actual final output, its matching target
    # and the post-clock loss document; it never retains all intermediate outputs.
    return 11 if is_session(parameters) else 8


def inference_loss_bytes(profile: JsonObject, count: int) -> int:
    """Known retained operands only; final actual accounting still bounds metadata."""
    work = require_object(profile["workload_configuration"], "workload")
    model = require_object(profile["model_configuration"], "model")
    shape = (
        require_integer(work["batch_size"], 1, (1 << 31) - 1, "batch"),
        require_integer(model["output_width"], 1, (1 << 31) - 1, "output width"),
    )
    # FP32 is the larger of the two admitted output stores; this is a bound,
    # not a claim that BF16 execution was changed to FP32.
    output_bytes = int(
        import_module("kamerton_canonical.tensorpack").tensorpack_extent((("output", 4, shape),))[0]
    )
    step = require_object(require_array(profile["steps"], "steps")[count - 1], "final step")
    target_bytes = fixture_size(require_object(step["target"], "target")["byte_count"], None)
    return output_bytes + target_bytes


def retained_usage(
    bundle: Path, parameters: JsonObject, *, active_forward_sample: Path | None = None
) -> JsonObject:
    """Exclude only the declared leased initial states, never arbitrary large files.

    Without records-only states, a large payload still on disk counts as the record that replaces
    it before publication; publication refuses any large copy that was not replaced.
    """
    if not records_only(parameters):
        return pending_record_usage(bundle)
    usage = bundle_usage(bundle)
    report = bundle / "preparation/outputs/report.json"
    if not report.exists():
        return usage
    initial = load_json(report, "initial state report", canonical=True)
    leased_roles = (
        {"initial_parameters": "parameters"}
        if is_session(parameters)
        else {original: role for role, original in INITIAL_ROLES.items()}
        if is_train_session(parameters)
        else {}
    )
    for value in require_array(initial["outputs"], "initial outputs"):
        reference = require_object(value, "initial output")
        path = bundle / "preparation" / validate_relative_path(str(reference["path"]), "state path")
        leased_role = leased_roles.get(str(reference.get("name", "")))
        if not path.exists() and active_forward_sample is not None and leased_role is not None:
            # A records-only session moves its declared leased initial states into inputs,
            # then returns them. No other sample file, output, or allocation is exempted.
            path = active_forward_sample / "inputs" / leased_role
            if not path.resolve().is_relative_to(bundle.resolve()):
                raise BenchmarkError("BENCH_PATH", "active state lease escapes the bundle")
            if path.is_file() and path.stat().st_size != int(str(reference["byte_count"])):
                raise BenchmarkError("BENCH_TRAIN_ARTIFACT", "active state lease size changed")
        if path.is_file():
            usage["file_count"] = adaptive_integer(usage["file_count"]) - 1
            usage["byte_count"] = adaptive_integer(usage["byte_count"]) - path.stat().st_size
    return usage


def publication_projection(
    bundle: Path, raw: JsonObject, report: JsonObject, manifest: JsonObject
) -> tuple[dict[str, bytes], int, int]:
    """Exact final-document reservation, before any create-once publication."""
    files = require_array(manifest["files"], "files")
    documents: dict[str, bytes] = {}
    for name, document, kind in (("raw.json", raw, "raw"), ("report.json", report, "report")):
        payload = document_json_bytes(document, document_kind=kind, description=name)
        documents[name] = payload
        files.append({"path": name, "byte_count": len(payload), "sha256": sha256_bytes(payload)})
    manifest["files"] = sorted(files, key=lambda value: str(require_object(value, "file")["path"]))
    manifest["file_count"] = len(files)
    documents["manifest.json"] = document_json_bytes(manifest, description="manifest.json")
    total_bytes = adaptive_integer(bundle_usage(bundle)["byte_count"]) + sum(
        len(payload) for payload in documents.values()
    )
    return documents, len(files) + 1, total_bytes


def final_document_reservation() -> int:
    # Three final JSON documents, each bounded by the existing strict parser.
    # This is a hard-cap reservation, not an increased cap or a new measurement threshold.
    return 3 * MAXIMUM_JSON_BYTES


def preflight_tuning_budget(
    parameters: JsonObject,
    profile: JsonObject,
    references: list[JsonObject],
    counts: list[int],
    *,
    protocol: tuple[int, int] = (0, 0),
) -> None:
    """Bound the declared ordinary prefixes against bundle evidence ceilings."""
    maximum = maximum_measurement_count(parameters)
    for count in counts:
        require_integer(count, 1, maximum, "tuning ordinary prefix")
    files = (
        len(references) + sum(_sample_files(parameters, count) for count in counts) + protocol[0]
    )
    required = (
        sum(
            _input_bytes(profile, parameters, count)
            + (inference_loss_bytes(profile, count) if is_session(parameters) else 0)
            for count in counts
        )
        + sum(
            require_integer(row["byte_count"], 0, 1 << 63, "retained bytes") for row in references
        )
        + protocol[1]
    )
    if files > MAXIMUM_EVIDENCE_FILES or required > MAXIMUM_EVIDENCE_BYTES:
        raise BenchmarkError(
            "BENCH_ARTIFACT_BUDGET", "tuning prefixes exceed 4096 files or 128 MiB"
        )


def fixture_sizes(profile: JsonObject, *, maximum_fixture_bytes: int | None = None) -> list[int]:
    return [
        sum(
            fixture_size(
                require_object(require_object(value, "step")[role], "fixture")["byte_count"],
                maximum_fixture_bytes,
            )
            for role in ("input", "target")
        )
        for value in require_array(profile["steps"], "steps")
    ]


def fixture_size(value: JsonValue, maximum: int | None) -> int:
    """Parse a fixture size, optionally enforcing an explicit upper bound."""
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise BenchmarkError("BENCH_SCHEMA_TYPE", "fixture size must be a nonnegative integer")
    return value if maximum is None else require_integer(value, 0, maximum, "fixture size")


def state_bytes(bundle: Path) -> int:
    """Every sample copies initial state and retains complete final state, not only batches.

    A copied large payload is retained as its record, so it counts at the record's bound.
    """
    return sum(
        retained_bytes(path)
        for path in (bundle / "preparation/outputs").glob("*")
        if path.is_file()
    )


def require_actual_adaptive_budget(bundle: Path, parameters: JsonObject) -> None:
    """Unknown engine/metadata outputs cannot earn an accepted over-budget bundle."""
    bounds = measurement_bounds(parameters)
    if bounds is None:
        return
    usage = retained_usage(bundle, parameters)
    if adaptive_integer(usage["file_count"]) > adaptive_integer(
        bounds["evidence_file_limit"]
    ) or adaptive_integer(usage["byte_count"]) > adaptive_integer(bounds["evidence_byte_limit"]):
        raise BenchmarkError(
            "BENCH_UNMEASURABLE_PLAN_LIMITS",
            "retained evidence exceeds this plan's limits; not a permanent engine property",
        )


def verify_actual_budget(root: Path, parameters: JsonObject, metadata: JsonObject) -> None:
    """Enforce declared plan evidence limits unless a recorded plan limit stopped the point."""
    try:
        require_actual_adaptive_budget(root, parameters)
    except BenchmarkError as error:
        if (
            error.code != "BENCH_UNMEASURABLE_PLAN_LIMITS"
            or metadata["limit_reason"]
            not in {"retained_evidence", "wall_time_seconds", "scored_run_budget_seconds"}
            or metadata["outcome"] not in {UNMEASURABLE, SCORED_OUTSIDE_LIMITS}
        ):
            raise
        # The ordinary manifest verifier still enforces unchanged global file/byte caps.


def mark_publication_overflow(raw: JsonObject) -> None:
    """Refuse untimed overflow; only measured attempts have scored/out-of-plan metadata."""
    if raw["report_kind"] != "benchmark":
        raise BenchmarkError(
            "BENCH_ARTIFACT_BUDGET", "untimed result exceeds its declared evidence limits"
        )
    metadata = measurement_metadata(raw)
    metadata["outcome"] = (
        SCORED_OUTSIDE_LIMITS
        if (
            metadata["scored_set_started"] is True
            or is_single_start_slow_calibration(metadata.get("calibration"))
        )
        else UNMEASURABLE
    )
    if metadata["limit_reason"] not in {"wall_time_seconds", "scored_run_budget_seconds"}:
        metadata["limit_reason"] = "retained_evidence"
