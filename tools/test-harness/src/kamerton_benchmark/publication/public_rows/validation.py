"""Closed schema and run-context validation for public benchmark result rows."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path

from ...jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    require_exact_fields,
    require_object,
    require_string,
)
from ...preview.preview_routes import RUNTIME_MODES
from ...results.point_retries import RETRY_TRIGGERS
from ...runtime.git_runner import HEX_OBJECT_ID_PATTERN
from ...training_timing.forward_skip import FORWARD_COMPARISON_UNAVAILABLE_CODES
from .machine_reference import MachineReferenceBinding, validate_machine_reference
from .measurement_validation import (
    DID_NOT_FINISH_WITHIN_TIME_BUDGET_REASON,
    LABEL_MACHINE_STATE_CHECK_FAILED,
    LABEL_MEMORY_RUN_FAILED,
    LABEL_NOT_STEADY,
    LABEL_OUTSIDE_DOUBLING_BAND,
    LABEL_PARTIAL,
    LABEL_STARTS_DIFFERENT_RESULTS,
    LABEL_WARMUP_CUT_BY_TIME_CAP,
    LABEL_WARMUP_DID_NOT_SETTLE,
    MEASUREMENT_LABEL_ORDER,
    MEASUREMENT_LABEL_TEXT,
    NO_BUNDLE_REASONS,
    NOT_ATTEMPTED_AT_THIS_SIZE_REASON,
    PARTIAL_ESTIMATE_NOTE,
    PARTIAL_STOP_LIMITS,
    REASON_DESCRIPTIONS,
    SCALING_NOT_ASSESSED_NOTE,
    SCALING_OUTSIDE_BAND_NOTE,
    WARMUP_NOT_ASSESSED_NOTE,
    validate_measurements,
)
from .output_check import (
    PYTORCH_ENGINE_IDS,
    TRAINING_LABEL,
    validate_output_check,
)
from .routes import (
    PublicResultRoute,
    registered_profiles,
    validate_registered_route,
)

FORMAT_VERSION = 1
REUSED_V010_RESULTS_VERSIONS = frozenset({"0.1.1", "0.1.2"})
V010_PUBLIC_VERSION = "0.1.0"
V010_PUBLIC_COMMIT = "3123e161705620e6e556cc0aa5d2113a0e122186"
V010_PUBLIC_TREE = "61a2f61c2eb87ab0c9b6adcd9ca56abc4fa223af"
_ROW_FIELDS = frozenset(
    {
        "format_version",
        "kamerton_version",
        "profile_id",
        "route",
        "operation",
        "outcome",
        "measurements",
        "output_check",
    }
)
_CONTEXT_ROW_FIELDS = _ROW_FIELDS | {"run_context"}
_TRAINING_ROW_FIELDS = _ROW_FIELDS | {"training_label"}
_TRAINING_CONTEXT_FIELDS = _CONTEXT_ROW_FIELDS | {"training_label"}
_ROUTE_FIELDS = frozenset(
    {"engine_id", "backend_id", "provider_id", "target", "number_type", "plan_id", "name", "ranked"}
)
PREVIEW_POINTS = {
    "diagnostic_network_2_batch1_existing_2a_streams": "Forward, batch 1",
    "diagnostic_network_2_batch16384_existing_2a_streams": "Forward, batch 16,384",
    "network_2_batch16384_adamw32": "AdamW32 training, batch 16,384",
}
_VERSION = re.compile(r"[0-9]+\.[0-9]+(?:\.[0-9]+)*(?:(?:a|b|rc)[0-9]+)?\Z", re.ASCII)
_MAX_IDENTIFIER_LENGTH = 96
_MAX_RUNTIME_VERSION_LENGTH = 64
COMMAND_TEMPLATE_BY_POINT = {
    (
        "forward",
        "diagnostic_network_2_batch1_existing_2a_streams",
    ): "preview_forward_network2_batch1_v1",
    (
        "forward",
        "diagnostic_network_2_batch16384_existing_2a_streams",
    ): "preview_forward_network2_batch16384_v1",
    (
        "ordinary_train_session_completed_work_v1",
        "network_2_batch16384_adamw32",
    ): "preview_training_network2_batch16384_adamw32_v1",
}
MACHINE_CLASSES = frozenset({"laptop", "desktop", "workstation", "server"})
POWER_MODES = frozenset(
    {"low-power", "cool", "quiet", "balanced", "balanced-performance", "performance", "custom"}
)
_RUN_CONTEXT_FIELDS = frozenset(
    {
        "format_version",
        "command",
        "source_revision",
        "source_tree",
        "machine",
        "runtime",
        "known_defects",
    }
)
_COMMAND_FIELDS = frozenset({"status", "template_id"})
_OBJECT_ID_FIELDS = frozenset({"status", "value"})
_MACHINE_FIELDS = frozenset({"status", "class", "power_mode"})
_RUNTIME_FIELDS = frozenset({"status", "id", "version", "mode"})
_DEFECT_FIELDS = frozenset({"status", "ids"})
_PRIOR_ATTEMPT_FIELDS = frozenset({"retry_trigger", "cause"})
_FORWARD_COMPARISON_FIELDS = frozenset({"status", "reason_code", "forward_profile_id"})
_MAX_PRIOR_ATTEMPT_CAUSE_LENGTH = 768
_MIN_PRINTABLE_ASCII = 0x20
_ASCII_DEL = 0x7F
KNOWN_DEFECT_DESCRIPTIONS: Mapping[str, str] = {
    "julia_reactant_gpu_xla_tuning_off_gfx1151": (
        "Julia Reactant GPU runs with XLA tuning off on gfx1151"
    ),
    "mojo_cpu_unpacked_8byte_slots": "Mojo CPU route stores unpacked tensors in 8-byte slots",
    "mojo_gpu_not_qualified_tf32_enabled": (
        "Mojo GPU preview route is not qualified for benchmarking and uses use_tf32=True"
    ),
}
REQUIRED_DEFECT_IDS_BY_ROUTE: Mapping[tuple[str, str], tuple[str, ...]] = {
    ("julia", "GPU"): ("julia_reactant_gpu_xla_tuning_off_gfx1151",),
    ("mojo", "CPU"): ("mojo_cpu_unpacked_8byte_slots",),
    ("mojo", "GPU"): ("mojo_gpu_not_qualified_tf32_enabled",),
}


def required_defect_ids(route: PublicResultRoute) -> tuple[str, ...]:
    """Curated known-defect codes required whenever this route marks defects reviewed."""
    return REQUIRED_DEFECT_IDS_BY_ROUTE.get((route.engine_id, route.target), ())


def is_pinned_v010_result(row: JsonObject) -> bool:
    """True only when a row carries exact public v0.1.0 version, commit, and root tree."""
    if row.get("kamerton_version") != V010_PUBLIC_VERSION:
        return False
    context = row.get("run_context")
    if not isinstance(context, dict):
        return False
    return context.get("source_revision") == {
        "status": "recorded",
        "value": V010_PUBLIC_COMMIT,
    } and context.get("source_tree") == {
        "status": "recorded",
        "value": V010_PUBLIC_TREE,
    }


def _validate_kamerton_version(row: JsonObject, version: str, *, require_pinned_v010: bool) -> None:
    if version in REUSED_V010_RESULTS_VERSIONS and require_pinned_v010:
        if not is_pinned_v010_result(row):
            raise BenchmarkError(
                "BENCH_PUBLIC_RESULT_VERSION",
                f"Kamerton {version} site results admit only exact public v{V010_PUBLIC_VERSION} "
                f"results with pinned commit {V010_PUBLIC_COMMIT} and tree {V010_PUBLIC_TREE}",
            )
        return
    if row["kamerton_version"] != version:
        raise BenchmarkError("BENCH_PUBLIC_RESULT_VERSION", "Kamerton version differs")


def validate_public_result(
    document: object,
    *,
    root: Path,
    hardware_binding: MachineReferenceBinding | None = None,
    require_pinned_v010: bool = False,
) -> JsonObject:
    """Validate the closed public row; any added field, including nested, is rejected."""
    if not isinstance(document, dict):
        raise BenchmarkError("BENCH_SCHEMA_TYPE", "public result must be an object")
    row: JsonObject = document
    training = row.get("operation") == "ordinary_train_session_completed_work_v1"
    route = require_object(row.get("route"), "public route")
    _validate_public_row_fields(row, route, training)
    if type(row["format_version"]) is not int or row["format_version"] != FORMAT_VERSION:
        raise BenchmarkError("BENCH_PUBLIC_RESULT_VERSION", "unsupported public result format")
    version = (root / "VERSION").read_text(encoding="ascii").strip()
    _validate_kamerton_version(row, version, require_pinned_v010=require_pinned_v010)
    registered_route = _validate_public_identity(row, route, root, training)
    measurements = require_object(row["measurements"], "public measurements")
    validate_measurements(measurements, row, training)
    if (
        row["outcome"] == "did_not_run"
        and measurements.get("reason_code") == NOT_ATTEMPTED_AT_THIS_SIZE_REASON
    ):
        ev_profile = require_string(
            require_object(measurements["forward_evidence"], "forward evidence")[
                "forward_profile_id"
            ],
            "forward profile id",
        )
        if registered_profiles(root).get(ev_profile) != "forward":
            raise BenchmarkError(
                "BENCH_PUBLIC_RESULT", "forward_evidence profile is not a registered forward point"
            )
    validate_output_check(
        require_object(row["output_check"], "public output check"),
        row=row,
        route=registered_route,
    )
    if "run_context" in row:
        _validate_run_context(
            require_object(row["run_context"], "run context"), row, registered_route
        )
    if "machine_reference" in row:
        validate_machine_reference(
            require_object(row["machine_reference"], "public machine reference"),
            row=row,
            route=registered_route,
            root=root,
            binding=hardware_binding,
        )
    if "prior_attempt" in row:
        _validate_prior_attempt(require_object(row["prior_attempt"], "public prior attempt"))
    if "forward_comparison" in row:
        _validate_forward_comparison(
            require_object(row["forward_comparison"], "public forward comparison"),
            training=training,
            root=root,
        )
    return row


def _validate_forward_comparison(comparison: JsonObject, *, training: bool, root: Path) -> None:
    if not training:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "forward_comparison is training-only")
    require_exact_fields(comparison, _FORWARD_COMPARISON_FIELDS, "public forward comparison")
    if comparison["status"] != "unavailable":
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", "public forward_comparison status must be unavailable"
        )
    code = comparison["reason_code"]
    if not isinstance(code, str) or code not in FORWARD_COMPARISON_UNAVAILABLE_CODES:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "unknown forward_comparison reason_code")
    profile_id = require_string(comparison["forward_profile_id"], "forward profile id")
    if registered_profiles(root).get(profile_id) != "forward":
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", "forward_comparison profile is not a registered forward point"
        )


def _validate_prior_attempt(prior: JsonObject) -> None:
    require_exact_fields(prior, _PRIOR_ATTEMPT_FIELDS, "public prior attempt")
    trigger = prior["retry_trigger"]
    if not isinstance(trigger, str) or trigger not in RETRY_TRIGGERS:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "unknown prior_attempt retry_trigger")
    cause = require_string(prior["cause"], "prior_attempt cause")
    if (
        len(cause) > _MAX_PRIOR_ATTEMPT_CAUSE_LENGTH
        or "\n" in cause
        or "\r" in cause
        or any(ord(ch) < _MIN_PRINTABLE_ASCII or ord(ch) == _ASCII_DEL for ch in cause)
    ):
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "prior_attempt cause is invalid")


def _validate_public_row_fields(row: JsonObject, route: JsonObject, training: bool) -> None:
    pytorch_training = training and route.get("engine_id") in PYTORCH_ENGINE_IDS
    expected = _TRAINING_ROW_FIELDS if pytorch_training else _ROW_FIELDS
    if "run_context" in row:
        expected = _TRAINING_CONTEXT_FIELDS if pytorch_training else _CONTEXT_ROW_FIELDS
    if "machine_reference" in row:
        expected = expected | {"machine_reference"}
    if "prior_attempt" in row:
        expected = expected | {"prior_attempt"}
    if "forward_comparison" in row:
        expected = expected | {"forward_comparison"}
    require_exact_fields(row, expected, "public result")
    require_exact_fields(route, _ROUTE_FIELDS, "public route")


def _validate_public_identity(
    row: JsonObject, route: JsonObject, root: Path, training: bool
) -> PublicResultRoute:
    if row["outcome"] not in {"preview", "did_not_run", "ran_unusable"}:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "unknown public result outcome")
    _token(row["profile_id"], "profile id")
    _token(row["operation"], "operation")
    _token(route["plan_id"], "route plan id")
    _token(route["engine_id"], "route engine id")
    _token(route["backend_id"], "route backend id")
    _token(route["provider_id"], "route provider id")
    _token(route["target"], "route target")
    _token(route["number_type"], "route number type")
    require_string(route["name"], "route name")
    if type(route["ranked"]) is not bool:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "route ranked flag must be a boolean")
    registered_route = validate_registered_route(root, route)
    profiles = registered_profiles(root)
    expected_operation = profiles.get(str(row["profile_id"]))
    if expected_operation is None:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "profile id is not registered")
    if row["operation"] not in {"forward", "ordinary_train_session_completed_work_v1"}:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "operation is not registered")
    if row["operation"] != expected_operation:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "profile and operation kinds differ")
    pytorch_training = training and route.get("engine_id") in PYTORCH_ENGINE_IDS
    if pytorch_training and row.get("training_label") != TRAINING_LABEL:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", "training label is not the reviewed unranked label"
        )
    return registered_route


def _validate_run_context(context: JsonObject, row: JsonObject, route: PublicResultRoute) -> None:
    require_exact_fields(context, _RUN_CONTEXT_FIELDS, "run context")
    if type(context["format_version"]) is not int or context["format_version"] != FORMAT_VERSION:
        raise BenchmarkError("BENCH_PUBLIC_RESULT_VERSION", "unsupported run context format")
    command = require_object(context["command"], "run context command")
    source_revision = require_object(context["source_revision"], "run context source revision")
    source_tree = require_object(context["source_tree"], "run context source tree")
    machine = require_object(context["machine"], "run context machine")
    runtime = require_object(context["runtime"], "run context runtime")
    defects = require_object(context["known_defects"], "run context known defects")
    require_exact_fields(command, _COMMAND_FIELDS, "run context command")
    require_exact_fields(source_revision, _OBJECT_ID_FIELDS, "run context source revision")
    require_exact_fields(source_tree, _OBJECT_ID_FIELDS, "run context source tree")
    require_exact_fields(machine, _MACHINE_FIELDS, "run context machine")
    require_exact_fields(runtime, _RUNTIME_FIELDS, "run context runtime")
    require_exact_fields(defects, _DEFECT_FIELDS, "run context known defects")
    _validate_context_command(command, row)
    _validate_context_object_id(source_revision, "source revision")
    _validate_context_object_id(source_tree, "source tree")
    _validate_context_machine(machine)
    _validate_context_runtime(runtime, route)
    _validate_context_defects(defects, route)


def _validate_context_command(command: JsonObject, row: JsonObject) -> None:
    expected = COMMAND_TEMPLATE_BY_POINT.get((str(row["operation"]), str(row["profile_id"])))
    if command["status"] == "not_recorded" and command["template_id"] is None:
        return
    if row["outcome"] == "did_not_run":
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", "did_not_run row cannot record an executed command"
        )
    if command["status"] != "recorded" or command["template_id"] != expected or expected is None:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", "command template is not reviewed for this point"
        )


def _validate_context_object_id(entry: JsonObject, label: str) -> None:
    if entry["status"] == "not_recorded" and entry["value"] is None:
        return
    value = require_string(entry["value"], f"public {label}")
    if entry["status"] != "recorded" or HEX_OBJECT_ID_PATTERN.fullmatch(value) is None:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", f"{label} is not a verified public object id")


def _validate_context_machine(machine: JsonObject) -> None:
    if (
        machine["status"] == "not_recorded"
        and machine["class"] is None
        and machine["power_mode"] is None
    ):
        return
    if (
        machine["status"] != "recorded"
        or machine["class"] not in MACHINE_CLASSES
        or machine["power_mode"] not in POWER_MODES
    ):
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", "machine context is not a reviewed machine class and power mode"
        )


def _validate_context_runtime(runtime: JsonObject, route: PublicResultRoute) -> None:
    engine_id = route.engine_id
    if (
        runtime["status"] == "not_recorded"
        and runtime["id"] is None
        and runtime["version"] is None
        and runtime["mode"] is None
    ):
        return
    if runtime["status"] == "not_applicable":
        if engine_id in PYTORCH_ENGINE_IDS:
            raise BenchmarkError("BENCH_PUBLIC_RESULT", "runtime is required for PyTorch routes")
        if any(runtime[name] is not None for name in ("id", "version", "mode")):
            raise BenchmarkError("BENCH_PUBLIC_RESULT", "not-applicable runtime must be empty")
        return
    if runtime["status"] not in {"recorded", "partial"}:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "unknown runtime availability status")
    _validate_runtime_parts(runtime, route)


def _validate_runtime_parts(runtime: JsonObject, route: PublicResultRoute) -> None:
    engine_id = route.engine_id
    runtime_id = runtime["id"]
    if runtime_id is not None and runtime_id != engine_id:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "runtime id differs from registered route")
    if runtime["version"] is not None:
        _safe_version(runtime["version"])
    if runtime["mode"] is not None:
        mode = require_string(runtime["mode"], "runtime mode")
        if mode not in RUNTIME_MODES or (
            route.execution_mode is not None and mode != route.execution_mode
        ):
            raise BenchmarkError("BENCH_PUBLIC_RESULT", "runtime mode differs from registered plan")
        if engine_id in PYTORCH_ENGINE_IDS and (route.execution_mode is None or mode != "eager"):
            raise BenchmarkError(
                "BENCH_PUBLIC_RESULT", "PyTorch mode is not bound to an eager plan"
            )
    complete = (
        runtime_id is not None and runtime["version"] is not None and runtime["mode"] is not None
    )
    if (runtime["status"] == "recorded") != complete:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", "runtime availability does not match its fields"
        )


def _validate_context_defects(defects: JsonObject, route: PublicResultRoute) -> None:
    ids = defects["ids"]
    if not isinstance(ids, list):
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "known defect ids must be an array")
    if defects["status"] == "not_reviewed" and not ids:
        return
    if defects["status"] != "reviewed" or any(
        not isinstance(item, str) or item not in KNOWN_DEFECT_DESCRIPTIONS for item in ids
    ):
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "known defect ids are not curated")
    selected = [str(item) for item in ids]
    if selected != sorted(set(selected)):
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "known defect ids must be unique and sorted")
    missing = [code for code in required_defect_ids(route) if code not in selected]
    if missing:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT",
            "reviewed known defects omit documented route defects: " + ", ".join(missing),
        )


def _safe_version(value: JsonValue) -> None:
    version = require_string(value, "runtime version")
    if (
        not version
        or len(version) > _MAX_RUNTIME_VERSION_LENGTH
        or _VERSION.fullmatch(version) is None
    ):
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "runtime version is not a public version token")


def _token(value: JsonValue, label: str) -> None:
    token = require_string(value, label)
    if (
        not token
        or len(token) > _MAX_IDENTIFIER_LENGTH
        or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", token, re.ASCII) is None
    ):
        raise BenchmarkError("BENCH_PUBLIC_RESULT", f"{label} is not a public identifier")


__all__ = [
    "COMMAND_TEMPLATE_BY_POINT",
    "DID_NOT_FINISH_WITHIN_TIME_BUDGET_REASON",
    "FORMAT_VERSION",
    "KNOWN_DEFECT_DESCRIPTIONS",
    "LABEL_MACHINE_STATE_CHECK_FAILED",
    "LABEL_MEMORY_RUN_FAILED",
    "LABEL_NOT_STEADY",
    "LABEL_OUTSIDE_DOUBLING_BAND",
    "LABEL_PARTIAL",
    "LABEL_STARTS_DIFFERENT_RESULTS",
    "LABEL_WARMUP_CUT_BY_TIME_CAP",
    "LABEL_WARMUP_DID_NOT_SETTLE",
    "MACHINE_CLASSES",
    "MEASUREMENT_LABEL_ORDER",
    "MEASUREMENT_LABEL_TEXT",
    "NOT_ATTEMPTED_AT_THIS_SIZE_REASON",
    "NO_BUNDLE_REASONS",
    "PARTIAL_ESTIMATE_NOTE",
    "PARTIAL_STOP_LIMITS",
    "POWER_MODES",
    "PREVIEW_POINTS",
    "REASON_DESCRIPTIONS",
    "REQUIRED_DEFECT_IDS_BY_ROUTE",
    "REUSED_V010_RESULTS_VERSIONS",
    "SCALING_NOT_ASSESSED_NOTE",
    "SCALING_OUTSIDE_BAND_NOTE",
    "V010_PUBLIC_COMMIT",
    "V010_PUBLIC_TREE",
    "V010_PUBLIC_VERSION",
    "WARMUP_NOT_ASSESSED_NOTE",
    "is_pinned_v010_result",
    "required_defect_ids",
    "validate_public_result",
]
