"""Authenticated route bytes and qualification locators, independent of route execution."""

import os
from copy import deepcopy
from pathlib import Path

from ..comparison.identity import PYTORCH_ENGINE_ID, UNRANKED_STATUS
from ..compiler_inputs.cpp import cpp_output_path
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    descriptor_identity,
    read_regular_file,
    require_array,
    require_exact_fields,
    require_integer,
    require_object,
    require_sha256,
    require_string,
    sha256_bytes,
    validate_relative_path,
)
from .source_binding import SOURCE_FIELDS, source_projection

BINARY_REPLAY_SCOPE = "captured_identities_not_binary_contents"
CPP_BUILD_INTENT_KIND = "registered_cpp_native_build"
_LITERAL_ROUTE_FIELDS = frozenset(
    {
        "argv",
        "environment",
        "runtime_inputs",
        "build_outputs",
        "producer_identity_sha256",
        "qualification",
        "gpu_device_path",
    }
)
# A native image is built at launch for a forward session and for the learning check's train cell.
_CPP_BUILD_INTENT_CELLS = frozenset(
    {
        ("forward", "ordinary_forward_session_completed_work_v1"),
        ("train", "ordinary_train_session_completed_work_v1"),
    }
)


def make_cpp_build_intent(
    root: Path, engine: str, source: JsonObject, commands: list[JsonValue]
) -> JsonObject:
    """Declare source/recipe/selector authority, never unknown future artifact identities."""
    return {
        "kind": CPP_BUILD_INTENT_KIND,
        "engine_id": engine,
        "source": deepcopy(source_projection(source)),
        "build_commands_sha256": sha256_bytes(canonical_json_bytes(commands)),
        "output_path": cpp_output_path(root, engine, commands),
    }


def cpp_build_intent(
    declaration: JsonObject, engine: str, operation: str, phase: str
) -> JsonObject | None:
    """Only an explicit closed C++ session or train declaration selects post-build resolution."""
    if "build_intent" not in declaration:
        return None
    if engine not in {"cpp_hip", "cpp_kokkos"} or (operation, phase) not in _CPP_BUILD_INTENT_CELLS:
        raise BenchmarkError(
            "BENCH_ROUTE_INPUT", "native build intent requires a C++ forward session or train cell"
        )
    require_exact_fields(
        declaration,
        (_LITERAL_ROUTE_FIELDS - {"build_outputs", "producer_identity_sha256"}) | {"build_intent"},
        "native build intent route",
    )
    intent = require_object(declaration["build_intent"], "native build intent")
    require_exact_fields(
        intent,
        frozenset({"kind", "engine_id", "source", "build_commands_sha256", "output_path"}),
        "native build intent",
    )
    if intent["kind"] != CPP_BUILD_INTENT_KIND or intent["engine_id"] != engine:
        raise BenchmarkError("BENCH_ROUTE_INPUT", "native build intent kind or engine differs")
    require_exact_fields(
        require_object(intent["source"], "intent source"), frozenset(SOURCE_FIELDS), "intent source"
    )
    require_sha256(intent["build_commands_sha256"], "intent recipe", error_code="BENCH_ROUTE_INPUT")
    validate_relative_path(require_string(intent["output_path"], "intent output"), "intent output")
    if declaration["runtime_inputs"] != []:
        raise BenchmarkError(
            "BENCH_ROUTE_INPUT", "native intent must not predeclare a generated receipt"
        )
    return intent


def verify_cpp_build_intent(
    declaration: JsonObject,
    expected: JsonObject,
    *,
    producer_root: Path,
) -> None:
    """Join an already scope-validated declaration to the authoritative expected intent."""
    intent = require_object(declaration["build_intent"], "native build intent")
    if intent != expected or declaration["argv"] != [
        str(producer_root / str(expected["output_path"]))
    ]:
        raise BenchmarkError(
            "BENCH_ROUTE_INPUT", "native build intent source, recipe or selector differs"
        )


def closed_environment(value: JsonObject) -> dict[str, str]:
    """One existing closed-environment parser for admission, execution and replay."""
    environment: dict[str, str] = {}
    for name, item in value.items():
        if not name or "=" in name or "\0" in name or not isinstance(item, str) or "\0" in item:
            raise BenchmarkError("BENCH_ROUTE_ENVIRONMENT", "invalid explicit environment entry")
        environment[name] = item
    return environment


def route_report_identity(binding: JsonObject) -> JsonObject:
    """Project the authenticated route identity without implying qualification."""
    identity: JsonObject = {
        name: binding[name]
        for name in (
            "source_commit",
            "source_tree",
            "executable_sha256",
            "engine_id",
            "build_configuration",
        )
    }
    identity.update(source_projection(binding))
    if identity["engine_id"] == PYTORCH_ENGINE_ID:
        if binding.get("engine_status") != UNRANKED_STATUS:
            raise BenchmarkError(
                "BENCH_BASELINE_ADMISSION", "comparison lacks unranked route authority"
            )
        identity["result_class"] = UNRANKED_STATUS
    identity["qualification_sha256"] = (
        sha256_bytes(canonical_json_bytes(binding["qualification"]))
        if binding["qualification"] is not None
        else None
    )
    if "binary_input_replay_scope" in binding:
        identity["binary_input_replay_scope"] = binding["binary_input_replay_scope"]
        identity["build_runtime_input_verification"] = build_runtime_input_verification(binding)
    if binding.get("registered_output_staging"):
        identity["registered_output_staging"] = binding["registered_output_staging"]
    return identity


def route_input_references(binding: JsonObject) -> list[JsonObject]:
    """The profile, runtime, selected scenario and qualification bytes capture replays."""
    values = [
        binding["training_profile"],
        *require_array(binding["runtime_inputs"], "runtime"),
        *require_array(binding["qualification_scenario_inputs"], "scenario inputs"),
    ]
    qualification = binding["qualification"]
    if qualification is not None:
        values.extend(qualification_artifacts(require_object(qualification, "qualification")))
    return [require_object(value, "actual retained input") for value in values]


def retained_spec_paths(layout_path: str) -> tuple[str, ...]:
    """The same four always-retained specification files, before or after build."""
    return (
        "spec/engines.json",
        "spec/quality-gates.json",
        "spec/decisions/MEAS-001.json",
        layout_path,
    )


def captured_payload_references(references: list[JsonObject]) -> list[JsonObject]:
    """Select replayed payloads, not identity-only runtime binaries or build outputs.

    Build outputs are intrinsically identity-only and must not be supplied here.
    Their identities are still authenticated by the ordinary route admission.
    """
    return [reference for reference in references if reference.get("role") != "binary_identity"]


def validate_route_references(
    declaration: JsonObject, *, engine: str, operation: str, phase: str
) -> None:
    """Validate explicit runtime roles and intrinsically identity-only build outputs."""
    intent = cpp_build_intent(declaration, engine, operation, phase)
    for name in ("runtime_inputs",) if intent is not None else ("runtime_inputs", "build_outputs"):
        for value in require_array(declaration[name], name):
            reference_path(
                require_object(value, "route input"), identity_only=name == "runtime_inputs"
            )


def reference_path(reference: JsonObject, *, identity_only: bool = False) -> str:
    """Validate a recorded identity; only runtime inputs may explicitly omit payloads."""
    fields = frozenset({"path", "byte_count", "sha256"})
    if identity_only and "role" in reference:
        fields |= {"role"}
        if reference["role"] not in {"binary_identity", "registered_output_staging"}:
            raise BenchmarkError("BENCH_ROUTE_INPUT", "unsupported runtime input role")
    require_exact_fields(reference, fields, "input reference")
    require_integer(reference["byte_count"], 0, 1 << 63, "input byte count")
    require_sha256(reference["sha256"], "input digest", error_code="BENCH_ROUTE_INPUT")
    return validate_relative_path(require_string(reference["path"], "reference path"), "input")


def verify_reference_identity(root: Path, reference: JsonObject) -> None:
    """Stream-authenticate actual binary/source bytes without applying the JSON payload cap."""
    path = root / reference_path(reference, identity_only=True)
    if not path.resolve(strict=True).is_relative_to(root.resolve(strict=True)):
        raise BenchmarkError("BENCH_ROUTE_INPUT", "input escapes its authenticated root")
    descriptor = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        count, digest = descriptor_identity(descriptor, error_code="BENCH_ROUTE_INPUT")
    finally:
        os.close(descriptor)
    if (count, digest) != (reference["byte_count"], reference["sha256"]):
        raise BenchmarkError(
            "BENCH_ROUTE_INPUT", "authenticated input byte count or digest differs"
        )


def build_runtime_input_verification(binding: JsonObject) -> list[JsonValue]:
    """Project capture/replay status without consulting omitted binaries or a live host."""
    records: dict[str, JsonObject] = {}
    for name in ("runtime_inputs", "build_outputs"):
        for value in require_array(binding[name], name):
            reference = require_object(value, "input identity")
            path = reference_path(reference, identity_only=name == "runtime_inputs")
            record = {field: reference[field] for field in ("path", "byte_count", "sha256")}
            previous = records.get(path)
            if previous is not None and any(previous[field] != record[field] for field in record):
                raise BenchmarkError("BENCH_ROUTE_INPUT", "duplicate input identities differ")
            captured = name == "runtime_inputs" and reference.get("role") != "binary_identity"
            record["verification_status"] = "rehashed" if captured else "identity_bound"
            if previous is None or captured:
                records[path] = record
    return [records[path] for path in sorted(records)]


def authenticated_reference(
    root: Path, reference: JsonObject, *, maximum_bytes: int | None = None
) -> bytes:
    """Read declared bytes within the JSON budget unless a forward shape extent is supplied."""
    relative = reference_path(reference)
    path = root / relative
    if not path.resolve(strict=True).is_relative_to(root.resolve(strict=True)):
        raise BenchmarkError("BENCH_ROUTE_INPUT", "input escapes its authenticated root")
    payload = read_regular_file(path, maximum_bytes=maximum_bytes)
    verify_reference_bytes(payload, reference)
    return payload


def verify_reference_bytes(payload: bytes, reference: JsonObject) -> None:
    if reference["byte_count"] != len(payload) or reference["sha256"] != sha256_bytes(payload):
        raise BenchmarkError(
            "BENCH_ROUTE_INPUT", "authenticated input byte count or digest differs"
        )


def qualification_artifacts(locator: JsonObject) -> list[JsonValue]:
    return [
        *require_array(locator["claimed_role_verdicts"], "roles"),
        locator["two_run_repeat"],
        locator["full_acceptance"],
        *(
            [locator["ready_landing"]]
            if "ready_landing" in locator
            else [locator["ready_copy"], locator["landing_record"]]
        ),
    ]
