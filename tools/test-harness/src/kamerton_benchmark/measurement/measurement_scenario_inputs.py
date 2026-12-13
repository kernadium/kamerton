"""Read-only retained qualification scenario inputs, independent of route execution."""

from importlib import import_module
from pathlib import Path

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    parse_json_bytes,
    require_object,
    require_string,
)
from ..models import DIAGNOSTIC_WORKLOAD_SCHEMA, BenchmarkCell
from ..runtime.route_inputs import (
    authenticated_reference,
    captured_payload_references,
    retained_spec_paths,
    route_input_references,
)
from ..storage.artifacts import file_record


def validate_diagnostic_scope(root: Path, cells: tuple[BenchmarkCell, ...]) -> None:
    """Diagnostic operands may enter only one exact route, never a comparative campaign."""
    for cell in cells:
        profile = parse_json_bytes(
            authenticated_reference(root, require_object(cell.training_profile, "profile")),
            "workload",
        )
        descriptor = parse_json_bytes(
            authenticated_reference(root, require_object(profile["scenario_manifest"], "scenario")),
            "workload descriptor",
        )
        if (
            descriptor.get("schema") != DIAGNOSTIC_WORKLOAD_SCHEMA
            and "diagnostic_id" not in descriptor
        ):
            continue
        limitations: JsonObject = {
            "schema": DIAGNOSTIC_WORKLOAD_SCHEMA,
            "qualification": None,
            "canonical_case": False,
            "accepted_baseline": False,
            "cross_engine_comparison": False,
            "scope": "single_route_only",
        }
        if any(
            name not in descriptor
            or type(descriptor[name]) is not type(value)
            or descriptor[name] != value
            for name, value in limitations.items()
        ):
            raise BenchmarkError("BENCH_DIAGNOSTIC_SCOPE", "diagnostic claim or scope differs")
        for other in cells:
            route = require_object(other.route_binding, "diagnostic route binding")
            if (
                other.requested_execution != cell.requested_execution
                or other.route_binding != cell.route_binding
                or route["qualification"] is not None
            ):
                raise BenchmarkError(
                    "BENCH_DIAGNOSTIC_SCOPE", "diagnostic workload requires one unqualified route"
                )


def preflight_route_inputs(
    root: Path, cell: BenchmarkCell, declaration: JsonObject
) -> list[JsonObject]:
    """Account the actual capture closure once per retained path, before its build."""
    qualification = declaration["qualification"]
    locator = None if qualification is None else require_object(qualification, "qualification")
    binding: JsonObject = {
        **declaration,
        "training_profile": cell.training_profile,
        "qualification_scenario_inputs": qualification_scenario_inputs(root, cell, locator),
    }
    references = captured_payload_references(route_input_references(binding))
    paths = retained_spec_paths(f"spec/{cell.engine_id.split('_', 1)[0]}-package-layout.json")
    references.extend(file_record(root, root / path) for path in paths)
    unique: dict[str, JsonObject] = {}
    for reference in references:
        path = require_string(reference["path"], "retained input path")
        previous = unique.get(path)
        if previous is not None and any(
            previous[name] != reference[name] for name in ("byte_count", "sha256")
        ):
            raise BenchmarkError("BENCH_ROUTE_INPUT", "duplicate retained input identities differ")
        unique[path] = reference
    return [unique[path] for path in sorted(unique)]


def qualification_scenario_inputs(
    root: Path, cell: BenchmarkCell, locator: JsonObject | None
) -> list[JsonValue]:
    """Retain the existing case manifest and selected phase's source denominator."""
    if locator is None or "ready_landing" in locator:
        return []
    profile = parse_json_bytes(
        authenticated_reference(root, require_object(cell.training_profile, "profile")), "profile"
    )
    reference = require_object(profile["scenario_manifest"], "scenario manifest")
    return scenario_references(root, reference, locator)


def scenario_references(root: Path, reference: JsonObject, locator: JsonObject) -> list[JsonValue]:
    payload = authenticated_reference(root, reference)
    identity = import_module("kamerton_canonical.runner.protocol.artifact_identity")
    try:
        manifest = identity.decode_case_manifest(
            payload, expected_byte_count=len(payload), expected_sha256=str(reference["sha256"])
        )
    except identity.CanonicalReferenceError as error:
        raise BenchmarkError("BENCH_BASELINE_SCENARIO", "scenario manifest is invalid") from error
    if (manifest.roster_id, reference["sha256"]) != (
        locator["roster_id"],
        locator["case_manifest_sha256"],
    ):
        raise BenchmarkError("BENCH_BASELINE_SCENARIO", "actual scenario identity differs")
    path = Path(require_string(reference["path"], "scenario path"))
    digest = require_string(reference["sha256"], "case digest")
    if path.parts[-4:] != ("objects", "sha256", digest[:2], digest):
        raise BenchmarkError("BENCH_BASELINE_SCENARIO", "case manifest is not its CAS object")
    collection = path.parents[3]
    phase = require_string(locator["phase_id"], "phase")
    roles = {artifact.role: artifact for artifact in manifest.artifacts}
    references: list[JsonValue] = [reference]
    for operation in ("forward", "backward"):
        artifact = roles.get(f"{phase}_expected_{operation}")
        if artifact is None:
            raise BenchmarkError("BENCH_BASELINE_SCENARIO", "selected phase source is missing")
        item: JsonObject = {
            "path": str(collection / artifact.path),
            "byte_count": int(artifact.byte_count),
            "sha256": artifact.sha256,
        }
        authenticated_reference(root, item)
        references.append(item)
    return references
