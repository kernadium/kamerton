"""Engine-neutral per-scenario role/repeat records for the supplied route locator.

These are only the two record classes this adapter can actually establish.
Full route qualification requires separate evidence; this module never
promotes a partial bundle to an accepted route.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import cast

from kamerton_benchmark.jsonio import (
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    parse_json_bytes,
    read_regular_file,
    require_array,
    require_object,
    require_string,
    sha256_bytes,
)
from kamerton_benchmark.runtime.interpreted_runtime import (
    verify_runtime_identity,
    verify_runtime_producer,
)
from kamerton_canonical.diagnostics.tolerance_comparison_identity import phase_comparison_id
from native_graph_qualification_comparison import case_members, records, selected_case1b_manifest
from native_graph_qualification_transport import (
    REQUIRED_RUN_COUNT,
    GraphCapture,
    ProducerBinding,
    authenticate_producer,
    require,
    retain_file,
    retained,
)


@dataclass(frozen=True, slots=True)
class RoleRecordSelection:
    """The external scenario claim and build binding; observations cannot shrink it."""

    engine_id: str
    route: JsonObject
    binding: ProducerBinding
    claimed_roles: tuple[str, ...]
    scenario: JsonObject


def scenario_claim(fixture_root: Path, selected_manifest: JsonObject) -> JsonObject:
    """Carry the authenticated case1b scope, never an engine-wide training claim."""
    manifest = parse_json_bytes(retained(fixture_root, selected_manifest), "selected scenario")
    require(
        selected_manifest["sha256"] == selected_case1b_manifest(fixture_root)["sha256"]
        and manifest["roster_id"] == "1b"
        and manifest["numeric_mode"] == "bf16",
        "only the approved case1b scope is presently verified by this adapter",
    )
    return {
        "roster_id": manifest["roster_id"],
        "phase_id": "phase01",
        "case_manifest_sha256": selected_manifest["sha256"],
        "claimed_operations": ["backward-from-cache", "forward"],
    }


def claimed_case_roles(fixture_root: Path, selected_manifest: JsonObject) -> tuple[str, ...]:
    """Derive the complete persisted denominator from the selected source, not outputs."""
    members = case_members(fixture_root, selected_manifest)
    roles = [
        phase_comparison_id(record.name, phase=phase)
        for phase in ("forward", "backward")
        for record in records(retained(fixture_root, members["phase01_expected_" + phase]))
    ]
    require(bool(roles) and len(roles) == len(set(roles)), "selected case role denominator differs")
    return tuple(sorted(roles))


def selected_route(layout_path: Path, execution: JsonObject) -> JsonObject:
    """Select the real layout-owned row without relabelling the FP32 provider."""
    layout = parse_json_bytes(read_regular_file(layout_path), "selected package layout")
    engines = require_array(layout["engines"], "registered engines")
    matches: list[JsonObject] = []
    for value in engines:
        engine = require_object(value, "registered engine")
        if engine["engine_id"] != execution["engine_id"]:
            continue
        candidates = (
            require_array(engine["routes"], "registered routes") if "routes" in engine else [engine]
        )
        for candidate in candidates:
            route = require_object(candidate, "selected route")
            selected = (
                execution["configuration_id"]
                in require_array(route["configuration_ids"], "configs")
                if "configuration_ids" in route
                else all(
                    route[key] == execution[key]
                    for key in ("backend_id", "provider_id", "target_id", "device_id")
                )
            )
            if selected:
                matches.append(route)
    require(len(matches) == 1, "configuration lacks one layout-owned route")
    route = matches[0]
    require(
        all(
            route[key] == execution[key]
            for key in ("backend_id", "provider_id", "target_id", "device_id")
        ),
        "layout and actual execution route differ",
    )
    return route


def role_rows(judgment: JsonObject) -> dict[str, list[JsonValue]]:
    """Keep both existing judge outcomes; an unresolved/failed role stays nonPASS."""
    rows: dict[str, list[JsonValue]] = {}
    for value in require_array(judgment["phases"], "judged phases"):
        phase = require_object(value, "judged phase")
        runs = require_array(phase["runs"], "judged runs")
        require(
            len(runs) == REQUIRED_RUN_COUNT and bool(runs[0]) and bool(runs[1]),
            "two nonempty judgments are required",
        )
        first_run = require_array(runs[0], "first judged run")
        second_run = require_array(runs[1], "second judged run")
        require(len(first_run) == len(second_run), "judged own-run role closure differs")
        for left_value, right_value in zip(first_run, second_run, strict=True):
            left = require_object(left_value, "first judged role")
            right = require_object(right_value, "second judged role")
            require(left["stored_name"] == right["stored_name"], "judged role order differs")
            first = require_object(left["result"], "first role verdict")
            second = require_object(right["result"], "second role verdict")
            # NoEvidence has no comparison_id. Keep its exact reason and use
            # the declared phase/name join rather than fabricating a PASS.
            phase_name = require_string(phase["phase"], "judged phase name")
            require(phase_name in ("forward", "backward"), "judged phase is unsupported")
            identity = phase_comparison_id(
                require_string(left["stored_name"], "stored role"),
                phase="forward" if phase_name == "forward" else "backward",
            )
            require(identity not in rows, "comparison role identity repeats")
            rows[identity] = [first, second]
    require(bool(rows), "zero compared roles cannot form a qualification record")
    return rows


def retain_judged_roles(
    directory: Path,
    common: JsonObject,
    rows: dict[str, list[JsonValue]],
    judgment: JsonObject,
) -> tuple[list[JsonValue], bool]:
    """Retain every original two-run judgment, including failed/unverifiable ones."""
    references: list[JsonValue] = []
    passed = True
    for ordinal, (identity, results) in enumerate(sorted(rows.items())):
        role_pass = all(
            require_object(item, "role verdict").get("passed") is True for item in results
        )
        passed = passed and role_pass
        document = common | {
            "role_id": identity,
            "verdict": "PASS" if role_pass else "NONPASS",
            "case_manifest_sha256": judgment["case_manifest_sha256"],
            "capture_sha256": judgment["capture_sha256"],
            "run_judgments": results,
        }
        reference = retain_file(
            directory, f"qualification/role-{ordinal:03d}.json", canonical_json_bytes(document)
        )
        reference["byte_count"] = int(require_string(reference["byte_count"], "record byte count"))
        references.append(reference)
    return references, passed


def verify_record_producer(capture: GraphCapture, binding: ProducerBinding, engine_id: str) -> None:
    """Admit source and actual launch identity before any record is published."""
    producer = require_object(capture.index["producer"], "engine producer")
    files = authenticate_producer(producer, binding, engine_id, require_executable=True)
    if binding.runtime_identity is not None:
        runtime = require_object(capture.index["runtime_identity"], "interpreted runtime identity")
        verify_runtime_identity(binding.runtime_identity, runtime)
        verify_runtime_producer(runtime, producer)
        require(
            not files
            and require_object(runtime["executable"], "runtime executable")["sha256"]
            == binding.executable_sha256,
            "role runtime executable binding differs",
        )


def _require_role_capture_binding(
    capture: GraphCapture, judgment: JsonObject, selection: RoleRecordSelection
) -> tuple[JsonObject, ProducerBinding, tuple[str, ...]]:
    """Admit capture, scenario and actual route before publishing any role evidence."""
    route = selection.route
    require(judgment.get("engine_id") == selection.engine_id, "role judgment engine differs")
    binding = selection.binding
    expected_claimed_roles = selection.claimed_roles
    verify_record_producer(capture, binding, selection.engine_id)
    require(capture.runs[0] == capture.runs[1], "role record own-route repeat failed")
    require(judgment["capture_sha256"] == capture.index_sha256, "judgment capture binding differs")
    require(
        judgment["case_manifest_sha256"]
        == require_object(capture.index["case_manifest"], "capture case")["sha256"],
        "judgment scenario binding differs",
    )
    require(
        selection.scenario["case_manifest_sha256"] == judgment["case_manifest_sha256"],
        "selected scenario claim differs",
    )
    execution = require_object(capture.index["execution"], "actual execution")
    require(
        execution["engine_id"] == selection.engine_id
        and (
            "configuration_ids" not in route
            or execution["configuration_id"] in require_array(route["configuration_ids"], "configs")
        )
        and all(
            execution[key] == route[key]
            for key in ("backend_id", "provider_id", "target_id", "device_id")
        ),
        "role record actual route binding differs",
    )
    return route, binding, expected_claimed_roles


def retain_role_records(
    directory: Path,
    *,
    capture: GraphCapture,
    judgment: JsonObject,
    selection: RoleRecordSelection,
) -> JsonObject:
    """Write exact per-role and repeat evidence, leaving the review/landing gap explicit."""
    route, binding, expected_claimed_roles = _require_role_capture_binding(
        capture, judgment, selection
    )
    rows = role_rows(judgment)
    require(
        tuple(sorted(rows)) == expected_claimed_roles
        and expected_claimed_roles == tuple(sorted(set(expected_claimed_roles))),
        "complete selected scenario role denominator differs",
    )
    claimed_roles = cast(list[JsonValue], sorted(rows))
    common: JsonObject = selection.scenario | {
        "engine_id": selection.engine_id,
        "route": route,
        "source_commit": binding.commit,
        "source_tree": binding.tree,
        "executable_sha256": binding.executable_sha256,
        "claimed_role_set_sha256": sha256_bytes(canonical_json_bytes(claimed_roles)),
    }
    if binding.runtime_identity is not None:
        common["runtime_identity"] = binding.runtime_identity
    if "same_computation" in capture.index:
        # Every record and locator carry both execution-settings and tuning-choice digests.
        computation = require_object(capture.index["same_computation"], "same computation")
        common.update(
            execution_settings_sha256=computation["execution_settings_sha256"],
            tuning_choices_sha256=computation["tuning_choices_sha256"],
        )
    references, passed = retain_judged_roles(directory, common, rows, judgment)
    repeat = common | {
        "status": "PASS",
        "run_count": 2,
        "capture_sha256": capture.index_sha256,
        "scope": "persisted_case_roles_only_not_complete_training_or_residency",
    }
    reference = retain_file(
        directory, "qualification/two-run-repeat.json", canonical_json_bytes(repeat)
    )
    reference["byte_count"] = int(require_string(reference["byte_count"], "record byte count"))
    locator = common | {
        "claimed_roles": claimed_roles,
        "claimed_role_verdicts": references,
        "two_run_repeat": reference,
        "scenario_role_verdicts_passed": passed,
        "qualification_complete": False,
        "missing_evidence": ["full_acceptance", "ready_copy", "landing_record"],
    }
    # Runtime identity is carried by the named records and existing runtime-input
    # reference, not a new field in the closed accepted-locator interface.
    locator.pop("runtime_identity", None)
    retain_file(directory, "qualification/partial-locator.json", canonical_json_bytes(locator))
    return locator
