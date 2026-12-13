"""Engine-neutral capture adapter into the ONE existing canonical judge.

This covers the authenticated selected scenario's persisted graph roles only. It
does not claim standalone-operation, complete SCEN lifecycle, elementary-route,
residency, timing, or full-acceptance qualification from a graph capture.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from kamerton_benchmark.jsonio import (
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    parse_json_bytes,
    read_regular_file,
    require_integer,
    require_object,
    require_sha256,
    require_string,
    sha256_bytes,
    validate_artifact_path,
)
from kamerton_canonical.diagnostics import native_graph_comparison
from kamerton_canonical.diagnostics.elementary_envelope import (
    canonical_elementary_envelope_catalog,
)
from kamerton_canonical.diagnostics.tolerance_asset_codec import decode_tolerance_asset
from kamerton_canonical.diagnostics.tolerance_calibration import CalibratedToleranceScope
from kamerton_canonical.diagnostics.tolerance_comparison_identity import phase_comparison_id
from kamerton_canonical.runner.artifacts.artifact_records import stored_tensor_records
from kamerton_canonical.runner.current_answers.placement import answer_directory
from kamerton_canonical.runner.protocol.artifact_identity import CaseManifest, decode_case_manifest
from kamerton_canonical.runner.protocol.protocol_records import read_authenticated_file
from kamerton_canonical.runner.suite.suite_records import decode_suite_manifest
from kamerton_canonical.tensorpack import TensorRecord
from native_graph_qualification_transport import (
    MAXIMUM_CAPTURE_BYTES,
    REQUIRED_RUN_COUNT,
    GraphCapture,
    require,
    retain_file,
)

records = stored_tensor_records


def retained_answer(root: Path, reference: JsonObject) -> bytes:
    """Authenticate selected answer CAS bytes, not ownership of captured output inodes."""
    relative = require_string(reference.get("path"), "retained answer path")
    validate_artifact_path(relative, "retained answer path", 16, 512)
    digest = require_sha256(
        reference.get("sha256"), "retained answer digest", error_code="BENCH_FILE_IDENTITY"
    )
    require(
        relative == "objects/sha256/" + digest[:2] + "/" + digest,
        "retained answer path is not its content address",
    )
    count = require_string(reference.get("byte_count"), "retained answer byte count")
    require(count.isascii() and count.isdecimal(), "invalid retained answer byte count")
    require(str(int(count)) == count, "retained answer byte count is not canonical")
    require(0 < int(count) <= MAXIMUM_CAPTURE_BYTES, "retained answer byte bound differs")
    path = root / relative
    require(not path.is_symlink(), "retained answer is a symlink")
    require(path.resolve().is_relative_to(root.resolve()), "retained answer path escapes owner")
    require(path.is_file(), "retained answer is not a regular file")
    require(path.stat().st_size == int(count), "retained byte count differs")
    # Repository CAS copies may share an inode. The existing bounded canonical reader
    # authenticates their exact bytes; captured candidate descriptors remain singly linked.
    try:
        return read_authenticated_file(path, int(count), digest)
    except OSError as error:
        raise ValueError("retained answer bytes differ") from error


def authenticate_judge(source_root: Path) -> None:
    """Bind the actual imported judge; its own current readers own numerical policy."""
    imported = Path(native_graph_comparison.__file__).resolve()
    expected = source_root / "canonical-reference/src/kamerton_canonical/diagnostics"
    require(imported.parent == expected.resolve(), "canonical judge source root differs")


@dataclasses.dataclass(frozen=True, slots=True)
class GraphRoleSelection:
    """Selected engine identity and its mechanical stored-role naming convention."""

    engine_id: str
    forward_name: Callable[[str], str]


def native_forward_name(name: str) -> str:
    """Mechanical declared-store join; neither evaluation nor extra rounding."""
    if name in ("prediction", "logits"):
        return "output"
    if name == "final_normalization":
        return "final_normalization.normalized"
    if name.endswith(".next_residual_stream"):
        return name.removesuffix(".next_residual_stream") + ".residual_stream"
    if name.endswith(".normalized"):
        return name.removesuffix(".normalized") + ".normalization.normalized"
    return name


def select_forward(
    expected: tuple[TensorRecord, ...],
    actual: tuple[TensorRecord, ...],
    *,
    forward_name: Callable[[str], str],
) -> tuple[TensorRecord, ...]:
    by_name = {item.name: item for item in actual}
    require(len(by_name) == len(actual), "native forward repeats a stored role")
    names = tuple(forward_name(item.name) for item in expected)
    require(len(names) == len(set(names)), "forward role join is ambiguous")
    require(set(names) <= by_name.keys(), "native forward omits a mandatory role")
    return tuple(
        TensorRecord(
            name=answer.name,
            dtype=by_name[name].dtype,
            shape=by_name[name].shape,
            payload=by_name[name].payload,
        )
        for answer, name in zip(expected, names, strict=True)
    )


def case_members(fixture_root: Path, selected_manifest: JsonObject) -> dict[str, JsonObject]:
    """Decode the externally selected authority, never an observed answer key."""
    payload = retained_answer(fixture_root, selected_manifest)
    manifest = decode_case_manifest(
        payload, expected_byte_count=len(payload), expected_sha256=sha256_bytes(payload)
    )
    members = {item.role: dataclasses.asdict(item) for item in manifest.artifacts}
    require(len(members) == len(manifest.artifacts), "case repeats artifact authority")
    return members


def selected_case(
    source_root: Path, fixture_root: Path, selected_manifest: JsonObject
) -> tuple[CaseManifest, dict[str, JsonObject]]:
    """Authenticate one external case selection for either canonical comparison path."""
    authenticate_judge(source_root)
    payload = retained_answer(fixture_root, selected_manifest)
    manifest = decode_case_manifest(
        payload, expected_byte_count=len(payload), expected_sha256=sha256_bytes(payload)
    )
    return manifest, case_members(fixture_root, selected_manifest)


def require_capture_selection(
    index: JsonObject,
    runs: tuple[dict[str, bytes], ...],
    *,
    selected_manifest: JsonObject,
    selected_phase: str,
    engine_id: str,
) -> None:
    """The same external case/phase/engine and repeat requirement for both captures."""
    require(len(runs) == REQUIRED_RUN_COUNT, "two actual own-route runs are required")
    require(
        require_object(index["execution"], "captured execution").get("engine_id") == engine_id,
        "judge engine differs",
    )
    require(runs[0] == runs[1], "actual own-route bytes are not repeatable")
    require(index["case_manifest"] == selected_manifest, "selected case manifest differs")
    require(index.get("phase_id") == selected_phase, "selected phase differs")


def judge_graph_phase(
    source_root: Path,
    fixture_root: Path,
    selected_manifest: JsonObject,
    phase: Literal["forward", "backward"],
    observed: tuple[TensorRecord, ...],
) -> tuple[native_graph_comparison.NativeGraphRoleJudgment, ...]:
    """The same canonical phase join used by capture and planted role controls."""
    manifest, members = selected_case(source_root, fixture_root, selected_manifest)
    own = members["phase01_" + phase + "_tolerance"]
    asset_payload = retained_answer(fixture_root, own)
    asset = decode_tolerance_asset(
        asset_payload,
        expected_byte_count=len(asset_payload),
        expected_sha256=require_string(own["sha256"], "tolerance digest"),
    )
    golden = records(retained_answer(fixture_root, members["phase01_expected_" + phase]))
    return native_graph_comparison.compare_native_graph_roles(
        asset=asset,
        canonical_records=golden,
        observed_records=observed,
        comparison_ids={item.name: phase_comparison_id(item.name, phase=phase) for item in golden},
        scope=CalibratedToleranceScope(
            source_root=source_root,
            calibration_data_directory=answer_directory(
                source_root, "docs/evidence/goldens/tolerance-calibration"
            ),
            case_id=manifest.case_id,
            roster_id=manifest.roster_id,
            case_manifest_sha256=require_string(selected_manifest["sha256"], "case digest"),
            phase_id="phase01",
            numeric_mode=manifest.numeric_mode,
            manifest_payload=retained_answer(fixture_root, selected_manifest),
        ),
        # Canonical libm is not evidence for any engine's device elementary math.
        route_bindings=(),
        envelope_catalog=canonical_elementary_envelope_catalog(),
    )


def compare_graph_capture(
    capture: GraphCapture,
    *,
    source_root: Path,
    fixture_root: Path,
    selected_manifest: JsonObject,
    role_selection: GraphRoleSelection,
) -> JsonObject:
    """The caller selects the authenticated case; observed bytes cannot select truth."""
    require_capture_selection(
        capture.index,
        capture.runs,
        selected_manifest=selected_manifest,
        selected_phase="phase01",
        engine_id=role_selection.engine_id,
    )
    manifest, members = selected_case(source_root, fixture_root, selected_manifest)
    execution = require_object(capture.index["execution"], "native graph execution")
    require(manifest.numeric_mode == execution["compute_dtype"], "case numeric mode differs")
    phases: list[JsonValue] = []
    selected_phases: tuple[Literal["forward", "backward"], ...] = ("forward", "backward")
    for phase in selected_phases:
        own = members["phase01_" + phase + "_tolerance"]
        golden = records(retained_answer(fixture_root, members["phase01_expected_" + phase]))
        judgments: list[JsonValue] = []
        for run in capture.runs:
            actual = (
                select_forward(
                    golden,
                    records(run["activation_cache"]),
                    forward_name=role_selection.forward_name,
                )
                if phase == "forward"
                else records(run["backward"]) + records(run["gradients"])
            )
            judgment = judge_graph_phase(
                source_root, fixture_root, selected_manifest, phase, actual
            )
            judgments.append([dataclasses.asdict(item) for item in judgment])
        phases.append({"phase": phase, "owning_asset_sha256": own["sha256"], "runs": judgments})
    return {
        "engine_id": role_selection.engine_id,
        "capture_sha256": capture.index_sha256,
        "case_manifest_sha256": selected_manifest["sha256"],
        "own_route_repeat": True,
        "qualification_complete": False,
        "scope": "authenticated_scenario_persisted_roles_only",
        "missing_evidence": [
            "full_acceptance",
            "ready_copy",
            "landing_record",
        ],
        "unassessed_scopes": [
            "standalone_elementary_routes",
            "other_SCEN_scenarios",
            "multi_step_training",
            "residency",
            "timing",
        ],
        "phases": phases,
    }


def selected_case_manifest(
    fixture_root: Path, roster_id: str, numeric_mode: str, *, source_root: Path | None = None
) -> tuple[JsonObject, CaseManifest]:
    """Resolve the intended case from the authenticated current suite, never observations."""
    if source_root is None:
        source_root = Path(native_graph_comparison.__file__).resolve().parents[4]
    status = parse_json_bytes(
        read_regular_file(source_root / "spec/canonical-reference-status.json"), "current status"
    )
    require(
        status["schema"] == "kamerton.canonical-reference-status/v1"
        and status["component_id"] == "canonical_reference"
        and status["golden_status"] == "v1",
        "current status does not select the provisional canonical suite",
    )
    suite_reference = require_object(status["suite_manifest"], "current suite")
    path = require_string(suite_reference["path"], "suite path")
    prefix = "docs/evidence/goldens/v1/"
    require(path.startswith(prefix), "current suite is outside the selected fixture collection")
    count = require_integer(suite_reference["byte_count"], 1, MAXIMUM_CAPTURE_BYTES, "suite count")
    suite_reference = {
        **suite_reference,
        "path": path.removeprefix(prefix),
        "byte_count": str(count),
    }
    suite = decode_suite_manifest(
        retained_answer(fixture_root, suite_reference),
        expected_byte_count=count,
        expected_sha256=require_string(suite_reference["sha256"], "suite SHA"),
    )
    cases = [
        case
        for case in suite.cases
        if (case.roster_id, case.numeric_mode) == (roster_id, numeric_mode)
    ]
    require(len(cases) == 1, "current suite must select exactly one requested case")
    selected = cases[0].manifest
    reference: JsonObject = {
        "path": selected.path,
        "byte_count": selected.byte_count,
        "sha256": selected.sha256,
    }
    manifest = decode_case_manifest(
        retained_answer(fixture_root, reference),
        expected_byte_count=int(selected.byte_count),
        expected_sha256=selected.sha256,
    )
    require(
        (manifest.roster_id, manifest.numeric_mode) == (roster_id, numeric_mode),
        "current suite selected a different case identity",
    )
    return reference, manifest


def selected_case1b_manifest(fixture_root: Path, *, source_root: Path | None = None) -> JsonObject:
    """Retain the exact authored BF16 case1b identity beside the shared current locator."""
    reference, manifest = selected_case_manifest(
        fixture_root, "1b", "bf16", source_root=source_root
    )
    require(
        manifest.case_id == "case1_benign_graph_v1",
        "current suite selected a different case1b identity",
    )
    return reference


def graph_role_cases(source_root: Path) -> tuple[tuple[str, str], ...]:
    """The retained expected pack, not a candidate-selected inventory, owns test cases."""
    authenticate_judge(source_root)
    fixture_root = answer_directory(source_root, "docs/evidence/goldens/v1")
    members = case_members(
        fixture_root, selected_case1b_manifest(fixture_root, source_root=source_root)
    )
    return tuple(
        (phase, record.name)
        for phase in ("forward", "backward")
        for record in records(retained_answer(fixture_root, members["phase01_expected_" + phase]))
    )


def judge_graph_stores(
    source_root: Path,
    evidence_root: Path,
    forward: tuple[TensorRecord, ...],
    backward: tuple[TensorRecord, ...],
    *,
    forward_name: Callable[[str], str],
) -> dict[
    Literal["forward", "backward"], tuple[native_graph_comparison.NativeGraphRoleJudgment, ...]
]:
    """Reuse the existing phase judge after engines finish producing their own stores."""
    fixture_root = answer_directory(source_root, "docs/evidence/goldens/v1")
    selected = selected_case1b_manifest(fixture_root, source_root=source_root)
    members = case_members(fixture_root, selected)
    expected = records(retained_answer(fixture_root, members["phase01_expected_forward"]))
    observed = select_forward(expected, forward, forward_name=forward_name)
    phase_records: tuple[tuple[Literal["forward", "backward"], tuple[TensorRecord, ...]], ...] = (
        ("forward", observed),
        ("backward", backward),
    )
    judgments = {
        phase: judge_graph_phase(source_root, fixture_root, selected, phase, actual)
        for phase, actual in phase_records
    }
    retain_file(
        evidence_root,
        "judgments.json",
        canonical_json_bytes(
            {
                phase: [dataclasses.asdict(item) for item in rows]
                for phase, rows in judgments.items()
            }
        ),
    )
    return judgments


def selected_sources(
    source_root: Path, fixture_root: Path, selected_manifest: JsonObject, execution: JsonObject
) -> tuple[JsonObject, dict[str, bytes]]:
    """Bind the approved case before launch; never select truth from observations."""
    authenticate_judge(source_root)
    require(
        selected_manifest.get("sha256")
        == selected_case1b_manifest(fixture_root, source_root=source_root)["sha256"],
        "only approved case1b may execute",
    )
    # The immutable suite selects both the case's byte identity and its roster/mode.
    members = case_members(fixture_root, selected_manifest)
    configuration = parse_json_bytes(
        retained_answer(fixture_root, members["configuration"]), "SCEN config"
    )
    require(execution.get("compute_dtype") == "bf16", "case1b compute dtype differs")
    # Only backend selection changes. Model, workload and optimizer bytes are not fitted.
    configuration["execution_configuration"] = execution
    sources = {
        name: retained_answer(fixture_root, members[role])
        for name, role in (
            ("parameters", "initial_parameters"),
            # Ordinary PROTOCOL sources are binary32; the real device route
            # performs its required BF16 graph-entry store. Do not decode a
            # canonical BF16 answer into a fabricated binary32 input here.
            ("input", "logical_input"),
            ("target", "effective_target"),
        )
    }
    return configuration, sources
