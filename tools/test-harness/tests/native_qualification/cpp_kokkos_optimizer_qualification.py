"""Checking-only cpp_kokkos custody into the ONE canonical stored optimizer adapter.

No evaluator, envelope admission or public capability is provided here.
Missing calibrated controls/own elementary routes remain NoEvidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import cast

from kamerton_benchmark.jsonio import JsonObject, require_object, require_string, sha256_bytes
from kamerton_canonical.diagnostics.tolerance_calibration import CalibratedToleranceScope
from kamerton_canonical.runner.current_answers.placement import answer_directory
from kamerton_canonical.runner.optimizer_composition.optimizer_stored_comparison import (
    APPLY_PHASES,
    OPTIMIZER_MEMBERS,
    compare_stored_optimizer_case,
    stored_optimizer_members,
)
from native_graph_qualification_comparison import (
    case_members,
    require_capture_selection,
    selected_case,
)
from native_graph_qualification_transport import (
    ProducerBinding,
    load_capture_index,
    load_capture_runs,
    require,
    retained,
)

from native_qualification.cpp_kokkos_qualification_process import (
    authenticate_kokkos_registration,
    authenticate_kokkos_route,
)


@dataclass(frozen=True, slots=True)
class OptimizerCapture:
    index: JsonObject
    runs: tuple[dict[str, bytes], ...]
    index_sha256: str


@dataclass(frozen=True, slots=True)
class OptimizerComparisonSelection:
    """Reference/phase selected by the caller, never by an observed descriptor."""

    source_root: Path
    fixture_root: Path
    manifest: JsonObject
    phase: str


def load_kokkos_optimizer_capture(
    directory: Path,
    *,
    expected_index_sha256: str,
    expected_binding: ProducerBinding,
    expected_execution: JsonObject,
) -> OptimizerCapture:
    """Reuse neutral member custody, retaining exactly four original stores."""
    require(
        expected_binding.runtime_identity is None
        and expected_binding.executable_sha256 is not None,
        "native optimizer build binding is absent",
    )
    index = load_capture_index(
        directory,
        expected_index_sha256=expected_index_sha256,
        expected_binding=expected_binding,
        expected_execution=expected_execution,
    )
    authenticate_kokkos_registration(require_object(index["producer"], "producer"))
    authenticate_kokkos_route(expected_execution)
    runs = load_capture_runs(
        directory,
        index,
        kind="optimizer",
        phases=set(APPLY_PHASES),
        members=frozenset(OPTIMIZER_MEMBERS),
    )
    return OptimizerCapture(index, runs, expected_index_sha256)


def golden_optimizer_members(selection: OptimizerComparisonSelection) -> dict[str, bytes]:
    """Mechanical four-role join; never decode or rewrite the selected bytes."""
    members = case_members(selection.fixture_root, selection.manifest)
    return stored_optimizer_members(
        selection.phase, lambda role: retained(selection.fixture_root, members[role])
    )


def judge_optimizer_apply(
    selection: OptimizerComparisonSelection, observed: dict[str, bytes]
) -> JsonObject:
    """Preserve the canonical verdict and its actual NoEvidence/failure details."""
    manifest, members = selected_case(
        selection.source_root, selection.fixture_root, selection.manifest
    )
    result = cast(
        JsonObject,
        compare_stored_optimizer_case(
            read_artifact=lambda role: retained(selection.fixture_root, members[role]),
            observed=observed,
            scope=CalibratedToleranceScope(
                source_root=selection.source_root,
                calibration_data_directory=answer_directory(
                    selection.source_root, "docs/evidence/goldens/tolerance-calibration"
                ),
                case_id=manifest.case_id,
                roster_id=manifest.roster_id,
                case_manifest_sha256=require_string(selection.manifest["sha256"], "case digest"),
                phase_id=selection.phase,
                numeric_mode=manifest.numeric_mode,
                manifest_payload=retained(selection.fixture_root, selection.manifest),
            ),
        ),
    )
    # Preserve the existing C++ record spelling; all decisions belong to the shared judge.
    result["case_manifest_sha256"] = result.pop("manifest_sha256")
    result["observed_sha256"] = {name: sha256_bytes(payload) for name, payload in observed.items()}
    return result


def compare_optimizer_capture(
    capture: OptimizerCapture, selection: OptimizerComparisonSelection
) -> JsonObject:
    """Judge two repeatable observations without upgrading repeat into numerical PASS."""
    require_capture_selection(
        capture.index,
        capture.runs,
        selected_manifest=selection.manifest,
        selected_phase=selection.phase,
        engine_id="cpp_kokkos",
    )
    manifest, _ = selected_case(selection.source_root, selection.fixture_root, selection.manifest)
    execution = require_object(capture.index["execution"], "optimizer execution")
    require(manifest.numeric_mode == execution["compute_dtype"], "case numeric mode differs")
    return {
        "engine_id": "cpp_kokkos",
        "capture_sha256": capture.index_sha256,
        "case_manifest_sha256": selection.manifest["sha256"],
        "phase": selection.phase,
        "own_route_repeat": True,
        "qualification_complete": False,
        "scope": "authenticated_optimizer_apply_roles_only",
        "runs": [judge_optimizer_apply(selection, run) for run in capture.runs],
    }
