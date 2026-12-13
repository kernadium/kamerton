"""Describe retained observable graph and optimizer fixtures without executing them."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Literal

from ...diagnostics.tolerance_asset_codec import decode_tolerance_asset
from ...diagnostics.tolerance_comparison_identity import phase_comparison_id
from ...errors import CanonicalReferenceError
from ...optimizer.tolerance.tolerance_asset_codec import decode_optimizer_tolerance_asset
from ...optimizer.tolerance.tolerance_types import OptimizerTensorTolerance
from ...tensorpack import TensorPackResourceBudget, decode_tensorpack
from ..protocol.artifact_identity import ArtifactReference, CaseManifest, SuiteManifest
from ..suite.suite_artifact_writer import PROTOCOL_CONTRACT, SuiteObjectWriter
from ..suite.suite_records import decode_case_manifest
from .selftest_common_material import add_selftest_json, authenticated_fixture_bytes


def _retained(root: Path, reference: ArtifactReference) -> bytes:
    return authenticated_fixture_bytes(
        root, reference.path, int(reference.byte_count), reference.sha256
    )


def _pack_identity(reference: ArtifactReference) -> dict[str, str]:
    return {
        "contract_id": reference.contract_id,
        "media_type": reference.media_type,
        "byte_count": reference.byte_count,
        "sha256": reference.sha256,
    }


def _comparison(
    comparison_id: str,
    expected: ArtifactReference,
    tolerance: ArtifactReference,
    tolerance_decision_id: str,
) -> dict[str, object]:
    if tolerance_decision_id != "TOL-001":
        raise CanonicalReferenceError("selftest tolerance asset must bind its generation TOL-001")
    return {
        "comparison_id": comparison_id,
        "expected_pack_identity": _pack_identity(expected),
        "tolerance_asset_identity": {
            "contract_id": tolerance.contract_id,
            "byte_count": tolerance.byte_count,
            "sha256": tolerance.sha256,
        },
        "tolerance_decision": {"decision_id": tolerance_decision_id},
    }


def _graph_phase(
    root: Path,
    case: CaseManifest,
    phase: Literal["forward", "backward"],
) -> list[dict[str, object]]:
    artifacts = {artifact.role: artifact for artifact in case.artifacts}
    expected = artifacts[f"phase01_expected_{phase}"]
    tolerance = artifacts[f"phase01_{phase}_tolerance"]
    records = decode_tensorpack(
        _retained(root, expected),
        expected_sha256=expected.sha256,
        resource_budget=TensorPackResourceBudget(
            maximum_file_byte_count=int(expected.byte_count),
            maximum_tensor_count=len(case.comparison_sites),
            maximum_total_payload_byte_count=int(expected.byte_count),
        ),
    )
    required = {phase_comparison_id(record.name, phase=phase) for record in records}
    asset = decode_tolerance_asset(
        _retained(root, tolerance),
        expected_byte_count=int(tolerance.byte_count),
        expected_sha256=tolerance.sha256,
    )
    selected = [row for row in asset.comparisons if row.comparison_id in required]
    if len(selected) != len(records):
        raise CanonicalReferenceError("selftest graph fixture omits an observable tolerance site")
    return [
        {
            "phase": asset.phase,
            **_comparison(
                row.comparison_id,
                expected,
                tolerance,
                asset.tolerance_decision_id,
            ),
        }
        for row in selected
    ]


def _optimizer_step(
    root: Path,
    artifacts: dict[str, ArtifactReference],
    step: int,
) -> dict[str, object]:
    prefix = f"apply{step:02d}"
    tolerance = artifacts[f"{prefix}_optimizer_tolerance"]
    asset = decode_optimizer_tolerance_asset(
        _retained(root, tolerance),
        expected_byte_count=int(tolerance.byte_count),
        expected_sha256=tolerance.sha256,
    )
    parameters = artifacts[f"{prefix}_next_parameters"]
    state = artifacts[f"{prefix}_next_optimizer_state_tensorpack"]
    groups: tuple[tuple[str, tuple[OptimizerTensorTolerance, ...], ArtifactReference], ...] = (
        ("master_parameters", asset.master_parameters, parameters),
        ("first_moments", asset.first_moments, state),
        ("second_moments", asset.second_moments, state),
        ("first_beta_product", (asset.first_beta_product,), state),
        ("second_beta_product", (asset.second_beta_product,), state),
    )
    # The existing optimizer schema has no graph phase. Preserve its five groups
    # and exact update count rather than inventing a graph-shaped tolerance row.
    return {
        "apply_index": str(step),
        "asset_version": asset.asset_version,
        "groups": [
            {
                "group": name,
                "comparisons": [
                    _comparison(
                        row.comparison_id,
                        expected,
                        tolerance,
                        asset.tolerance_decision_id,
                    )
                    for row in rows
                ],
            }
            for name, rows, expected in groups
        ],
        "exact_update_count": str(asset.exact_update_count),
        "expected_state": {
            role: asdict(artifacts[f"{prefix}_next_{role}"])
            for role in (
                "parameters",
                "optimizer_state",
                "optimizer_state_tensorpack",
                "neuron_reset_ledger",
            )
        },
    }


def _case(root: Path, reference: ArtifactReference) -> CaseManifest:
    return decode_case_manifest(
        _retained(root, reference),
        expected_byte_count=int(reference.byte_count),
        expected_sha256=reference.sha256,
    )


def _template(
    writer: SuiteObjectWriter,
    fixture_id: str,
    mode: str,
    cases: tuple[ArtifactReference, ...],
    comparison: dict[str, object],
) -> dict[str, object]:
    source = add_selftest_json(
        writer,
        f"{fixture_id}.{mode}",
        {
            "contract_id": PROTOCOL_CONTRACT,
            "fixture_id": fixture_id,
            "numeric_mode": mode,
            "source_case_manifests": [asdict(case) for case in cases],
        },
        tuple(case.sha256 for case in cases),
    )
    return {
        "numeric_mode": mode,
        "row": {
            "fixture_id": fixture_id,
            "purpose": fixture_id,
            "contract_id": PROTOCOL_CONTRACT,
            "input_sha256": source.sha256,
            "comparison": {"kind": "numerical", **comparison},
        },
    }


def route_templates(
    writer: SuiteObjectWriter,
    golden_root: Path,
    suite: SuiteManifest,
) -> list[dict[str, object]]:
    """Retain four engine-neutral templates; each engine supplies its admitted complete routes."""

    cases = {(case.roster_id, case.numeric_mode): case.manifest for case in suite.cases}
    graph_templates: list[dict[str, object]] = []
    optimizer_templates: list[dict[str, object]] = []
    for mode in ("bf16", "fp32"):
        graph_reference = cases[("1a", mode)]
        graph_case = _case(golden_root, graph_reference)
        graph_templates.append(
            _template(
                writer,
                "graph_case1a_forward_backward",
                mode,
                (graph_reference,),
                {
                    "comparisons": [
                        *_graph_phase(golden_root, graph_case, "forward"),
                        *_graph_phase(golden_root, graph_case, "backward"),
                    ]
                },
            )
        )
        variants: list[dict[str, object]] = []
        references: list[ArtifactReference] = []
        for roster_id, variant in (("2a", "adamw32"), ("3", "hybrid_blockwise_adamw8bit")):
            reference = cases[(roster_id, mode)]
            case = _case(golden_root, reference)
            artifacts = {artifact.role: artifact for artifact in case.artifacts}
            variants.append(
                {
                    "optimizer_variant": variant,
                    "source_case_manifest": asdict(reference),
                    "steps": [
                        _optimizer_step(golden_root, artifacts, step) for step in range(1, 5)
                    ],
                }
            )
            references.append(reference)
        optimizer_templates.append(
            _template(
                writer,
                "optimizer_apply_kat",
                mode,
                tuple(references),
                {"variants": variants},
            )
        )
    return [*graph_templates, *optimizer_templates]


__all__ = ["route_templates"]
