"""Shared synthetic host custody controls; never GPU or optimizer qualification evidence."""

from __future__ import annotations

from pathlib import Path

from kamerton_benchmark.jsonio import (
    JsonObject,
    JsonValue,
    canonical_json_bytes,
)
from kamerton_canonical.diagnostics import native_graph_comparison
from native_graph_qualification_comparison import selected_case_manifest
from native_graph_qualification_transport import (
    OBSERVATION_SCOPE,
    ProducerBinding,
    retain_file,
)

from native_qualification.cpp_kokkos_optimizer_qualification import (
    OptimizerCapture,
    OptimizerComparisonSelection,
    golden_optimizer_members,
    load_kokkos_optimizer_capture,
)
from native_qualification.test_cpp_hip_qualification_process import COMMIT, KOKKOS_EXECUTION, TREE

SOURCE_ROOT = Path(native_graph_comparison.__file__).resolve().parents[4]


def host_selection(
    root: Path, mode: str = "bf16", variant: str = "adamw32", phase: str = "apply01"
) -> OptimizerComparisonSelection:
    roster, expected_variant = {
        "adamw32": ("2a", "adamw32_mse_biasless"),
        "hybrid": ("3", "hybrid_cross_entropy_output_bias"),
    }[variant]
    reference, manifest = selected_case_manifest(root, roster, mode, source_root=SOURCE_ROOT)
    assert manifest.variant_id == expected_variant
    return OptimizerComparisonSelection(
        SOURCE_ROOT,
        root,
        reference,
        phase,
    )


def host_members(selection: OptimizerComparisonSelection) -> dict[str, bytes]:
    """Canonical expected stores are deliberately host transport controls only."""
    return golden_optimizer_members(selection)


def host_index(directory: Path, selection: OptimizerComparisonSelection) -> JsonObject:
    """The synthetic producer is a host custody control, not a physical receipt."""
    members = host_members(selection)
    runs: list[JsonValue] = [
        {
            name: retain_file(directory, f"run{ordinal}/{name}", payload)
            for name, payload in members.items()
        }
        for ordinal in (1, 2)
    ]
    return {
        "capture_kind": "optimizer",
        "case_manifest": selection.manifest,
        "phase_id": selection.phase,
        "execution": KOKKOS_EXECUTION.copy(),
        "observation_scope": OBSERVATION_SCOPE,
        "producer": {
            "implementation": {
                "engine_id": "cpp_kokkos",
                "family_id": "cpp_kokkos",
                "projection_id": "cpp",
                "registered": True,
            },
            "source": {"commit": COMMIT, "tree": TREE},
            "build_artifacts": {"files": [{"path": "host-control", "sha256": "3" * 64}]},
        },
        "runs": runs,
    }


def load_host_index(directory: Path, document: JsonObject) -> OptimizerCapture:
    reference = retain_file(directory, "capture.json", canonical_json_bytes(document))
    return load_kokkos_optimizer_capture(
        directory,
        expected_index_sha256=str(reference["sha256"]),
        expected_binding=ProducerBinding(COMMIT, TREE, "3" * 64),
        expected_execution=KOKKOS_EXECUTION,
    )
