"""Real retained source authentication controls, not numerical agreement claims."""

import hashlib
from pathlib import Path
from unittest.mock import patch

import pytest
from kamerton_canonical.runner.current_answers.placement import answer_directory
from native_graph_qualification_comparison import (
    retained_answer,
    selected_case,
    selected_case1b_manifest,
    selected_sources,
)

from engine.calibrated_graph_qualification_support import prepared_sources
from kamerton_jax.engine.parameters.graph_parameters import authenticate_graph_parameters
from kamerton_jax.runner._ordinary_admission import ORDINARY_BUDGET

SOURCE_ROOT = Path(__file__).resolve().parents[5]


def test_should_authenticate_real_sources_when_private_inputs_are_prepared() -> None:
    # Given: the retained BF16 case on the single jax_grad route.
    with patch("engine.calibrated_graph_qualification_support.require_rocm_anchor") as device:
        # When: only host preparation authenticates original parameter/input/target bytes.
        configuration, sources = prepared_sources(SOURCE_ROOT)
        fixture = answer_directory(SOURCE_ROOT, "docs/evidence/goldens/v1")
        manifest = selected_case1b_manifest(fixture, source_root=SOURCE_ROOT)
        case, _members = selected_case(SOURCE_ROOT, fixture, manifest)
        artifact = authenticate_graph_parameters(
            configuration,
            sources["parameters"],
            hashlib.sha256(sources["parameters"]).hexdigest(),
            ORDINARY_BUDGET,
        )
    # Then: no device or initializer is used, and generation is real captured content.
    device.assert_not_called()
    assert (case.case_id, case.roster_id, case.numeric_mode) == (
        "case1_benign_graph_v1",
        "1b",
        "bf16",
    )
    assert artifact.parameter_generation_id == artifact.parameter_fingerprint
    assert configuration.execution_configuration.compute_dtype == "bf16"
    assert configuration.model_configuration.intermediate_width == 170


def test_should_refuse_changed_identity_when_retained_case_is_selected() -> None:
    # Given: the genuine approved manifest with a deliberately crossed byte count.
    fixture = answer_directory(SOURCE_ROOT, "docs/evidence/goldens/v1")
    manifest = selected_case1b_manifest(fixture, source_root=SOURCE_ROOT)
    original = retained_answer(fixture, manifest)
    manifest["byte_count"] = "1"
    # When: the existing retained reader authenticates the selected case.
    with pytest.raises(ValueError, match="retained byte count differs"):
        selected_sources(SOURCE_ROOT, fixture, manifest, {"compute_dtype": "bf16"})
    # Then: no engine output or numerical verdict can be constructed from it.
    assert (fixture / str(manifest["path"])).read_bytes() == original
