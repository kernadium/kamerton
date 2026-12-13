"""Check which blocks each scenario compares, without generating golden fixtures."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Literal, cast

import pytest

from kamerton_canonical.engine import parameter_specs
from kamerton_canonical.engine.training import BackwardRequest, backward
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.artifacts.phase_artifacts import (
    ScenVariantId,
    backward_phase_records,
    forward_phase_records,
    scen_backward_comparison_sites,
    scen_forward_comparison_sites,
)
from kamerton_canonical.runner.scenarios.scenario_generation import scenario_definition
from tests.protocol.test_phase_artifacts import (
    _CONFIGURATION_SHA256,
    _configuration,
    _forward_result,
    _parameters,
    _target,
    _workload,
)

_ROOT = Path(__file__).resolve().parents[3]
_ROSTER = ("1a", "1b", "1-adv", "2a", "2b", "3")
_THREE_BLOCK_FORWARD = (
    "blocks.00000000.next_residual_stream",
    "blocks.00000001.next_residual_stream",
    "blocks.00000002.next_residual_stream",
    "prediction",
)


@pytest.mark.parametrize("roster_id", _ROSTER, ids=("1a", "1b", "1-adv", "2a", "2b", "3"))
def test_should_match_exact_approved_roster_when_variant_phase_sites_are_selected(
    roster_id: str,
) -> None:
    # Given: the comparison sites declared by SCEN-001 for this scenario.
    decision = json.loads((_ROOT / "spec/decisions/SCEN-001.json").read_bytes())["normative_value"]
    definition = scenario_definition(roster_id)
    declared = decision["comparison_site_manifest"][definition.variant_id]
    forward_key = (
        "canonical_forward_v1_each_apply"
        if roster_id in ("2a", "2b", "3")
        else "canonical_forward_v1"
    )
    # When: no fixtures are materialized, only the closed comparison-role maps are selected.
    forward = scen_forward_comparison_sites(
        definition.graph_configuration,
        definition.workload_configuration,
        cast(ScenVariantId, definition.variant_id),
    )
    backward_sites = scen_backward_comparison_sites(
        definition.graph_configuration,
        definition.workload_configuration,
        cast(ScenVariantId, definition.variant_id),
    )
    # Then: all forward roles and every gradient match the actual approved per-variant structure.
    assert forward == tuple(declared[forward_key])
    assert backward_sites == (
        "loss",
        "input_gradient",
        *(spec.name for spec in parameter_specs(definition.graph_configuration)),
    )


@pytest.mark.parametrize("mode", ("bf16", "fp32"), ids=("bf16", "fp32"))
def test_should_emit_first_middle_last_roles_when_tiny_three_block_phases_are_mapped(
    mode: Literal["bf16", "fp32"],
) -> None:
    # Given: a tiny authored three-block graph using the one approved 2a variant.
    configuration = _configuration(output_bias=False, block_count=3)
    workload = _workload("mean_squared_error")
    variant: ScenVariantId = "adamw32_mse_biasless"
    result = _forward_result(configuration, workload, mode)
    # When: real traced forward/backward results are mapped in memory without any suite writer.
    forward_sites = scen_forward_comparison_sites(configuration, workload, variant)
    forward_records = forward_phase_records(
        configuration, workload, result, variant_id=variant, comparison_sites=forward_sites
    )
    gradients = backward(
        configuration,
        workload,
        _parameters(configuration),
        result,
        BackwardRequest(_target(workload), _CONFIGURATION_SHA256),
    )
    backward_sites = scen_backward_comparison_sites(configuration, workload, variant)
    backward_records = backward_phase_records(
        configuration, workload, gradients, variant_id=variant, comparison_sites=backward_sites
    )
    # Then: no interior/last residual or parameter gradient is omitted, reordered or aliased.
    assert forward_sites == _THREE_BLOCK_FORWARD
    assert tuple(record.name for record in forward_records.stored) == _THREE_BLOCK_FORWARD
    assert tuple(record.name for record in forward_records.pre_round_companions) == forward_sites
    assert tuple(record.name for record in backward_records.stored) == backward_sites
    assert tuple(record.name for record in backward_records.pre_round_companions) == backward_sites
    assert "blocks.00000001.gate_projection.weight" in backward_sites
    assert "blocks.00000002.down_projection.weight" in backward_sites


@pytest.mark.parametrize(
    "roster_id,count",
    (
        pytest.param("2a", 2, id="2a-missing-interior"),
        pytest.param("2a", 4, id="2a-extra-block"),
        pytest.param("1a", 3, id="benign-not-expanded"),
        pytest.param("1-adv", 3, id="adversarial-not-expanded"),
        pytest.param("2b", 3, id="paired-adamw-not-expanded"),
        pytest.param("3", 3, id="hybrid-not-expanded"),
    ),
)
def test_should_refuse_unapproved_depth_when_loss_and_bias_still_match_the_variant(
    roster_id: str,
    count: int,
) -> None:
    # Given: an actual variant with matching loss/bias but a non-approved residual-block count.
    definition = scenario_definition(roster_id)
    configuration = replace(definition.graph_configuration, block_count=count)
    variant = cast(ScenVariantId, definition.variant_id)
    # When: either phase requests its comparison-role manifest.
    # Then: the mapper remains finite and refuses instead of accepting arbitrary model depths.
    with pytest.raises(CanonicalReferenceError, match="comparison manifests require"):
        scen_forward_comparison_sites(configuration, definition.workload_configuration, variant)
    with pytest.raises(CanonicalReferenceError, match="comparison manifests require"):
        scen_backward_comparison_sites(configuration, definition.workload_configuration, variant)
