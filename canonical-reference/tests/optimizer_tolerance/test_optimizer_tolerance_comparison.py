from collections.abc import Mapping
from dataclasses import replace
from types import MappingProxyType

import numpy as np
import pytest
from numpy.typing import NDArray

from kamerton_canonical.configuration import (
    ModelConfiguration,
    OptimizerConfiguration,
    OptimizerVariant,
)
from kamerton_canonical.diagnostics.elementary_envelope import (
    ELEMENTARY_ENVELOPE_CATALOG_SERIES_ID,
    ELEMENTARY_ROUTE_REASON_ID,
    ElementaryRouteEnvelopeRequirement,
    canonical_elementary_envelope_catalog,
    derive_elementary_ulp_coefficient,
)
from kamerton_canonical.diagnostics.tolerance_comparison import (
    ComparisonNoEvidence,
    ToleranceComparisonResult,
    ToleranceComparisonVerdict,
)
from kamerton_canonical.diagnostics.tolerance_resolution import (
    ElementaryRouteBinding,
    resolve_effective_absolute_bounds,
)
from kamerton_canonical.engine import (
    GradientRegistry,
    parameter_fingerprint,
    parameter_specs,
)
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.cohorts import ALL_COHORTS_ACTIVE
from kamerton_canonical.optimizer.state_persistence.codec import BlockwiseMomentEncoding
from kamerton_canonical.optimizer.state_persistence.storage import HybridBlockwiseAdamW8bitPayload
from kamerton_canonical.optimizer.tolerance.tolerance import (
    OptimizerApplyToleranceAsset,
    OptimizerTensorTolerance,
)
from kamerton_canonical.optimizer.update.core import OptimizerStepRequest, OptimizerStepResult
from kamerton_canonical.optimizer.update.transaction_generation import OptimizerOnlyContext
from kamerton_canonical.runner.optimizer_composition.optimizer_composition import (
    apply_step,
    compare_optimizer_apply,
    create_state,
    derive_optimizer_apply_tolerance_asset,
    zero_optimizer_tolerance_inputs,
)
from tests.configuration.optimizer_configuration_support import optimizer_configuration

type Registry = dict[str, NDArray[np.float32]]
type Context = tuple[
    ModelConfiguration,
    OptimizerConfiguration,
    OptimizerStepResult,
    OptimizerApplyToleranceAsset,
    tuple[ElementaryRouteBinding, ...],
]
_INPUT_WEIGHT = "input_projection.weight"
_OUTPUT_WEIGHT = "output_projection.weight"
_Q8_ENDPOINT_CODE = 255


def _graph(*, width: int = 2, input_width: int = 1) -> ModelConfiguration:
    return ModelConfiguration(
        input_width=input_width,
        model_width=width,
        intermediate_width=1,
        block_count=1,
        output_width=1,
        rms_epsilon=1.0e-6,
        output_bias=False,
    )


def _optimizer(variant: OptimizerVariant) -> OptimizerConfiguration:
    return optimizer_configuration(variant)


def _registry(graph: ModelConfiguration, overrides: Mapping[str, NDArray[np.float32]]) -> Registry:
    return {
        spec.name: overrides.get(spec.name, np.zeros(spec.shape, dtype=np.float32)).copy()
        for spec in parameter_specs(graph)
    }


def _context(*, q8: bool) -> Context:
    graph = _graph(width=64, input_width=64) if q8 else _graph()
    optimizer = _optimizer("hybrid_blockwise_adamw8bit" if q8 else "adamw32")
    parameters = _registry(
        graph,
        {} if q8 else {_OUTPUT_WEIGHT: np.asarray([[1.0, -2.0]], dtype=np.float32)},
    )
    gradients = _registry(
        graph,
        {
            (_INPUT_WEIGHT if q8 else _OUTPUT_WEIGHT): (
                np.linspace(-1.0, 1.0, 4096, dtype=np.float32).reshape(64, 64)
                if q8
                else np.asarray([[0.5, -0.25]], dtype=np.float32)
            )
        },
    )
    state = create_state(
        graph_configuration=graph,
        optimizer_configuration=optimizer,
        parameter_registry=parameters,
    )
    request = OptimizerStepRequest(
        phase_context=OptimizerOnlyContext(),
        parameter_registry=parameters,
        gradient_registry=GradientRegistry(
            entries=gradients,
            source_parameter_generation_id=state.parameter_generation_id,
        ),
        optimizer_state=state,
        freeze_selection=ALL_COHORTS_ACTIVE,
    )
    asset = derive_optimizer_apply_tolerance_asset(
        graph, optimizer, request, zero_optimizer_tolerance_inputs(graph)
    )
    golden = apply_step(
        graph_configuration=graph,
        optimizer_configuration=optimizer,
        request=request,
    )
    bindings = tuple(
        ElementaryRouteBinding(
            requirement_id=row.requirement_id,
            catalog_route_id="canonical_strict_math_v1",
        )
        for row in asset.route_envelope_requirements
    )
    return graph, optimizer, golden, asset, bindings


@pytest.fixture(scope="module")
def small_context() -> Context:
    return _context(q8=False)


@pytest.fixture(scope="module")
def q8_context() -> Context:
    return _context(q8=True)


def _compare(
    context: Context,
    candidate: OptimizerStepResult,
    route_bindings: tuple[ElementaryRouteBinding, ...] | None = None,
    asset: OptimizerApplyToleranceAsset | None = None,
) -> ToleranceComparisonResult:
    graph, optimizer, golden, context_asset, bindings = context
    return compare_optimizer_apply(
        graph=graph,
        optimizer=optimizer,
        golden=golden,
        candidate=candidate,
        asset=context_asset if asset is None else asset,
        route_bindings=bindings if route_bindings is None else route_bindings,
        envelope_catalog=canonical_elementary_envelope_catalog(),
    )


def _with_parameters(
    golden: OptimizerStepResult, name: str, replacement: NDArray[np.float32]
) -> OptimizerStepResult:
    parameters = dict(golden.parameter_registry)
    parameters[name] = replacement
    state = replace(
        golden.optimizer_state,
        parameter_generation_id=parameter_fingerprint(parameters),
    )
    return OptimizerStepResult(
        parameter_registry=MappingProxyType(parameters),
        optimizer_state=state,
    )


def _with_first_encoding(
    golden: OptimizerStepResult, name: str, encoding: BlockwiseMomentEncoding
) -> OptimizerStepResult:
    payload = golden.optimizer_state.payload
    assert type(payload) is HybridBlockwiseAdamW8bitPayload
    first = dict(payload.first_moment)
    first[name] = encoding
    candidate_payload = HybridBlockwiseAdamW8bitPayload(
        first_moment=MappingProxyType(first),
        second_moment=payload.second_moment,
    )
    return replace(
        golden,
        optimizer_state=replace(golden.optimizer_state, payload=candidate_payload),
    )


def _row(
    rows: tuple[OptimizerTensorTolerance, ...], comparison_id: str
) -> OptimizerTensorTolerance:
    return next(row for row in rows if row.comparison_id == comparison_id)


def test_should_return_no_evidence_when_optimizer_route_is_unbound(
    small_context: Context,
) -> None:
    # Given: a complete optimizer result with one required route binding omitted
    _graph_config, _optimizer_config, golden, asset, bindings = small_context
    # When: cross-artifact comparison resolves the incomplete route set
    result = _compare(small_context, golden, route_bindings=bindings[:-1])
    # Then: the unresolved requirement produces typed no-evidence
    assert type(result) is ComparisonNoEvidence
    assert result.reason_id == "unresolved_elementary_function_envelope"
    assert result.detail_ids == (asset.route_envelope_requirements[-1].requirement_id,)


def test_should_return_no_evidence_when_candidate_registry_is_incomplete(
    small_context: Context,
) -> None:
    # Given: a candidate optimizer result missing one required parameter role
    _graph_config, _optimizer_config, golden, _asset_value, _bindings = small_context
    incomplete = dict(golden.parameter_registry)
    missing_name, _missing_tensor = incomplete.popitem()
    candidate = replace(golden, parameter_registry=MappingProxyType(incomplete))
    # When: cross-artifact comparison validates candidate registry closure
    result = _compare(small_context, candidate)
    # Then: the missing role produces typed no-evidence
    assert type(result) is ComparisonNoEvidence
    assert result.reason_id == "comparison_role_closure"
    assert result.detail_ids == (f"candidate:missing:{missing_name}",)


def test_should_consume_the_directed_sum_when_all_route_terms_are_resolved(
    small_context: Context,
) -> None:
    # Given: two admitted route terms whose sum admits an error larger than either term
    _graph_config, _optimizer_config, golden, asset, _bindings = small_context
    target = f"{_OUTPUT_WEIGHT}.master_parameter"
    synthetic_routes = tuple(
        ElementaryRouteEnvelopeRequirement(
            requirement_id=f"optimizer.synthetic.route_{suffix}",
            route_id=f"optimizer.synthetic.route_{suffix}",
            function_family="division",
            target_comparison_id=target,
            ulp_coefficients=(derive_elementary_ulp_coefficient("binary32", 1.0, 1.0),),
            catalog_series_id=ELEMENTARY_ENVELOPE_CATALOG_SERIES_ID,
            physical_reason_id=ELEMENTARY_ROUTE_REASON_ID,
            base_floor_overlap_reason_id="fp32_optimizer_operation_rounding",
        )
        for suffix in ("a", "b")
    )
    synthetic_asset = replace(asset, route_envelope_requirements=synthetic_routes)
    bindings = tuple(
        ElementaryRouteBinding(
            requirement_id=row.requirement_id,
            catalog_route_id="canonical_strict_math_v1",
        )
        for row in synthetic_routes
    )
    base = {
        row.comparison_id: row.concrete_absolute_floor
        for row in (
            *asset.master_parameters,
            *asset.first_moments,
            *asset.second_moments,
            asset.first_beta_product,
            asset.second_beta_product,
        )
    }
    resolved = resolve_effective_absolute_bounds(
        concrete_absolute_floors=base,
        requirements=synthetic_routes,
        bindings=bindings,
        catalog=canonical_elementary_envelope_catalog(),
    )
    assert resolved.status == "resolved"
    maximum_only = base[target] + max(
        row.absolute_contribution
        for row in resolved.route_contributions
        if row.target_comparison_id == target
    )
    replacement = golden.parameter_registry[_OUTPUT_WEIGHT].copy()
    replacement[0, 0] = np.float32(replacement[0, 0] + np.float32(0.75))
    candidate = _with_parameters(golden, _OUTPUT_WEIGHT, replacement)
    observed_error = abs(
        float(candidate.parameter_registry[_OUTPUT_WEIGHT][0, 0])
        - float(golden.parameter_registry[_OUTPUT_WEIGHT][0, 0])
    )
    assert maximum_only < observed_error < resolved.effective_absolute_floors[target]
    # When: the optimizer comparison consumes the resolved synthetic asset
    result = _compare(small_context, candidate, bindings, synthetic_asset)
    # Then: the directed additive envelope passes the candidate
    assert type(result) is ToleranceComparisonVerdict
    assert result.status == "pass"


def test_should_fail_when_exact_update_count_mismatches(small_context: Context) -> None:
    # Given: a candidate carrying a one-step update-count mutation
    _graph_config, _optimizer_config, golden, _asset_value, _bindings = small_context
    ages = golden.optimizer_state.cohort_ages
    candidate_state = replace(
        golden.optimizer_state,
        cohort_ages=replace(ages, update_count=ages.update_count + 1),
    )
    candidate = replace(golden, optimizer_state=candidate_state)
    # When: the optimizer results are compared
    result = _compare(small_context, candidate)
    # Then: exact state comparison fails independently of normwise tolerances
    assert type(result) is ToleranceComparisonVerdict
    assert result.status == "fail"
    assert result.exact_failure_reason_ids == ("exact_update_count",)


def test_should_allow_different_q8_codes_and_scale_when_decoded_moment_is_in_floor(
    q8_context: Context,
) -> None:
    # Given: a q8 encoding with an interior code and one-step reachable scale
    _graph_config, _optimizer_config, golden, _asset_value, _bindings = q8_context
    payload = golden.optimizer_state.payload
    assert type(payload) is HybridBlockwiseAdamW8bitPayload
    stored = payload.first_moment[_INPUT_WEIGHT]
    assert type(stored) is BlockwiseMomentEncoding
    codes = stored.moment_code.copy()
    flat = codes.reshape(-1)
    index = int(np.flatnonzero((flat != 0) & (flat != _Q8_ENDPOINT_CODE))[0])
    flat[index] = np.uint8(int(flat[index]) + 1)
    scales = stored.moment_scale.copy()
    scales[0] = np.nextafter(scales[0], np.float32(np.inf), dtype=np.float32)
    candidate_encoding = BlockwiseMomentEncoding(
        kind=stored.kind,
        moment_code=codes,
        moment_scale=scales,
    )
    # When: the differently encoded logical moment is compared
    result = _compare(q8_context, _with_first_encoding(golden, _INPUT_WEIGHT, candidate_encoding))
    # Then: decoded normwise comparison accepts the in-floor value
    assert result.status == "pass"


def test_should_fail_when_decoded_q8_moment_is_outside_its_floor(q8_context: Context) -> None:
    # Given: a q8 encoding whose logical first moment is replaced by zeros
    _graph_config, _optimizer_config, golden, _asset_value, _bindings = q8_context
    payload = golden.optimizer_state.payload
    assert type(payload) is HybridBlockwiseAdamW8bitPayload
    stored = payload.first_moment[_INPUT_WEIGHT]
    assert type(stored) is BlockwiseMomentEncoding
    candidate_encoding = BlockwiseMomentEncoding(
        kind=stored.kind,
        moment_code=np.zeros(stored.moment_code.shape, dtype=np.uint8),
        moment_scale=stored.moment_scale,
    )
    # When: the decoded candidate moment is compared
    result = _compare(q8_context, _with_first_encoding(golden, _INPUT_WEIGHT, candidate_encoding))
    assert type(result) is ToleranceComparisonVerdict
    row = next(
        item for item in result.comparisons if item.comparison_id == f"{_INPUT_WEIGHT}.first_moment"
    )
    # Then: normwise comparison reports the out-of-floor moment
    assert result.status == "fail"
    assert row.failure_reason_ids == ("normwise_limit",)


def test_should_reject_rows_when_q8_floor_is_missing_or_golden_inconsistent(
    q8_context: Context,
) -> None:
    # Given: one missing q8 row and one row inconsistent with the golden encoding
    _graph_config, _optimizer_config, golden, asset, _bindings = q8_context
    comparison_id = f"{_INPUT_WEIGHT}.first_moment"
    first = _row(asset.first_moments, comparison_id)
    q8 = first.q8_reconstruction
    assert q8 is not None
    missing_row = replace(
        first,
        q8_reconstruction=None,
        physical_reason_ids=(
            "optimizer_dependency_propagation",
            "fp32_optimizer_operation_rounding",
        ),
    )
    missing_asset = replace(
        asset,
        first_moments=tuple(missing_row if row is first else row for row in asset.first_moments),
    )
    first_block = q8.blocks[0]
    changed_bits = first_block.golden_scale_bits + 1
    changed_block = replace(
        first_block,
        golden_scale_bits=changed_bits,
        reachable_scale_bits=(changed_bits - 1, changed_bits, changed_bits + 1),
    )
    changed_q8 = replace(q8, blocks=(changed_block, *q8.blocks[1:]))
    changed_row = replace(first, q8_reconstruction=changed_q8)
    changed_asset = replace(
        asset,
        first_moments=tuple(changed_row if row is first else row for row in asset.first_moments),
    )
    # When: each malformed tolerance asset is submitted for comparison
    # Then: q8 presence and golden-derived closure are enforced
    for mutated in (missing_asset, changed_asset):
        with pytest.raises(
            CanonicalReferenceError, match=r"q8 presence|not derived from the golden"
        ):
            _compare(q8_context, golden, asset=mutated)
