"""Stateful propagation and comparison drift edges for optimizer tolerances."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, cast

import numpy as np
import pytest

from kamerton_canonical.configuration import (
    ModelConfiguration,
    OptimizerConfiguration,
    OptimizerVariant,
    plan_parameter_shapes,
)
from kamerton_canonical.data_type import FloatTensor
from kamerton_canonical.diagnostics.elementary_envelope import (
    canonical_elementary_envelope_catalog,
)
from kamerton_canonical.engine import GradientRegistry, parameter_specs
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.cohorts import (
    ALL_COHORTS_ACTIVE,
    FreezeSelection,
    cohort_count,
)
from kamerton_canonical.optimizer.ports import (
    OptimizerParameterSpec,
    optimizer_parameter_specifications,
)
from kamerton_canonical.optimizer.state_persistence.codec import encode_first_moment
from kamerton_canonical.optimizer.state_persistence.storage import (
    AdamW32Payload,
    HybridBlockwiseAdamW8bitPayload,
)
from kamerton_canonical.optimizer.tolerance import tolerance
from kamerton_canonical.optimizer.tolerance import tolerance_asset_validation as validation
from kamerton_canonical.optimizer.tolerance import tolerance_comparison as comparison
from kamerton_canonical.optimizer.tolerance import tolerance_propagation as propagation
from kamerton_canonical.optimizer.tolerance.q8_tolerance import derive_q8_reconstruction_floor
from kamerton_canonical.optimizer.tolerance.tolerance import (
    OptimizerApplyToleranceAsset,
    OptimizerToleranceInputs,
)
from kamerton_canonical.optimizer.update.core import OptimizerStepRequest, OptimizerStepResult
from kamerton_canonical.optimizer.update.transaction_generation import OptimizerOnlyContext
from kamerton_canonical.runner.optimizer_composition.optimizer_composition import (
    apply_step,
    create_state,
)
from kamerton_canonical.runner.optimizer_composition.optimizer_registry_adapter import (
    canonical_optimizer_parameter_registry_port,
)
from tests.configuration.optimizer_configuration_support import optimizer_configuration

type Registry = dict[str, FloatTensor]


@dataclass(frozen=True, slots=True)
class _ApplyContext:
    graph: ModelConfiguration
    optimizer: OptimizerConfiguration
    request: OptimizerStepRequest
    inputs: OptimizerToleranceInputs
    validated: tolerance._ValidatedApply
    propagation: tolerance._PropagationState
    result: OptimizerStepResult
    asset: OptimizerApplyToleranceAsset


def _graph() -> ModelConfiguration:
    return ModelConfiguration(
        input_width=1,
        model_width=2,
        intermediate_width=1,
        block_count=1,
        output_width=1,
        rms_epsilon=1.0e-6,
        output_bias=False,
    )


def _optimizer(variant: OptimizerVariant = "adamw32") -> OptimizerConfiguration:
    return optimizer_configuration(variant)


def _registry(graph: ModelConfiguration) -> Registry:
    return {spec.name: np.zeros(spec.shape, dtype=np.float32) for spec in parameter_specs(graph)}


@pytest.fixture(scope="module")
def apply_context() -> _ApplyContext:
    graph = _graph()
    optimizer = _optimizer()
    parameters = _registry(graph)
    gradients = _registry(graph)
    state = create_state(
        graph_configuration=graph,
        optimizer_configuration=optimizer,
        parameter_registry=parameters,
    )
    request = OptimizerStepRequest(
        phase_context=OptimizerOnlyContext(),
        parameter_registry=MappingProxyType(parameters),
        gradient_registry=GradientRegistry(
            entries=MappingProxyType(gradients),
            source_parameter_generation_id=state.parameter_generation_id,
        ),
        optimizer_state=state,
        freeze_selection=ALL_COHORTS_ACTIVE,
    )
    port = canonical_optimizer_parameter_registry_port()
    parameter_plan = plan_parameter_shapes(graph)
    inputs = tolerance.zero_optimizer_tolerance_inputs(parameter_plan)
    validated = tolerance._validate_apply(parameter_plan, optimizer, request, inputs, port)
    prepared = tolerance._prepare_propagation(parameter_plan, optimizer, request, validated)
    result = apply_step(
        graph_configuration=graph, optimizer_configuration=optimizer, request=request
    )
    asset = tolerance.derive_optimizer_apply_tolerance_asset(
        parameter_plan, optimizer, request, inputs, parameter_registry_port=port
    )
    return _ApplyContext(graph, optimizer, request, inputs, validated, prepared, result, asset)


def _changed_products(context: _ApplyContext) -> None:
    ages = context.result.optimizer_state.cohort_ages
    first_product = ages.first_beta_product.copy()
    first_product[0] = np.nextafter(first_product[0], np.float32(np.inf), dtype=np.float32)
    changed = replace(
        context.result,
        optimizer_state=replace(
            context.result.optimizer_state,
            cohort_ages=replace(ages, first_beta_product=first_product),
        ),
    )
    tolerance._verify_products(context.propagation, changed)


def _changed_master(context: _ApplyContext) -> None:
    parameters = dict(context.result.parameter_registry)
    name = next(iter(parameters))
    changed = parameters[name].copy()
    changed.reshape(-1)[0] = np.nextafter(changed.reshape(-1)[0], np.float32(np.inf))
    parameters[name] = changed
    result = replace(context.result, parameter_registry=MappingProxyType(parameters))
    tolerance._derive_rows(
        context.validated,
        context.propagation,
        result,
        optimizer_parameter_specifications(plan_parameter_shapes(context.graph)),
    )


def _changed_moment(context: _ApplyContext) -> None:
    payload = context.result.optimizer_state.payload
    assert type(payload) is AdamW32Payload
    first = dict(payload.first_moment)
    name = next(iter(first))
    changed = first[name].copy()
    changed.reshape(-1)[0] = np.nextafter(changed.reshape(-1)[0], np.float32(np.inf))
    first[name] = changed
    changed_payload = AdamW32Payload(
        first_moment=MappingProxyType(first), second_moment=payload.second_moment
    )
    result = replace(
        context.result,
        optimizer_state=replace(context.result.optimizer_state, payload=changed_payload),
    )
    tolerance._derive_rows(
        context.validated,
        context.propagation,
        result,
        optimizer_parameter_specifications(plan_parameter_shapes(context.graph)),
    )


@pytest.mark.parametrize(
    "case",
    (
        pytest.param("products", id="cohort-products"),
        pytest.param("master", id="master-parameter"),
        pytest.param("moment", id="logical-moment"),
    ),
)
def test_should_refuse_arithmetic_drift_when_canonical_apply_disagrees(
    apply_context: _ApplyContext, case: str
) -> None:
    # Given: one canonical apply result with a selected arithmetic output changed by one fp32 step
    operations: dict[str, Callable[[], None]] = {
        "products": lambda: _changed_products(apply_context),
        "master": lambda: _changed_master(apply_context),
        "moment": lambda: _changed_moment(apply_context),
    }
    # When: tolerance derivation verifies the changed result
    # Then: product, master, and moment drift are each refused
    with pytest.raises(CanonicalReferenceError, match="drifted"):
        operations[case]()


def test_should_preserve_prior_floors_when_every_optimizer_cohort_is_frozen(
    apply_context: _ApplyContext,
) -> None:
    # Given: one apply request whose complete graph cohort set is frozen
    frozen = FreezeSelection(
        update_cohort_ordinals=tuple(
            str(index) for index in range(cohort_count(plan_parameter_shapes(apply_context.graph)))
        )
    )
    request = replace(apply_context.request, freeze_selection=frozen)
    # When: optimizer tolerance propagation derives the fully inactive apply
    asset = tolerance.derive_optimizer_apply_tolerance_asset(
        plan_parameter_shapes(apply_context.graph),
        apply_context.optimizer,
        request,
        apply_context.inputs,
        parameter_registry_port=canonical_optimizer_parameter_registry_port(),
    )
    # Then: no elementary update route is emitted for an inactive parameter
    assert asset.route_envelope_requirements == ()


@pytest.mark.parametrize(
    "case",
    (
        pytest.param("configuration", id="foreign-configuration"),
        pytest.param("inputs", id="foreign-inputs"),
        pytest.param("request", id="foreign-request"),
    ),
)
def test_should_refuse_foreign_apply_inputs_when_exact_records_are_required(
    apply_context: _ApplyContext, case: str
) -> None:
    # Given: one foreign lookalike at an exact optimizer-tolerance apply boundary
    operations: dict[str, Callable[[], object]] = {
        "configuration": lambda: tolerance._validate_apply(
            cast(Any, object()),
            apply_context.optimizer,
            apply_context.request,
            apply_context.inputs,
            canonical_optimizer_parameter_registry_port(),
        ),
        "inputs": lambda: tolerance._validate_apply(
            plan_parameter_shapes(apply_context.graph),
            apply_context.optimizer,
            apply_context.request,
            cast(OptimizerToleranceInputs, object()),
            canonical_optimizer_parameter_registry_port(),
        ),
        "request": lambda: tolerance._validate_apply(
            plan_parameter_shapes(apply_context.graph),
            apply_context.optimizer,
            cast(OptimizerStepRequest, object()),
            apply_context.inputs,
            canonical_optimizer_parameter_registry_port(),
        ),
    }
    # When: apply validation receives the selected lookalike
    # Then: exact configuration, input, and request record boundaries refuse it
    with pytest.raises(CanonicalReferenceError, match="exact"):
        operations[case]()


def test_should_refuse_a_zero_second_root_when_corrected_first_moment_is_nonzero() -> None:
    # Given: an adaptive route witness with nonzero first moment but an exact-zero second root
    spec = optimizer_parameter_specifications(plan_parameter_shapes(_graph()))[0]
    values = propagation._RouteValues(
        spec=spec,
        corrected_first=np.ones(spec.shape, dtype=np.float32),
        corrected_second=np.zeros(spec.shape, dtype=np.float32),
        root_second=np.zeros(spec.shape, dtype=np.float32),
        denominator=np.ones(spec.shape, dtype=np.float32),
        adaptive_direction=np.ones(spec.shape, dtype=np.float32),
        learning_rate=np.float32(0.01),
    )
    # When: elementary propagation coefficients are derived
    # Then: the impossible nonzero-over-zero adaptive witness is refused
    with pytest.raises(CanonicalReferenceError, match="zero second-moment root"):
        propagation._route_rows(values)


def _comparison_arguments(
    context: _ApplyContext,
    *,
    golden: OptimizerStepResult | None = None,
    candidate: OptimizerStepResult | None = None,
    asset: OptimizerApplyToleranceAsset | None = None,
) -> comparison.OptimizerApplyComparisonArguments:
    return {
        "parameter_plan": plan_parameter_shapes(context.graph),
        "optimizer": context.optimizer,
        "golden": context.result if golden is None else golden,
        "candidate": context.result if candidate is None else candidate,
        "asset": context.asset if asset is None else asset,
        "route_bindings": (),
        "envelope_catalog": canonical_elementary_envelope_catalog(),
        "parameter_registry_port": canonical_optimizer_parameter_registry_port(),
    }


def _golden_with_reordered_registry(context: _ApplyContext) -> OptimizerStepResult:
    items = tuple(context.result.parameter_registry.items())
    return replace(
        context.result,
        parameter_registry=MappingProxyType(dict(reversed(items))),
    )


def _eligible_spec() -> OptimizerParameterSpec:
    return OptimizerParameterSpec(
        name="eligible.weight",
        shape=(64, 64),
        kind="matrix_weight",
        graph_role="input_projection_weight",
        block_ordinal=None,
    )


@pytest.mark.parametrize(
    "case",
    (
        pytest.param("suffix", id="comparison-role-suffix"),
        pytest.param("rows", id="graph-registry-rows"),
        pytest.param("stored-q8", id="eligible-stored-q8"),
        pytest.param("hybrid-payload", id="hybrid-golden-payload"),
        pytest.param("configuration", id="comparison-configuration"),
        pytest.param("result", id="comparison-result"),
        pytest.param("golden-registry", id="golden-registry"),
        pytest.param("update-count", id="golden-update-count"),
        pytest.param("q8-floor", id="eligible-tolerance-q8"),
    ),
)
def test_should_refuse_invalid_cross_artifact_edges_when_comparison_is_bound(
    apply_context: _ApplyContext, case: str
) -> None:
    # Given: one malformed comparison, q8-storage, or authenticated-golden boundary
    spec = _eligible_spec()
    stored = np.zeros(spec.shape, dtype=np.float32)
    hybrid_payload = HybridBlockwiseAdamW8bitPayload(
        first_moment=MappingProxyType({spec.name: stored}),
        second_moment=MappingProxyType({spec.name: stored}),
    )
    wrong_row = replace(
        apply_context.asset.master_parameters[0], comparison_id="other.master_parameter"
    )
    operations: dict[str, Callable[[], object]] = {
        "suffix": lambda: comparison._parameter_base(".master_parameter", ".master_parameter"),
        "rows": lambda: comparison._asset_rows(
            optimizer_parameter_specifications(plan_parameter_shapes(apply_context.graph)),
            replace(
                apply_context.asset,
                master_parameters=(wrong_row, *apply_context.asset.master_parameters[1:]),
            ),
        ),
        "stored-q8": lambda: comparison._stored_q8(hybrid_payload, spec, second=False),
        "hybrid-payload": lambda: comparison._validate_q8_binding(
            optimizer=_optimizer("hybrid_blockwise_adamw8bit"),
            golden=apply_context.result,
            rows=(),
        ),
        "configuration": lambda: comparison._comparison_state(
            {
                **_comparison_arguments(apply_context),
                "parameter_plan": cast(Any, object()),
            }
        ),
        "result": lambda: comparison._comparison_state(
            {**_comparison_arguments(apply_context), "candidate": cast(Any, object())}
        ),
        "golden-registry": lambda: comparison._comparison_state(
            _comparison_arguments(
                apply_context, golden=_golden_with_reordered_registry(apply_context)
            )
        ),
        "update-count": lambda: comparison._comparison_state(
            _comparison_arguments(
                apply_context,
                asset=replace(
                    apply_context.asset,
                    exact_update_count=apply_context.asset.exact_update_count + 1,
                ),
            )
        ),
        "q8-floor": lambda: tolerance._q8_floors(hybrid_payload, spec, stored, stored),
    }
    # When: the cross-artifact edge is evaluated
    # Then: malformed roles, storage, identities, and q8 eligibility are refused
    with pytest.raises(CanonicalReferenceError):
        operations[case]()


@pytest.mark.parametrize(
    "guard",
    (
        pytest.param("q8-coverage", id="q8-final-coverage"),
        pytest.param("global-ids", id="global-comparison-ids"),
    ),
)
def test_should_fire_defensive_asset_guards_when_child_validators_disagree(
    apply_context: _ApplyContext, monkeypatch: pytest.MonkeyPatch, guard: str
) -> None:
    # Given: a child validator result that violates one final aggregate invariant
    q8 = derive_q8_reconstruction_floor(
        encode_first_moment(np.asarray([0.0, 0.5, 1.0], dtype=np.float32))
    )
    if guard == "q8-coverage":
        monkeypatch.setattr(validation, "_validate_q8_block", lambda *_args, **_kwargs: 0)
    else:
        monkeypatch.setattr(
            validation,
            "_validate_parameter_groups",
            lambda _asset: (frozenset(), ("duplicate",)),
        )
        monkeypatch.setattr(
            validation,
            "_validate_products",
            lambda _asset: ("duplicate", "other"),
        )
    # When: the parent validator checks the aggregate result
    # Then: final tensor coverage and global ID uniqueness still fail closed
    with pytest.raises(CanonicalReferenceError):
        if guard == "q8-coverage":
            validation._validate_q8(q8, q8.shape, q8.kind)
        else:
            validation.validate_optimizer_tolerance_asset(apply_context.asset)
