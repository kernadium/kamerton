"""Exact route binding and no-evidence tests for shared TOL-001 resolution."""

import inspect
import math
from collections.abc import Callable
from dataclasses import replace
from typing import cast

import numpy as np
import pytest

import kamerton_canonical.diagnostics.norm2 as norm2_module
import kamerton_canonical.diagnostics.tolerance as tolerance_module
import kamerton_canonical.diagnostics.tolerance_checks as checks_module
from kamerton_canonical.data_type import immutable_float64_tensor
from kamerton_canonical.diagnostics.elementary_envelope import (
    CANONICAL_STRICT_MATH_ROUTE_ID,
    ELEMENTARY_ENVELOPE_CATALOG_SERIES_ID,
    ElementaryEvaluationDtype,
    ElementaryFunctionFamily,
    ElementaryRouteEnvelopeRequirement,
    canonical_elementary_envelope_catalog,
    derive_elementary_ulp_coefficient,
    validate_elementary_route_requirement,
)
from kamerton_canonical.diagnostics.norm2 import upper_bound_product, upper_bound_sum
from kamerton_canonical.diagnostics.tolerance_resolution import (
    ElementaryRouteBinding,
    NoEvidence,
    ResolvedEffectiveBounds,
    resolve_effective_absolute_bounds,
)
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.kernels.numeric_trace import ReductionTrace

_EMPTY_BASE = 0.25


def _requirement(
    requirement_id: str,
    function_family: ElementaryFunctionFamily,
    *,
    quantum: float,
    propagation: float,
    dtype: ElementaryEvaluationDtype = "binary32",
) -> ElementaryRouteEnvelopeRequirement:
    coefficient = derive_elementary_ulp_coefficient(dtype, quantum, propagation)
    return ElementaryRouteEnvelopeRequirement(
        requirement_id=requirement_id,
        route_id=f"occurrence.{requirement_id}",
        function_family=function_family,
        target_comparison_id="target.output",
        ulp_coefficients=(coefficient,),
        catalog_series_id=ELEMENTARY_ENVELOPE_CATALOG_SERIES_ID,
        physical_reason_id="elementary_function_route_envelope",
        base_floor_overlap_reason_id=None,
    )


def _binding(
    requirement_id: str, route_id: str = CANONICAL_STRICT_MATH_ROUTE_ID
) -> ElementaryRouteBinding:
    return ElementaryRouteBinding(
        requirement_id=requirement_id,
        catalog_route_id=route_id,
    )


class WhenEveryElementaryRouteIsAdmitted:
    def should_add_base_and_all_route_contributions_with_directed_rounding(self) -> None:
        # Given: two independent reviewed routes targeting one already-concrete comparison
        first = replace(
            _requirement("route_a", "division", quantum=0.1, propagation=0.2),
            base_floor_overlap_reason_id="base_rounding",
        )
        second = _requirement("route_b", "sqrt", quantum=0.3, propagation=0.4)
        base = 0.01

        # When: both open slots bind to the canonical route's reviewed 0.5-ULP rows
        result = resolve_effective_absolute_bounds(
            concrete_absolute_floors={"target.output": base},
            requirements=(second, first),
            bindings=(_binding("route_b"), _binding("route_a")),
            catalog=canonical_elementary_envelope_catalog(),
        )

        # Then: requirement-ID order, per-route products, and the total are directed-up exact
        assert type(result) is ResolvedEffectiveBounds
        first_floor = upper_bound_product(
            first.ulp_coefficients[0].absolute_contribution_per_ulp,
            0.5,
            "expected first route floor",
        )
        second_floor = upper_bound_product(
            second.ulp_coefficients[0].absolute_contribution_per_ulp,
            0.5,
            "expected second route floor",
        )
        subtotal = upper_bound_sum(first_floor, second_floor, "expected route subtotal")
        expected = upper_bound_sum(
            upper_bound_sum(base, first_floor, "expected effective floor"),
            second_floor,
            "expected effective floor",
        )
        assert tuple(item.requirement_id for item in result.route_contributions) == (
            "route_a",
            "route_b",
        )
        assert result.route_absolute_subtotals["target.output"] == subtotal
        assert result.effective_absolute_floors["target.output"] == expected
        assert result.effective_absolute_floors["target.output"] > base
        assert result.conservative_overlap_reason_ids == ("base_rounding",)

    def should_resolve_an_empty_route_set_to_the_unchanged_base(self) -> None:
        # Given: a comparison has no executed elementary-function occurrence
        # When: its empty route function is resolved
        result = resolve_effective_absolute_bounds(
            concrete_absolute_floors={"target.output": _EMPTY_BASE},
            requirements=(),
            bindings=(),
            catalog=canonical_elementary_envelope_catalog(),
        )

        # Then: the closed empty function leaves its concrete base unchanged
        assert type(result) is ResolvedEffectiveBounds
        assert result.effective_absolute_floors["target.output"] == _EMPTY_BASE
        assert result.route_absolute_subtotals["target.output"] == 0.0

    def should_never_accept_a_candidate_result_as_a_bound_input(self) -> None:
        # Given: the shared resolver API is the conformance boundary
        # When: its accepted parameter names are inspected
        parameters = inspect.signature(resolve_effective_absolute_bounds).parameters

        # Then: engine results cannot fit or enlarge the generated function
        assert "candidate" not in " ".join(parameters)


class WhenAnyElementaryRouteInputIsUnresolved:
    @pytest.mark.parametrize(
        ("requirement", "bindings"),
        (
            (_requirement("missing", "division", quantum=1.0, propagation=1.0), ()),
            (
                _requirement("unknown", "division", quantum=1.0, propagation=1.0),
                (_binding("unknown", "not_admitted"),),
            ),
            (
                _requirement("family", "exp", quantum=1.0, propagation=1.0),
                (_binding("family"),),
            ),
            (
                _requirement("dtype", "division", quantum=1.0, propagation=1.0, dtype="binary64"),
                (_binding("dtype"),),
            ),
        ),
        ids=("missing-binding", "unknown-route", "family-mismatch", "dtype-mismatch"),
    )
    def should_return_typed_no_evidence(
        self,
        requirement: ElementaryRouteEnvelopeRequirement,
        bindings: tuple[ElementaryRouteBinding, ...],
    ) -> None:
        # Given: one declared derivation input cannot bind mechanically
        # When: the incomplete binding is resolved
        result = resolve_effective_absolute_bounds(
            concrete_absolute_floors={"target.output": 0.0},
            requirements=(requirement,),
            bindings=bindings,
            catalog=canonical_elementary_envelope_catalog(),
        )

        # Then: comparison has no evidence and receives no fallback bound
        assert type(result) is NoEvidence
        assert result.status == "no_evidence"
        assert result.reason_id == "unresolved_elementary_function_envelope"
        assert result.unresolved_requirement_ids == (requirement.requirement_id,)

    def should_refuse_a_mutated_per_ulp_product_before_resolution(self) -> None:
        # Given: a stored product one binary64 step below its directed-up derivation
        requirement = _requirement("mutated", "division", quantum=0.1, propagation=0.2)
        coefficient = requirement.ulp_coefficients[0]
        mutated = replace(
            requirement,
            ulp_coefficients=(
                replace(
                    coefficient,
                    absolute_contribution_per_ulp=math.nextafter(
                        coefficient.absolute_contribution_per_ulp, -math.inf
                    ),
                ),
            ),
        )

        # When: validation receives the downward-rounded stored product
        # Then: it cannot masquerade as the frozen function
        with pytest.raises(CanonicalReferenceError, match="directed-up exact"):
            validate_elementary_route_requirement(mutated)


def _edge_requirement() -> ElementaryRouteEnvelopeRequirement:
    return _requirement("edge", "division", quantum=1.0, propagation=1.0)


@pytest.mark.parametrize(
    "action",
    (
        pytest.param(
            lambda: norm2_module.upper_bound_product(True, 1.0, "edge"), id="product_type"
        ),
        pytest.param(
            lambda: norm2_module.upper_bound_product(-1.0, 1.0, "edge"), id="product_negative"
        ),
        pytest.param(
            lambda: norm2_module.upper_bound_sum(
                float.fromhex("0x1.fffffffffffffp+1023"), 1.0e308, "edge"
            ),
            id="sum_overflow",
        ),
        pytest.param(lambda: norm2_module.upper_bound_norm2([], "edge"), id="norm_tensor"),
        pytest.param(
            lambda: norm2_module.upper_bound_norm2_ratio(
                immutable_float64_tensor(np.asarray([1.0])),
                immutable_float64_tensor(np.asarray([0.0])),
                "edge",
            ),
            id="ratio_denominator",
        ),
        pytest.param(
            lambda: norm2_module.norm2_is_covered(
                True, immutable_float64_tensor(np.asarray([1.0])), "edge"
            ),
            id="limit_type",
        ),
        pytest.param(
            lambda: norm2_module.norm2_is_covered(
                -1.0, immutable_float64_tensor(np.asarray([1.0])), "edge"
            ),
            id="limit_negative",
        ),
        pytest.param(
            lambda: checks_module._finite_nonnegative(10**1000, "edge"),
            id="tolerance_overflow",
        ),
        pytest.param(
            lambda: tolerance_module.derive_reduction_tolerance(cast(ReductionTrace, object())),
            id="reduction_type",
        ),
        pytest.param(
            lambda: tolerance_module.compose_absolute_limit(
                0.0,
                absolute_floors=cast(tuple[tolerance_module.NamedAbsoluteFloor, ...], []),
                dependencies=(),
            ),
            id="absolute_collections",
        ),
        pytest.param(
            lambda: tolerance_module.compose_absolute_limit(
                0.0,
                absolute_floors=cast(
                    tuple[tolerance_module.NamedAbsoluteFloor, ...], (("reason",),)
                ),
                dependencies=(),
            ),
            id="absolute_floor_row",
        ),
        pytest.param(
            lambda: tolerance_module.compose_absolute_limit(
                0.0,
                absolute_floors=(),
                dependencies=cast(
                    tuple[tolerance_module.AbsoluteLimitDependency, ...], (("source", 1.0),)
                ),
            ),
            id="absolute_dependency_row",
        ),
        pytest.param(
            lambda: tolerance_module.derive_bfloat16_discrete_gate(
                tensor_kappa2=None,
                exact_zero_reduction=cast(bool, 0),
                reduction_extent=1,
                element_count=1,
            ),
            id="gate_boolean",
        ),
        pytest.param(
            lambda: resolve_effective_absolute_bounds(
                concrete_absolute_floors={},
                requirements=(),
                bindings=(),
                catalog=canonical_elementary_envelope_catalog(),
            ),
            id="resolution_base",
        ),
        pytest.param(
            lambda: resolve_effective_absolute_bounds(
                concrete_absolute_floors={"target.output": True},
                requirements=(),
                bindings=(),
                catalog=canonical_elementary_envelope_catalog(),
            ),
            id="resolution_floor",
        ),
        pytest.param(
            lambda: resolve_effective_absolute_bounds(
                concrete_absolute_floors={"": 0.0},
                requirements=(),
                bindings=(),
                catalog=canonical_elementary_envelope_catalog(),
            ),
            id="resolution_empty_id",
        ),
        pytest.param(
            lambda: resolve_effective_absolute_bounds(
                concrete_absolute_floors={"target.output": math.inf},
                requirements=(),
                bindings=(),
                catalog=canonical_elementary_envelope_catalog(),
            ),
            id="resolution_nonfinite_floor",
        ),
        pytest.param(
            lambda: resolve_effective_absolute_bounds(
                concrete_absolute_floors={"target.output": 0.0},
                requirements=cast(tuple[ElementaryRouteEnvelopeRequirement, ...], []),
                bindings=(),
                catalog=canonical_elementary_envelope_catalog(),
            ),
            id="resolution_requirements",
        ),
        pytest.param(
            lambda: resolve_effective_absolute_bounds(
                concrete_absolute_floors={"target.output": 0.0},
                requirements=(_edge_requirement(),) * 2,
                bindings=(),
                catalog=canonical_elementary_envelope_catalog(),
            ),
            id="resolution_requirement_ids",
        ),
        pytest.param(
            lambda: resolve_effective_absolute_bounds(
                concrete_absolute_floors={"target.output": 0.0},
                requirements=(replace(_edge_requirement(), target_comparison_id="missing"),),
                bindings=(),
                catalog=canonical_elementary_envelope_catalog(),
            ),
            id="resolution_target",
        ),
        pytest.param(
            lambda: resolve_effective_absolute_bounds(
                concrete_absolute_floors={"target.output": 0.0},
                requirements=(_edge_requirement(),),
                bindings=cast(tuple[ElementaryRouteBinding, ...], []),
                catalog=canonical_elementary_envelope_catalog(),
            ),
            id="resolution_bindings",
        ),
        pytest.param(
            lambda: resolve_effective_absolute_bounds(
                concrete_absolute_floors={"target.output": 0.0},
                requirements=(_edge_requirement(),),
                bindings=(cast(ElementaryRouteBinding, object()),),
                catalog=canonical_elementary_envelope_catalog(),
            ),
            id="resolution_binding_type",
        ),
        pytest.param(
            lambda: resolve_effective_absolute_bounds(
                concrete_absolute_floors={"target.output": 0.0},
                requirements=(_edge_requirement(),),
                bindings=(_binding("edge"), _binding("edge")),
                catalog=canonical_elementary_envelope_catalog(),
            ),
            id="resolution_binding_unique",
        ),
        pytest.param(
            lambda: resolve_effective_absolute_bounds(
                concrete_absolute_floors={"target.output": 0.0},
                requirements=(_edge_requirement(),),
                bindings=(_binding("unknown"),),
                catalog=canonical_elementary_envelope_catalog(),
            ),
            id="resolution_binding_unknown",
        ),
    ),
)
def test_should_refuse_arithmetic_edge_when_tolerance_input_is_invalid(
    action: Callable[[], object],
) -> None:
    # Given: one invalid scalar, tensor, row, requirement, or binding
    # When: directed tolerance arithmetic validates that isolated input
    # Then: the invalid input is refused before an effective bound is emitted
    with pytest.raises(CanonicalReferenceError):
        action()


def test_should_preserve_positive_floor_when_norm_ratio_underflows() -> None:
    # Given: an exact zero numerator and a positive ratio below binary64 range
    zero = immutable_float64_tensor(np.asarray([0.0]))
    one = immutable_float64_tensor(np.asarray([1.0]))
    tiny = immutable_float64_tensor(np.asarray([math.nextafter(0.0, math.inf)]))
    huge = immutable_float64_tensor(np.asarray([1.0e308]))

    # When: both ratios are bounded upward
    zero_ratio = norm2_module.upper_bound_norm2_ratio(zero, one, "edge")
    underflow_ratio = norm2_module.upper_bound_norm2_ratio(tiny, huge, "edge")

    # Then: exact zero stays zero while a positive exact ratio stays positive
    assert zero_ratio == 0.0
    assert underflow_ratio > 0.0
