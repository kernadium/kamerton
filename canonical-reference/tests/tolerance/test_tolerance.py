"""Exact arithmetic and refusal controls for the internal TOL-001 kernel."""

import math
from fractions import Fraction
from typing import cast

import numpy as np
import pytest

from kamerton_canonical.data_type import Float64Tensor
from kamerton_canonical.diagnostics.tolerance import (
    AbsoluteLimitDependency,
    NamedAbsoluteFloor,
    compose_absolute_limit,
    derive_bfloat16_discrete_gate,
    derive_reduction_tolerance,
)
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.kernels.operators import ReductionTrace


def _immutable_float64(values: list[float]) -> Float64Tensor:
    source = np.asarray(values, dtype=np.float64)
    return cast(Float64Tensor, np.frombuffer(source.tobytes(), dtype=np.float64))


def _trace(
    signed_result: list[float],
    absolute_term_sum: list[float],
    reduction_extent: int,
) -> ReductionTrace:
    return ReductionTrace(
        site="test_reduction",
        operation_family="test_sum",
        signed_result=_immutable_float64(signed_result),
        absolute_term_sum=_immutable_float64(absolute_term_sum),
        reduction_extent=reduction_extent,
    )


def test_should_derive_exact_kappa_one_accumulation_limits_when_norms_match() -> None:
    # Given: one eight-term trace has equal 3-4-5 signed and absolute-sum norms
    trace = _trace([3.0, 4.0], [3.0, 4.0], 8)
    expected_norm = 5.0
    expected_reference_depth = 3
    expected_order_divergence_factor = 2

    # When: the reduction-only tolerance inputs are derived
    tolerance = derive_reduction_tolerance(trace)

    # Then: both exact unit roundoffs, depth three, and the factor-two limits are retained
    assert tolerance.signed_result_norm == expected_norm
    assert tolerance.absolute_term_sum_norm == expected_norm
    assert tolerance.tensor_kappa2 == 1.0
    assert tolerance.exact_zero_reduction is False
    assert tolerance.reference_depth == expected_reference_depth
    assert tolerance.binary64_unit_roundoff.hex() == "0x1.0000000000000p-53"
    assert tolerance.binary32_unit_roundoff.hex() == "0x1.0000000000000p-24"
    assert tolerance.order_divergence_factor == expected_order_divergence_factor
    assert tolerance.reference_relative is not None
    assert tolerance.engine_relative is not None
    assert tolerance.relative_accumulation_limit is not None
    assert tolerance.reference_relative.hex() == "0x1.8000000000000p-52"
    assert tolerance.engine_relative.hex() == "0x1.0000000000000p-21"
    assert tolerance.relative_accumulation_limit.hex() == "0x1.0000000300000p-20"
    assert tolerance.absolute_near_zero_guard.hex() == "0x1.40000003c0000p-18"
    assert tuple(value.hex() for value in tolerance.per_coordinate_absolute_limits) == (
        "0x1.8000000480001p-19",
        "0x1.0000000300001p-18",
    )
    assert tolerance.per_coordinate_absolute_limits.flags.writeable is False
    assert tolerance.physical_reason_ids == (
        "reduction_accumulation",
        "absolute_near_zero_guard",
    )


def test_should_use_zero_reference_depth_when_reduction_extent_is_one() -> None:
    # Given: a one-term reduction has condition one and absolute-sum norm two
    trace = _trace([2.0], [2.0], 1)

    # When: its reference and engine accumulation terms are derived
    tolerance = derive_reduction_tolerance(trace)

    # Then: reference error is exact zero while engine and absolute terms remain exact powers of two
    assert tolerance.reference_depth == 0
    assert tolerance.reference_relative == 0.0
    assert tolerance.engine_relative is not None
    assert tolerance.relative_accumulation_limit is not None
    assert tolerance.engine_relative.hex() == "0x1.0000000000000p-24"
    assert tolerance.relative_accumulation_limit.hex() == "0x1.0000000000000p-23"
    assert tolerance.absolute_near_zero_guard.hex() == "0x1.0000000000000p-22"


def test_should_leave_kappa_unresolved_and_keep_absolute_guard_when_signed_norm_is_zero() -> None:
    # Given: an eight-term reduction cancels to zero while its absolute-sum norm is five
    trace = _trace([0.0, 0.0], [3.0, 4.0], 8)

    # When: its normwise derivation observes the zero signed norm
    tolerance = derive_reduction_tolerance(trace)

    # Then: no artificial finite kappa or relative limit appears and the absolute guard survives
    assert tolerance.tensor_kappa2 is None
    assert tolerance.exact_zero_reduction is False
    assert tolerance.reference_relative is None
    assert tolerance.engine_relative is None
    assert tolerance.relative_accumulation_limit is None
    assert tolerance.absolute_near_zero_guard.hex() == "0x1.40000003c0000p-18"


def test_should_round_kappa_up_when_exact_dyadic_norm_ratio_is_used() -> None:
    # Given: a non-square norm ratio whose nearest binary64 quotient is below the exact value
    signed = [0.2, 0.4]
    absolute = [0.2, 0.5]

    # When: the canonical tensor condition is generated
    tolerance = derive_reduction_tolerance(_trace(signed, absolute, 2))
    assert tolerance.tensor_kappa2 is not None

    # Then: its square covers the exact dyadic ratio while the preceding float does not
    signed_square = sum(Fraction.from_float(value) ** 2 for value in signed)
    absolute_square = sum(Fraction.from_float(value) ** 2 for value in absolute)
    kappa = Fraction.from_float(tolerance.tensor_kappa2)
    preceding = Fraction.from_float(math.nextafter(tolerance.tensor_kappa2, -math.inf))
    assert kappa**2 * signed_square >= absolute_square
    assert preceding**2 * signed_square < absolute_square


@pytest.mark.parametrize(
    "trace",
    (
        pytest.param(
            ReductionTrace(
                "test_reduction",
                "test_sum",
                np.array([1.0], dtype=np.float64),
                _immutable_float64([1.0]),
                1,
            ),
            id="writable-signed-result",
        ),
        pytest.param(
            _trace([1.0], [1.0, 2.0], 1),
            id="shape-mismatch",
        ),
        pytest.param(
            _trace([math.inf], [1.0], 1),
            id="nonfinite-result",
        ),
        pytest.param(
            _trace([1.0], [-1.0], 1),
            id="negative-absolute-sum",
        ),
        pytest.param(
            _trace([2.0], [1.0], 1),
            id="absolute-sum-below-signed-result",
        ),
        pytest.param(
            _trace([1.0], [1.0], 0),
            id="zero-extent",
        ),
        pytest.param(
            ReductionTrace(
                "",
                "test_sum",
                _immutable_float64([1.0]),
                _immutable_float64([1.0]),
                1,
            ),
            id="empty-site",
        ),
    ),
)
def test_should_refuse_unvalidated_reduction_trace_inputs_when_deriving_limits(
    trace: ReductionTrace,
) -> None:
    # Given: one trace violates a canonical identity, tensor, finiteness, or extent invariant

    # When: it reaches the tolerance derivation boundary
    # Then: no numeric limit is emitted from unvalidated trace data
    with pytest.raises(CanonicalReferenceError):
        derive_reduction_tolerance(trace)


def test_should_propagate_named_floors_and_dependencies_when_composing_absolute_limit() -> None:
    # Given: physical floors and amplified source limits co-occur with a near-zero guard
    expected_near_zero_guard = 0.25
    expected_absolute_limit = 14.75
    absolute_floors: tuple[NamedAbsoluteFloor, ...] = (
        ("declared_store_floor", 7.0),
        ("analytic_physical_floor", 0.5),
    )
    dependencies: tuple[AbsoluteLimitDependency, ...] = (
        ("source_comparison_a", 2.0, 3.0),
        ("source_comparison_b", 4.0, 0.25),
    )

    # When: the additive equation bound is derived
    result = compose_absolute_limit(
        expected_near_zero_guard,
        absolute_floors=absolute_floors,
        dependencies=dependencies,
    )

    # Then: every distinct contribution and physical reason remains inspectable
    assert result.near_zero_guard == expected_near_zero_guard
    assert result.named_absolute_floors == absolute_floors
    assert result.dependencies == dependencies
    assert result.dependency_absolute_limits == (6.0, 1.0)
    assert result.absolute_limit == expected_absolute_limit
    assert result.physical_reason_ids == (
        "absolute_near_zero_guard",
        "declared_store_floor",
        "analytic_physical_floor",
    )


@pytest.mark.parametrize(
    ("near_zero_guard", "absolute_floors", "dependencies", "expected_absolute_limit"),
    (
        pytest.param(0.25, (), (), 0.25, id="near-zero-guard-wins"),
        pytest.param(
            0.25,
            (("declared_store_floor", 0.5),),
            (("source_comparison", 2.0, 3.0),),
            6.75,
            id="dependency-composes",
        ),
    ),
)
def test_should_add_every_equation_contribution_when_composing_absolute_limit(
    near_zero_guard: float,
    absolute_floors: tuple[NamedAbsoluteFloor, ...],
    dependencies: tuple[AbsoluteLimitDependency, ...],
    expected_absolute_limit: float,
) -> None:
    # Given: a near-zero-only or multi-contribution equation bound

    # When: the complete additive equation bound is derived
    result = compose_absolute_limit(
        near_zero_guard,
        absolute_floors=absolute_floors,
        dependencies=dependencies,
    )

    # Then: every present contribution is included exactly
    assert result.absolute_limit == expected_absolute_limit


@pytest.mark.parametrize(
    ("near_zero_guard", "absolute_floors", "dependencies"),
    (
        pytest.param(-1.0, (), (), id="negative-near-zero"),
        pytest.param(math.nan, (), (), id="nonfinite-near-zero"),
        pytest.param(0.0, (("", 1.0),), (), id="empty-floor-reason"),
        pytest.param(0.0, (("store_floor", -1.0),), (), id="negative-floor"),
        pytest.param(0.0, (("store_floor", math.inf),), (), id="nonfinite-floor"),
        pytest.param(0.0, (("store_floor", None),), (), id="unresolved-floor"),
        pytest.param(0.0, (), (("", 1.0, 1.0),), id="empty-source-id"),
        pytest.param(0.0, (), (("source", -1.0, 1.0),), id="negative-source-limit"),
        pytest.param(0.0, (), (("source", None, 1.0),), id="unresolved-source-limit"),
        pytest.param(0.0, (), (("source", 1.0, math.inf),), id="nonfinite-amplification"),
        pytest.param(0.0, (), (("source", 1.0, None),), id="unresolved-amplification"),
        pytest.param(0.0, (), (("source", 1.0e308, 2.0),), id="propagation-overflow"),
    ),
)
def test_should_refuse_negative_nonfinite_or_unresolved_absolute_inputs_when_composing(
    near_zero_guard: object,
    absolute_floors: object,
    dependencies: object,
) -> None:
    # Given: one composition input lacks a physical identity or finite nonnegative value

    # When: the absolute limit derivation validates every contribution
    # Then: unresolved or invalid inputs refuse instead of disappearing from the maximum
    with pytest.raises(CanonicalReferenceError):
        compose_absolute_limit(
            cast(float, near_zero_guard),
            absolute_floors=cast(tuple[NamedAbsoluteFloor, ...], absolute_floors),
            dependencies=cast(tuple[AbsoluteLimitDependency, ...], dependencies),
        )


def test_should_keep_bfloat16_allowance_exactly_zero_when_reduction_is_exact_zero() -> None:
    # Given: a zero-over-zero reduction retains unresolved kappa and explicit exact-zero state
    expected_maximum_code_distance = 2
    zero_tolerance = derive_reduction_tolerance(_trace([0.0], [0.0], 48))
    assert zero_tolerance.tensor_kappa2 is None
    assert zero_tolerance.exact_zero_reduction is True

    # When: the bf16 discrete gate is derived
    gate = derive_bfloat16_discrete_gate(
        tensor_kappa2=zero_tolerance.tensor_kappa2,
        exact_zero_reduction=zero_tolerance.exact_zero_reduction,
        reduction_extent=48,
        element_count=17,
    )

    # Then: neither a minimum mismatch fraction nor a minimum count is invented
    assert gate.allowed_fraction == 0.0
    assert gate.allowed_fraction_numerator == 0
    assert gate.allowed_fraction_denominator == 1
    assert gate.permitted_count == 0
    assert gate.tensor_kappa2 is None
    assert gate.exact_zero_reduction is True
    assert gate.maximum_non_exempt_code_distance == expected_maximum_code_distance
    assert gate.physical_reason_ids == (
        "bf16_any_mismatch_fraction",
        "bf16_non_exempt_code_distance",
    )


def test_should_refuse_bfloat16_gate_when_true_cancellation_leaves_kappa_unresolved() -> None:
    # Given: a zero signed norm with nonzero absolute terms is true cancellation
    tolerance = derive_reduction_tolerance(_trace([0.0], [1.0], 2))

    # When: the unresolved tensor condition reaches the discrete gate
    # Then: it refuses rather than treating cancellation as exact zero noise
    with pytest.raises(CanonicalReferenceError, match="requires finite tensor_kappa2"):
        derive_bfloat16_discrete_gate(
            tensor_kappa2=tolerance.tensor_kappa2,
            exact_zero_reduction=tolerance.exact_zero_reduction,
            reduction_extent=tolerance.reduction_extent,
            element_count=1,
        )


@pytest.mark.parametrize(
    (
        "reduction_extent",
        "element_count",
        "expected_fraction",
        "expected_fraction_ratio",
        "expected_count",
    ),
    (
        pytest.param(4096, 262144, 0.125, (1, 8), 32768, id="cap-edge-exact-count"),
        pytest.param(4096, 262145, 0.125, (1, 8), 32769, id="cap-edge-ceiling"),
        pytest.param(1024, 33, 0.03125, (1, 32), 2, id="fractional-count-ceiling"),
    ),
)
def test_should_derive_unclamped_ceiling_count_when_bfloat16_fraction_is_discriminating(
    reduction_extent: int,
    element_count: int,
    expected_fraction: float,
    expected_fraction_ratio: tuple[int, int],
    expected_count: int,
) -> None:
    # Given: condition one produces a mismatch fraction at or below the one-eighth cap
    expected_maximum_fraction = 0.125

    # When: the discrete count is derived without clamping
    gate = derive_bfloat16_discrete_gate(
        tensor_kappa2=1.0,
        exact_zero_reduction=False,
        reduction_extent=reduction_extent,
        element_count=element_count,
    )

    # Then: the exact fraction and mathematical ceiling are retained with all inputs
    assert gate.tensor_kappa2 == 1.0
    assert gate.reduction_extent == reduction_extent
    assert gate.element_count == element_count
    assert gate.allowed_fraction == expected_fraction
    assert (
        gate.allowed_fraction_numerator,
        gate.allowed_fraction_denominator,
    ) == expected_fraction_ratio
    assert gate.maximum_discriminating_fraction == expected_maximum_fraction
    assert gate.permitted_count == expected_count


def test_should_refuse_bfloat16_gate_when_fraction_exceeds_discriminating_cap() -> None:
    # Given: condition one and extent 4097 put the derived fraction just above one eighth

    # When: the bf16 gate reaches its strict configuration cap
    # Then: generation refuses with the stamped finding rather than clamping the count
    with pytest.raises(CanonicalReferenceError, match=r"^bf16_nondiscriminating_at_extent$"):
        derive_bfloat16_discrete_gate(
            tensor_kappa2=1.0,
            exact_zero_reduction=False,
            reduction_extent=4097,
            element_count=9,
        )


@pytest.mark.parametrize(
    ("tensor_kappa2", "exact_zero_reduction", "reduction_extent", "element_count"),
    (
        pytest.param(None, False, 1, 1, id="unresolved-kappa"),
        pytest.param(math.nan, False, 1, 1, id="nonfinite-kappa"),
        pytest.param(math.inf, False, 1, 1, id="infinite-kappa"),
        pytest.param(-1.0, False, 1, 1, id="negative-kappa"),
        pytest.param(0.0, False, 1, 1, id="zero-kappa-without-exact-state"),
        pytest.param(1.0, True, 1, 1, id="finite-kappa-with-exact-state"),
        pytest.param(1.0, False, 0, 1, id="zero-extent"),
        pytest.param(1.0, False, 1, 0, id="empty-comparison"),
    ),
)
def test_should_refuse_unresolved_or_invalid_inputs_when_bfloat16_gate_is_derived(
    tensor_kappa2: float | None,
    exact_zero_reduction: bool,
    reduction_extent: int,
    element_count: int,
) -> None:
    # Given: one bf16 derivation input is unresolved, nonfinite, negative, or empty

    # When: the discrete gate validates its complete inputs
    # Then: no partial or defaulted gate is emitted
    with pytest.raises(CanonicalReferenceError):
        derive_bfloat16_discrete_gate(
            tensor_kappa2=tensor_kappa2,
            exact_zero_reduction=exact_zero_reduction,
            reduction_extent=reduction_extent,
            element_count=element_count,
        )
