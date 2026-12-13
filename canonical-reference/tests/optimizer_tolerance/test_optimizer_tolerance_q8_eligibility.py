"""Q8 tolerance eligibility closure at the optimizer comparison boundary."""

from dataclasses import replace

import pytest

from kamerton_canonical.data_type import immutable_float64_tensor
from kamerton_canonical.diagnostics.norm2 import upper_bound_norm2
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.state_persistence.codec import encode_first_moment
from kamerton_canonical.optimizer.tolerance.q8_tolerance import derive_q8_reconstruction_floor
from kamerton_canonical.runner.optimizer_composition.optimizer_composition import (
    validate_optimizer_state,
)
from tests.optimizer_tolerance.test_optimizer_tolerance_comparison import (
    Context,
    _compare,
    _context,
    _row,
)


@pytest.fixture(scope="module")
def q8_context() -> Context:
    return _context(q8=True)


def test_should_reject_q8_when_parameter_is_ineligible_rank_one(q8_context: Context) -> None:
    # Given: an injected q8 floor on a rank-one parameter that is not q8 eligible
    graph, optimizer, golden, asset, _bindings = q8_context
    name = "blocks.00000000.normalization_scale"
    comparison_id = f"{name}.first_moment"
    first = _row(asset.first_moments, comparison_id)
    golden_first, _golden_second = validate_optimizer_state(
        graph_configuration=graph,
        optimizer_configuration=optimizer,
        parameter_registry=golden.parameter_registry,
        optimizer_state=golden.optimizer_state,
    )
    q8 = derive_q8_reconstruction_floor(encode_first_moment(golden_first[name]))
    combined = immutable_float64_tensor(
        first.per_coordinate_absolute_limits + q8.per_coordinate_absolute_limits
    )
    injected = replace(
        first,
        per_coordinate_absolute_limits=combined,
        concrete_absolute_floor=upper_bound_norm2(combined, "ineligible injected q8 floor"),
        q8_reconstruction=q8,
        physical_reason_ids=(
            "optimizer_dependency_propagation",
            "fp32_optimizer_operation_rounding",
            "q8_data_dependent_reconstruction",
        ),
    )
    mutated = replace(
        asset,
        first_moments=tuple(injected if row is first else row for row in asset.first_moments),
    )

    # When: the ineligible q8 asset is submitted for comparison
    # Then: OPT-STATE eligibility closure rejects the injected row
    with pytest.raises(CanonicalReferenceError, match="q8 presence violates OPT-STATE eligibility"):
        _compare(q8_context, golden, asset=mutated)
