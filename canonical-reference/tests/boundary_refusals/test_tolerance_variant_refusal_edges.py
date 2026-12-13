"""Fixed-profile variant refusals: profile order, store shapes, discrete bindings and trace flag."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest

from kamerton_canonical.data_type import Float64Tensor, immutable_float64_tensor
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.kernels.tolerance_arithmetic import ToleranceProfile
from kamerton_canonical.runner.tolerance_evidence.tolerance_variants import (
    ProposedComparisonBinding,
    ToleranceEvaluationSelection,
    compare_proposed_tensor,
    proposed_tensor_allowance,
)


def _tensor(*values: float) -> Float64Tensor:
    return immutable_float64_tensor(np.asarray([values], dtype=np.float64))


_CENTER = _tensor(1.0, 2.0)
_VARIANTS: dict[ToleranceProfile, Float64Tensor] = {
    "A": _CENTER,
    "P": _CENTER,
    "F": _CENTER,
    "T": _CENTER,
}


@pytest.mark.parametrize(
    ("variants", "storage", "message"),
    [
        pytest.param(
            {"P": _CENTER, "A": _CENTER, "F": _CENTER, "T": _CENTER},
            "fp32",
            "frozen ordered set/storage",
            id="reordered-profiles",
        ),
        pytest.param(_VARIANTS, "fp16", "frozen ordered set/storage", id="fp16-storage"),
        pytest.param(
            {"A": _CENTER, "P": _tensor(1.0), "F": _CENTER, "T": _CENTER},
            "fp32",
            "variant shape/dtype differs",
            id="short-pairwise-variant",
        ),
    ],
)
def test_should_refuse_an_allowance_when_profiles_storage_or_variant_shapes_differ(
    variants: dict[ToleranceProfile, Float64Tensor], storage: str, message: str
) -> None:
    # Given: reordered profiles, an unadmitted storage type or a misshaped variant store.
    # When: the fixed-profile allowance is frozen from the same-store center.
    # Then: no allowance is frozen from an incomplete or differently typed profile set.
    with pytest.raises(CanonicalReferenceError, match=message):
        proposed_tensor_allowance(_CENTER, variants, cast(Any, storage))


@pytest.mark.parametrize(
    ("storage", "candidate", "binding", "message"),
    [
        pytest.param(
            "fp32",
            _tensor(1.0),
            ProposedComparisonBinding("logits"),
            "shape differs from frozen allowance",
            id="short-candidate",
        ),
        pytest.param(
            "fp32",
            _CENTER,
            ProposedComparisonBinding("logits", center_codes=np.zeros((1, 2), dtype=np.uint16)),
            "cannot carry BF16 code tensors",
            id="fp32-with-codes",
        ),
        pytest.param(
            "bf16",
            _CENTER,
            ProposedComparisonBinding("logits"),
            "unchanged owning discrete asset",
            id="bf16-without-asset",
        ),
    ],
)
def test_should_refuse_a_variant_comparison_when_shape_or_discrete_binding_differs(
    storage: str, candidate: Float64Tensor, binding: ProposedComparisonBinding, message: str
) -> None:
    # Given: a frozen allowance beside a misshaped candidate or a binding of the wrong kind.
    allowance = proposed_tensor_allowance(_CENTER, _VARIANTS, cast(Any, storage))
    # When: the candidate is compared under the frozen allowance.
    # Then: the comparison refuses before the numeric judge runs.
    with pytest.raises(CanonicalReferenceError, match=message):
        compare_proposed_tensor(_CENTER, _CENTER, candidate, allowance, binding)


def test_should_refuse_an_evaluation_selection_when_the_trace_flag_is_not_boolean() -> None:
    # Given: a registered profile and batch identity beside a text trace selector.
    # When: the private evaluation selection is constructed.
    # Then: only an explicit boolean can select numeric trace capture.
    with pytest.raises(CanonicalReferenceError, match="trace selection must be boolean"):
        ToleranceEvaluationSelection("A", "scen001-1a-bf16-phase-1", cast(bool, "yes"))
