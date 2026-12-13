"""Frozen summation/store recipes, not engine comparisons or a tolerance fit."""

from collections.abc import Callable
from typing import cast

import numpy as np
import pytest

from kamerton_canonical.configuration import ModelConfiguration, WorkloadConfiguration
from kamerton_canonical.data_type import (
    DataTypeError,
    Float64Tensor,
    FloatTensor,
    NumericMode,
    immutable_float64_tensor,
    immutable_float_tensor,
    store_float_tensor,
)
from kamerton_canonical.data_type.bfloat16 import float64_from_bfloat16_bits
from kamerton_canonical.data_type.binary32 import binary32_from_bits
from kamerton_canonical.data_type.tensor import (
    _store_float_tensor,
    _store_float_tensor_bf16_ties_odd,
)
from kamerton_canonical.diagnostics.norm2 import require_empirical_center_consistency
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.kernels.graph_elementary import rms_norm, rms_norm_backward
from kamerton_canonical.kernels.graph_losses import loss_gradient
from kamerton_canonical.kernels.operators import (
    AddTraceRoute,
    LinearTraceRoute,
    NumericContext,
    RmsTraceRoute,
    add_activations,
    dense_forward,
    matrix_backward,
    matrix_multiplication,
)
from kamerton_canonical.kernels.swiglu import SwiGLUTraceRoute, swiglu_backward
from kamerton_canonical.kernels.tolerance_arithmetic import (
    TOLERANCE_PROFILES,
    ToleranceProfile,
    tolerance_dot,
    tolerance_rms_backward,
    tolerance_rms_forward,
)

_EXACT_MIDPOINT_LOWER = 0x3FC00001
_DOUBLE_ROUNDED_UPPER = 0x3FC00002


def _wide(value: object) -> Float64Tensor:
    return immutable_float64_tensor(np.asarray(value, dtype=np.float64))


def _f32(value: object) -> FloatTensor:
    return immutable_float_tensor(np.asarray(value, dtype=np.float32))


@pytest.mark.parametrize(
    ("profile", "expected"), [("A", 3), ("P", 2), ("F", 3)], ids=("ascending", "pairwise", "fused")
)
def test_should_use_fixed_order_and_odd_carry_when_dot_terms_cancel(
    profile: ToleranceProfile, expected: float
) -> None:
    # Given: adjacent pairs lose two small terms; ascending retains the final terms.
    left = _wide([[2**25, 1, -(2**25), 1, 2]])
    right = _wide([[1], [1], [1], [1], [1]])
    # When: every term is rounded at the preregistered operation.
    result = tolerance_dot(left, right, profile)
    # Then: odd pairwise carry is neither omitted nor padded with a new term.
    assert result.item() == expected


def test_should_use_exact_fma_when_dot_accumulator_is_tiny_midpoint_addend() -> None:
    # Given: the exact-FMA gate's counterexample, with the addend accumulated first.
    left = _wide([[binary32_from_bits(0x97800000), binary32_from_bits(0x3F800001)]])
    right = _wide([[1], [1.5]])
    # When: F fuses the second product with the actual incoming accumulator.
    fused = tolerance_dot(left, right, "F").astype(np.float32)
    separate = tolerance_dot(left, right, "A").astype(np.float32)
    # Then: no float64 product/add or separate-product surrogate can replace the F recipe.
    assert int(fused.view(np.uint32).item()) == _EXACT_MIDPOINT_LOWER
    assert int(separate.view(np.uint32).item()) == _DOUBLE_ROUNDED_UPPER


@pytest.mark.parametrize("profile", ("A", "P", "F"), ids=("A", "P", "F"))
def test_should_retain_selected_statistics_when_rms_forward_feeds_its_reverse(
    profile: ToleranceProfile,
) -> None:
    # Given: asymmetric finite residual, scale and incoming adjoint values.
    residual = _wide([[0.5, -1, 2], [1.5, 0.25, -0.5]])
    scale = _wide([1.25, 0.5, -1])
    gradient = _wide([[0.25, -0.5, 1], [-2, 0.5, 0.25]])
    # When: reverse consumes that variant's own FP32 stored statistic values.
    forward = tolerance_rms_forward(residual, scale, 2**-20, profile)
    first = tolerance_rms_backward(residual, scale, gradient, forward.inverse, profile)
    second = tolerance_rms_backward(residual, scale, gradient, forward.inverse, profile)
    # Then: all carriers represent FP32 values exactly and repeatability is byte exact.
    for value in (forward.mean_square, forward.inverse, forward.normalized, *first):
        np.testing.assert_array_equal(value, value.astype(np.float32).astype(np.float64))
    for left, right in zip(first, second, strict=True):
        assert left.tobytes() == right.tobytes()


@pytest.mark.parametrize("profile", TOLERANCE_PROFILES, ids=("A", "P", "F", "T"))
def test_should_refuse_selected_arithmetic_when_operands_are_malformed(
    profile: ToleranceProfile,
) -> None:
    # Given: incompatible contraction shapes and an independently nonfinite operand.
    # When: the actual selected arithmetic validates those malformed inputs.
    with pytest.raises(CanonicalReferenceError):
        # Then: neither malformed join escapes with a result or a different recipe.
        tolerance_dot(_wide([[1, 2]]), _wide([[1]]), profile)
    with pytest.raises(CanonicalReferenceError):
        tolerance_dot(_wide([[np.inf]]), _wide([[1]]), profile)


@pytest.mark.parametrize(
    "invalid", ["B", "SGR", "", True], ids=("unknown", "unregistered", "empty", "boolean")
)
def test_should_refuse_unregistered_recipe_when_numeric_context_is_constructed(
    invalid: object,
) -> None:
    # Given: an input outside the predeclared finite recipe set.
    # When: a private context is constructed with that input.
    with pytest.raises(CanonicalReferenceError):
        # Then: construction refuses independently of any observed engine result.
        NumericContext("bf16", None, cast(ToleranceProfile, invalid))


def test_should_isolate_ordinary_mode_when_no_private_profile_is_supplied() -> None:
    # Given: ordinary BF16/FP32 contexts beside a valid FP32 tolerance profile.
    bf16_context = NumericContext("bf16", None)
    fp32_context = NumericContext("fp32", None)
    fp32_profiled = NumericContext("fp32", None, "A")
    # When: contexts are inspected beside unknown mode and profile inputs.
    # Then: valid modes/profiles pass while unknown numeric_mode or profile fail closed.
    assert bf16_context.tolerance_profile is None
    assert fp32_context.tolerance_profile is None
    assert fp32_profiled.tolerance_profile == "A"
    with pytest.raises(DataTypeError, match="numeric_mode must be exactly fp32 or bf16"):
        NumericContext(cast(NumericMode, "fp16"), None, "A")
    with pytest.raises(DataTypeError, match="numeric_mode must be exactly fp32 or bf16"):
        NumericContext(cast(NumericMode, "fp16"), None)
    with pytest.raises(
        CanonicalReferenceError, match="tolerance profile must be exactly A, P, F or T"
    ):
        NumericContext("fp32", None, cast(ToleranceProfile, "B"))


@pytest.mark.parametrize(
    ("operation", "message"),
    [
        pytest.param("empty-dot", "dimensions must be positive", id="empty-contraction"),
        pytest.param("vector-rms-forward", "RMS forward shapes differ", id="vector-forward"),
        pytest.param("short-rms-backward", "RMS backward shapes differ", id="short-backward"),
    ],
)
def test_should_refuse_selected_arithmetic_when_an_operand_shape_is_empty_or_unjoined(
    operation: str, message: str
) -> None:
    # Given: an empty contraction, a vector residual, or a reverse whose retained rows are short.
    residual = _wide([[1.0, 2.0], [3.0, 4.0]])
    scale = _wide([1.0, 1.0])
    # When: the selected recipe validates its operand shapes.
    # Then: no empty or unjoined operand produces a result.
    with pytest.raises(CanonicalReferenceError, match=message):
        if operation == "empty-dot":
            tolerance_dot(_wide(np.zeros((2, 0))), _wide(np.zeros((0, 2))), "A")
        elif operation == "vector-rms-forward":
            tolerance_rms_forward(_wide([1.0, 2.0]), scale, 1e-6, "A")
        else:
            tolerance_rms_backward(residual, scale, residual, _wide([1.0]), "A")


@pytest.mark.parametrize(
    ("canonical", "baseline", "message"),
    [
        pytest.param([[1.0, 2.0]], [1.0, 2.0], "shapes must agree", id="unjoined-shapes"),
        pytest.param([0.0, 0.0], [0.0, 1.0], "zero sites disagree", id="zero-canonical"),
    ],
)
def test_should_refuse_empirical_centers_when_shape_or_zero_law_disagrees(
    canonical: object, baseline: object, message: str
) -> None:
    # Given: a canonical store and a calibration center that differ in shape or zero law.
    # When: the empirical center is checked against its canonical store.
    # Then: the disagreement is refused before any empirical RMS is calibrated.
    with pytest.raises(CanonicalReferenceError, match=message):
        require_empirical_center_consistency(_wide(canonical), _wide(baseline), "role")


def test_should_refuse_profile_t_when_binary32_kernels_or_fp32_ties_odd_are_called() -> None:
    # Given: valid binary64 operands routed to binary32 tolerance kernels or FP32 ties-to-odd.
    residual = _wide([[1.0, 2.0]])
    midpoint = _wide([[1.0 + 1.0 / 256.0]])
    scale = _wide([1.0, 1.0])
    public_store = cast(Callable[..., FloatTensor], store_float_tensor)
    # When: profile T enters binary32-only helpers or ties-to-odd enters FP32/public storage.
    # Then: every misused boundary fails closed without silent fallback.
    with pytest.raises(CanonicalReferenceError, match="binary32 reductions"):
        tolerance_dot(residual, _wide([[1.0], [1.0]]), "T")
    with pytest.raises(CanonicalReferenceError, match="binary32 reductions"):
        tolerance_rms_forward(residual, scale, 1e-6, "T")
    with pytest.raises(CanonicalReferenceError, match="binary32 reductions"):
        tolerance_rms_backward(residual, scale, residual, _wide([1.0]), "T")
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        public_store(midpoint, "bf16", tie_to_odd=True)
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        public_store(midpoint, "bf16", tie_to_odd="false")
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        public_store(midpoint, "bf16", tie_to_odd=1)
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        public_store(midpoint, "bf16", tie_to_odd=None)
    with pytest.raises(DataTypeError, match="tie_to_odd"):
        _store_float_tensor_bf16_ties_odd(residual, "fp32")
    with pytest.raises(DataTypeError, match="tie_to_odd"):
        _store_float_tensor(residual, "bf16", tie_to_odd=cast(bool, 1))
    with pytest.raises(DataTypeError, match="tie_to_odd"):
        _store_float_tensor(residual, "bf16", tie_to_odd=cast(bool, "false"))
    with pytest.raises(DataTypeError, match="tie_to_odd"):
        _store_float_tensor(residual, "bf16", tie_to_odd=cast(bool, None))
    assert float(store_float_tensor(midpoint, "bf16").item()) == float64_from_bfloat16_bits(0x3F80)
    assert float(
        _store_float_tensor_bf16_ties_odd(midpoint, "bf16").item()
    ) == float64_from_bfloat16_bits(0x3F81)


def test_should_flip_exact_halfway_ties_only_at_bf16_gemm_stores_when_profile_t_runs() -> None:
    # Given: exact BF16 inputs whose binary64 outputs land on exact halfway ties (and a non-tie).
    ctx_h2, ctx_t = NumericContext("bf16", None), NumericContext("bf16", None, "T")
    fp32_h2, fp32_t = NumericContext("fp32", None), NumericContext("fp32", None, "T")
    rne_one, odd_one = float64_from_bfloat16_bits(0x3F80), float64_from_bfloat16_bits(0x3F81)
    rne_1p5 = float64_from_bfloat16_bits(0x3FC2)
    tie_pair, non_tie = _f32([[1.0, 2.0**-8]]), _f32([[1.0, 2.0**-9]])
    ones_col = _f32([[1.0, 1.0]])
    # When: BF16 GEMM stores run under H2 vs T beside FP32 GEMM and non-GEMM BF16 operators.
    mm_h2 = matrix_multiplication(tie_pair, ones_col, ctx_h2, "mm")
    mm_t = matrix_multiplication(tie_pair, ones_col, ctx_t, "mm")
    mm_nontie = matrix_multiplication(non_tie, ones_col, ctx_t, "mm")
    mm_fp32_h2 = matrix_multiplication(tie_pair, ones_col, fp32_h2, "mm")
    mm_fp32_t = matrix_multiplication(tie_pair, ones_col, fp32_t, "mm")
    bwd_h2_in, bwd_h2_w = matrix_backward(
        _f32([[1.0]]), _f32([[1.0], [1.0]]), tie_pair, ctx_h2, LinearTraceRoute("mm")
    )
    bwd_t_in, bwd_t_w = matrix_backward(
        _f32([[1.0]]), _f32([[1.0], [1.0]]), tie_pair, ctx_t, LinearTraceRoute("mm")
    )
    dense_h2 = dense_forward(
        _f32([[1.0]]), _f32([[1.0]]), _f32([2.0**-8]), ctx_h2, LinearTraceRoute("dense")
    )
    dense_t = dense_forward(
        _f32([[1.0]]), _f32([[1.0]]), _f32([2.0**-8]), ctx_t, LinearTraceRoute("dense")
    )
    # Then: ONLY BF16 GEMM output stores flip exact ties; non-ties and FP32 stay identical to H2.
    assert float(mm_h2.item()) == rne_one and float(mm_t.item()) == odd_one
    assert float(mm_nontie.item()) == rne_one
    assert mm_fp32_t.tobytes() == mm_fp32_h2.tobytes()
    assert float(bwd_h2_in.item()) == rne_one and float(bwd_t_in.item()) == odd_one
    assert bwd_t_w.tobytes() == bwd_h2_w.tobytes()
    assert float(dense_h2.item()) == rne_one and float(dense_t.item()) == odd_one
    # And non-GEMM BF16 operators keep RNE even on exact BF16 halfway ties.
    added = add_activations(_f32([[1.0]]), _f32([[2.0**-8]]), ctx_t, AddTraceRoute("add", "add"))
    rms_out, _ = rms_norm(
        _f32([[1.5, 1.5]]),
        _f32([2.0 + 2.0**-6, 2.0 + 2.0**-6]),
        1.75,
        context=ctx_t,
        route=RmsTraceRoute("rms", retain_cache=False),
    )
    _, rms_cache = rms_norm(
        _f32([[1.0, -1.0]]),
        _f32([2.0 + 2.0**-6, 2.0 + 2.0**-6]),
        3.0,
        context=ctx_t,
        route=RmsTraceRoute("rms_bwd", retain_cache=True),
    )
    assert rms_cache is not None
    rms_bwd_in, _ = rms_norm_backward(_f32([[1.5, 1.5]]), rms_cache, ctx_t, "rms_bwd")
    swi_bwd = swiglu_backward(
        _f32([[1.5]]), _f32([[0.0]]), _f32([[2.0 + 2.0**-6]]), ctx_t, SwiGLUTraceRoute("swi")
    )
    cfg = ModelConfiguration(
        input_width=1,
        model_width=2,
        intermediate_width=2,
        block_count=1,
        output_width=2,
        rms_epsilon=1e-6,
        output_bias=False,
    )
    _, loss_grad = loss_gradient(
        cfg,
        WorkloadConfiguration(batch_size=1, loss_identity="mean_squared_error"),
        _f32([[1.0, 0.0]]),
        _f32([[-(2.0**-8), 0.0]]),
        ctx_t,
    )
    assert float(added.item()) == rne_one
    assert float(rms_out[0, 0]) == rne_1p5 and float(rms_bwd_in[0, 0]) == rne_1p5
    assert float(swi_bwd.gate_gradient.item()) == rne_1p5
    assert float(loss_grad[0, 0]) == rne_one
