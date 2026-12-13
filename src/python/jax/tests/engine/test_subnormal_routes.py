"""Native BF16 subnormal controls; CPU collection is never qualification."""

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
import pytest
import rfc8785
from kamerton_python_shared.capability.compiler_emission import capture_emitted_files

from kamerton_jax._internal import jax_backend
from kamerton_jax._internal.capability_runtime import observe_runtime_device
from kamerton_jax.data_type import ElementDataType, NormalizedLayoutTransform
from kamerton_jax.engine._differentiable_graph import _projection
from kamerton_jax.engine._graph_numeric_route import GraphNumericRoute
from kamerton_jax.kernels.matrix import _BFLOAT16_GEMM_TILE_EXTENT
from kamerton_jax.optimizer.device_program.programs import flushes_subnormal_floats

_XLA_GPU_GEMM_REWRITE_SIZE_THRESHOLD = 100
_BF16_FORWARD_ROUTE = GraphNumericRoute(ElementDataType.BF16)
_BF16_GRAD_ROUTE = GraphNumericRoute(ElementDataType.BF16, framework_gradient_derivation=True)


def _live_forward_projection(left: jax.Array, right: jax.Array) -> tuple[jax.Array, jax.Array]:
    return _projection(_BF16_FORWARD_ROUTE, left, right.astype(jnp.float32))


def _live_jax_grad_input_gradient(
    upstream: jax.Array,
    weight: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    dummy_input = jnp.zeros_like(upstream)
    _output, pullback = jax.vjp(
        lambda activation, master_weight: _projection(_BF16_GRAD_ROUTE, activation, master_weight)[
            0
        ],
        dummy_input,
        weight.astype(jnp.float32),
    )
    input_gradient, _weight_gradient = pullback(upstream)
    return input_gradient, jnp.all(jnp.isfinite(input_gradient))


def _live_jax_grad_weight_gradient(
    upstream: jax.Array,
    activation: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    dummy_weight = jnp.zeros(upstream.shape, dtype=jnp.float32)
    _output, pullback = jax.vjp(
        lambda act, master_weight: _projection(_BF16_GRAD_ROUTE, act, master_weight)[0],
        activation,
        dummy_weight,
    )
    _input_gradient, weight_gradient = pullback(upstream)
    return weight_gradient, jnp.all(jnp.isfinite(weight_gradient))


# IEEE-754 BF16 and binary32 share an 8-bit biased exponent (bias 127), so the smallest
# positive normal value in both formats is 2^-126 (~1.17549435e-38): stored magnitude
# 0x0080 (BF16) and 0x0080_0000 (FP32). Strictly subnormal values satisfy 0 < |x| < 2^-126.
_BF16_SIGN_MASK = 0x8000
_BF16_MAGNITUDE_MASK = 0x7FFF
_BF16_SMALLEST_NORMAL_WORD = 0x0080
_FP32_SIGN_MASK = 0x8000_0000
_FP32_MAGNITUDE_MASK = 0x7FFF_FFFF
_FP32_SMALLEST_NORMAL_WORD = 0x0080_0000

type _StoredWordArray = npt.NDArray[np.uint16] | npt.NDArray[np.uint32]


def _assert_subnormal_route_stored_words(
    actual_words: _StoredWordArray,
    expected_words: _StoredWordArray,
    result_dtype: Literal["bf16", "fp32"],
    *,
    route_flushes_subnormals: bool,
) -> None:
    """Require bit-exact stored words, or uniform all-or-nothing flush when declared.

    When ``route_flushes_subnormals`` is False, every element must match ``expected_words`` bit
    for bit. When ``route_flushes_subnormals`` is True, either every element matches
    ``expected_words`` bit for bit, or all strictly subnormal entries (0 < |x| < 2^-126) are
    uniformly flushed to zero (preserving each subnormal's sign bit, or all to +0) while every
    non-subnormal entry stays bit-exact. Mixed partial flushing across subnormals is rejected.
    """
    expected_dtype = np.dtype(np.uint16 if result_dtype == "bf16" else np.uint32)
    assert actual_words.dtype == expected_dtype
    assert expected_words.dtype == expected_dtype
    assert actual_words.shape == expected_words.shape
    if np.array_equal(actual_words, expected_words):
        return
    if not route_flushes_subnormals:
        pytest.fail(
            f"unexpected {result_dtype} stored words on a route declaring preserved subnormals: "
            f"actual unique={sorted({int(word) for word in actual_words.flat})}, "
            f"expected unique={sorted({int(word) for word in expected_words.flat})}"
        )
    if result_dtype == "bf16":
        magnitudes = np.bitwise_and(expected_words, _BF16_MAGNITUDE_MASK)
        strictly_subnormal = np.logical_and(magnitudes > 0, magnitudes < _BF16_SMALLEST_NORMAL_WORD)
        expected_signed_zero = np.where(
            strictly_subnormal,
            np.bitwise_and(expected_words, np.uint16(_BF16_SIGN_MASK)),
            expected_words,
        )
        expected_positive_zero = np.where(strictly_subnormal, np.uint16(0), expected_words)
    else:
        magnitudes = np.bitwise_and(expected_words, _FP32_MAGNITUDE_MASK)
        strictly_subnormal = np.logical_and(magnitudes > 0, magnitudes < _FP32_SMALLEST_NORMAL_WORD)
        expected_signed_zero = np.where(
            strictly_subnormal,
            np.bitwise_and(expected_words, np.uint32(_FP32_SIGN_MASK)),
            expected_words,
        )
        expected_positive_zero = np.where(strictly_subnormal, np.uint32(0), expected_words)
    matches_uniform_flush = np.array_equal(actual_words, expected_signed_zero) or np.array_equal(
        actual_words, expected_positive_zero
    )
    assert bool(np.any(strictly_subnormal)) and matches_uniform_flush, (
        f"unexpected {result_dtype} stored words: "
        f"actual unique={sorted({int(word) for word in actual_words.flat})}, "
        f"expected unique={sorted({int(word) for word in expected_words.flat})} "
        "(uniform zero flush is accepted only across strictly subnormal entries, "
        "0 < |x| < 2^-126, when the route declares flushing)"
    )


def _diagonal_words(
    result_dtype: Literal["bf16", "fp32"],
    first: int,
    second: int,
) -> _StoredWordArray:
    if result_dtype == "bf16":
        return np.array([[first, 0], [0, second]], dtype=np.uint16)
    return np.array([[first, 0], [0, second]], dtype=np.uint32)


@dataclass(frozen=True, slots=True)
class SubnormalControl:
    """Exact stored-word stimulus and one-term product, not a tolerance or golden."""

    left_word: int
    right_word: int
    expected_word: int


class WhenSubnormalZeroGuardValidatesStoredWords:
    @pytest.mark.parametrize(
        "result_dtype,ordinary_word",
        (
            pytest.param("bf16", 0x3F80, id="bf16-one"),
            pytest.param("bf16", 0x0080, id="bf16-smallest-positive-normal"),
            pytest.param("bf16", 0x8080, id="bf16-smallest-negative-normal"),
            pytest.param("fp32", 0x3F80_0000, id="fp32-one"),
            pytest.param("fp32", 0x0080_0000, id="fp32-smallest-positive-normal"),
            pytest.param("fp32", 0x8080_0000, id="fp32-smallest-negative-normal"),
        ),
    )
    def should_reject_zero_when_expected_stored_value_is_normal(
        self,
        result_dtype: Literal["bf16", "fp32"],
        ordinary_word: int,
    ) -> None:
        # Given: an expected matrix of ordinary normal values (|x| >= 2^-126) and a planted actual
        # output that flushes those ordinary values to zero on a flushing route.
        expected = _diagonal_words(result_dtype, ordinary_word, ordinary_word)
        planted_zero = _diagonal_words(result_dtype, 0, 0)
        # When: the subnormal zero guard evaluates the planted zero output with flushing enabled.
        with pytest.raises(AssertionError) as error:
            _assert_subnormal_route_stored_words(
                planted_zero,
                expected,
                result_dtype,
                route_flushes_subnormals=flushes_subnormal_floats("cpu"),
            )
        # Then: zero in place of any ordinary normal value still fails.
        assert flushes_subnormal_floats("cpu") is True
        assert "strictly subnormal" in str(error.value)

    @pytest.mark.parametrize(
        "result_dtype,normal_word,subnormal_word",
        (
            pytest.param("bf16", 0x0080, 0x007F, id="bf16-boundary-normal-and-max-subnormal"),
            pytest.param(
                "fp32", 0x0080_0000, 0x007F_FFFF, id="fp32-boundary-normal-and-max-subnormal"
            ),
        ),
    )
    def should_allow_zero_only_at_subnormal_entries_and_reject_zero_at_normal_entries(
        self,
        result_dtype: Literal["bf16", "fp32"],
        normal_word: int,
        subnormal_word: int,
    ) -> None:
        # Given: a matrix containing both an ordinary normal entry (2^-126) and the largest
        # strictly subnormal entry (just below 2^-126) on a route declaring flush-to-zero.
        expected = _diagonal_words(result_dtype, normal_word, subnormal_word)
        flushed_subnormal_only = _diagonal_words(result_dtype, normal_word, 0)
        planted_zero_normal = _diagonal_words(result_dtype, 0, subnormal_word)
        route_flushes = flushes_subnormal_floats("cpu")
        # When: exact words and subnormal-only flushing are validated, then normal zeroing is run.
        _assert_subnormal_route_stored_words(
            expected, expected, result_dtype, route_flushes_subnormals=route_flushes
        )
        _assert_subnormal_route_stored_words(
            flushed_subnormal_only, expected, result_dtype, route_flushes_subnormals=route_flushes
        )
        with pytest.raises(AssertionError) as error:
            _assert_subnormal_route_stored_words(
                planted_zero_normal, expected, result_dtype, route_flushes_subnormals=route_flushes
            )
        # Then: zeroing the ordinary normal entry fails even when a subnormal is also present.
        assert "strictly subnormal" in str(error.value)

    @pytest.mark.parametrize(
        "result_dtype,subnormal_word,wrong_word",
        (
            pytest.param("bf16", 0x0001, 0x0002, id="bf16-subnormal-wrong-or-partial"),
            pytest.param("fp32", 0x0001_0000, 0x0002_0000, id="fp32-subnormal-wrong-or-partial"),
        ),
    )
    def should_reject_corrupted_or_partially_flushed_subnormal_words(
        self,
        result_dtype: Literal["bf16", "fp32"],
        subnormal_word: int,
        wrong_word: int,
    ) -> None:
        # Given: an expected diagonal matrix of strictly subnormal words on a flushing route.
        expected = _diagonal_words(result_dtype, subnormal_word, subnormal_word)
        flushed_all = _diagonal_words(result_dtype, 0, 0)
        wrong_actual = _diagonal_words(result_dtype, wrong_word, wrong_word)
        partial_flush = _diagonal_words(result_dtype, subnormal_word, 0)
        route_flushes = flushes_subnormal_floats("cpu")
        # When: exact, uniformly flushed, wrong-word, and partially flushed outputs are checked.
        _assert_subnormal_route_stored_words(
            expected, expected, result_dtype, route_flushes_subnormals=route_flushes
        )
        _assert_subnormal_route_stored_words(
            flushed_all, expected, result_dtype, route_flushes_subnormals=route_flushes
        )
        with pytest.raises(AssertionError) as wrong_error:
            _assert_subnormal_route_stored_words(
                wrong_actual, expected, result_dtype, route_flushes_subnormals=route_flushes
            )
        with pytest.raises(AssertionError) as partial_error:
            _assert_subnormal_route_stored_words(
                partial_flush, expected, result_dtype, route_flushes_subnormals=route_flushes
            )
        # Then: wrong subnormal bits and partial flushing both fail.
        assert "strictly subnormal" in str(wrong_error.value)
        assert "strictly subnormal" in str(partial_error.value)

    @pytest.mark.parametrize(
        "result_dtype,positive_subnormal,negative_subnormal,negative_zero",
        (
            pytest.param(
                "bf16",
                0x0001,
                0x8001,
                0x8000,
                id="bf16-negative-subnormal-signed-zero-and-preserved-route",
            ),
            pytest.param(
                "fp32",
                0x0001_0000,
                0x8001_0000,
                0x8000_0000,
                id="fp32-negative-subnormal-signed-zero-and-preserved-route",
            ),
        ),
    )
    def should_handle_negative_subnormals_and_reject_flushing_on_preserved_routes(
        self,
        result_dtype: Literal["bf16", "fp32"],
        positive_subnormal: int,
        negative_subnormal: int,
        negative_zero: int,
    ) -> None:
        # Given: negative and positive strictly subnormal controls and the engine's platform
        # flush declaration (True on cpu, False on rocm/gpu).
        expected_negative = _diagonal_words(result_dtype, negative_subnormal, negative_subnormal)
        expected_positive = _diagonal_words(result_dtype, positive_subnormal, positive_subnormal)
        flushed_negative_zero = _diagonal_words(result_dtype, negative_zero, negative_zero)
        flushed_positive_zero = _diagonal_words(result_dtype, 0, 0)
        # When: flushing routes accept -0 or +0 for negative subnormals, reject -0 for positive
        # subnormals, and preserved routes reject any flushed zero.
        _assert_subnormal_route_stored_words(
            flushed_negative_zero,
            expected_negative,
            result_dtype,
            route_flushes_subnormals=flushes_subnormal_floats("cpu"),
        )
        _assert_subnormal_route_stored_words(
            flushed_positive_zero,
            expected_negative,
            result_dtype,
            route_flushes_subnormals=flushes_subnormal_floats("cpu"),
        )
        with pytest.raises(AssertionError) as wrong_sign_error:
            _assert_subnormal_route_stored_words(
                flushed_negative_zero,
                expected_positive,
                result_dtype,
                route_flushes_subnormals=flushes_subnormal_floats("cpu"),
            )
        with pytest.raises(pytest.fail.Exception) as rocm_positive_error:
            _assert_subnormal_route_stored_words(
                flushed_positive_zero,
                expected_positive,
                result_dtype,
                route_flushes_subnormals=flushes_subnormal_floats("rocm"),
            )
        with pytest.raises(pytest.fail.Exception) as rocm_negative_error:
            _assert_subnormal_route_stored_words(
                flushed_negative_zero,
                expected_negative,
                result_dtype,
                route_flushes_subnormals=flushes_subnormal_floats("gpu"),
            )
        # Then: negative zero is accepted only for negative subnormals on a flushing route, and
        # routes that declare preserved subnormals reject flushing outright.
        assert flushes_subnormal_floats("rocm") is False
        assert flushes_subnormal_floats("gpu") is False
        assert "strictly subnormal" in str(wrong_sign_error.value)
        assert "preserved subnormals" in str(rocm_positive_error.value)
        assert "preserved subnormals" in str(rocm_negative_error.value)


@pytest.mark.rocm
class WhenBfloat16MatrixRoutesHandleFiniteSubnormals:
    @pytest.mark.parametrize(
        "operation,result_dtype",
        (
            pytest.param(
                _live_forward_projection,
                "bf16",
                id="production-forward-projection",
            ),
            pytest.param(
                _live_jax_grad_input_gradient,
                "bf16",
                id="jax-grad-input-gradient",
            ),
            pytest.param(
                _live_jax_grad_weight_gradient,
                "fp32",
                id="jax-grad-weight-gradient",
            ),
        ),
    )
    @pytest.mark.parametrize(
        "control",
        (
            pytest.param(
                SubnormalControl(0x0001, 0x3F80, 0x0001),
                id="finite-subnormal-input-times-one",
            ),
            pytest.param(
                SubnormalControl(0x8001, 0x3F80, 0x8001),
                id="negative-finite-subnormal-input-times-one",
            ),
            pytest.param(
                SubnormalControl(0x0080, 0x3F00, 0x0040),
                id="normal-inputs-produce-finite-subnormal",
            ),
        ),
    )
    @pytest.mark.xfail(
        strict=True,
        raises=pytest.fail.Exception,
        reason=(
            "The ROCm BF16 matrix route flushes subnormal inputs and results to zero, "
            "but the declared platform policy expects these tiny nonzero values to survive."
        ),
    )
    def should_honor_the_declared_subnormal_policy_on_the_actual_own_device_route(
        self,
        operation: Callable[[jax.Array, jax.Array], tuple[jax.Array, jax.Array]],
        result_dtype: Literal["bf16", "fp32"],
        control: SubnormalControl,
        tmp_path: Path,
    ) -> None:
        # Given: exact BF16 diagonal operands with one nonzero term per reduction.
        # Tile extent/threshold come from the existing producer, not a new tuning recipe.
        device = jax.devices("gpu")[0]
        extent = _BFLOAT16_GEMM_TILE_EXTENT
        left_words = np.zeros((extent, extent), dtype=np.uint16)
        right_words = np.zeros_like(left_words)
        np.fill_diagonal(left_words, control.left_word)
        np.fill_diagonal(right_words, control.right_word)
        left = jax.device_put(left_words.view(jnp.bfloat16), device)
        right = jax.device_put(right_words.view(jnp.bfloat16), device)
        anchor = jax_backend.admit_array(left, NormalizedLayoutTransform.identity(2))
        observed_device = observe_runtime_device(anchor)
        dump = tmp_path / "own-compiler-dump"
        dump.mkdir()
        options: dict[str, str | bool | int] = {
            "xla_dump_to": str(dump),
            "xla_gpu_gemm_rewrite_size_threshold": _XLA_GPU_GEMM_REWRITE_SIZE_THRESHOLD,
        }
        # When: the actual existing producer callable compiles, executes and synchronizes.
        compiled = jax.jit(operation, compiler_options=options).lower(left, right).compile()
        result, finite = compiled(left, right)
        result.block_until_ready()
        compiler_text = compiled.as_text()
        assert type(compiler_text) is str and compiler_text
        files = capture_emitted_files(dump, len(compiler_text.encode("utf-8")))
        actual_words: _StoredWordArray
        expected_preserved: _StoredWordArray
        if result_dtype == "bf16":
            actual_words = np.asarray(result).view(np.uint16)
            expected_preserved = np.zeros((extent, extent), dtype=np.uint16)
            np.fill_diagonal(expected_preserved, control.expected_word)
        else:
            actual_words = np.asarray(result).view(np.uint32)
            expected_preserved = np.zeros((extent, extent), dtype=np.uint32)
            np.fill_diagonal(expected_preserved, control.expected_word << 16)
        (tmp_path / "actual-stores.bin").write_bytes(actual_words.tobytes())
        (tmp_path / "executed-program.txt").write_text(compiler_text, encoding="utf-8")
        (tmp_path / "OWN-SUBNORMAL-OBSERVATION.json").write_bytes(
            rfc8785.dumps(
                {
                    "scope": "own_executed_operator_not_whole_route_acceptance",
                    "operation": operation.__name__,
                    "runtime_version": jax.__version__,
                    "actual_platform": device.platform,
                    "actual_device_id": str(device.id),
                    "actual_target_identity": observed_device.target_identity_value,
                    "result_dtype": str(result.dtype),
                    "shape": [str(extent), str(extent)],
                    "compiler_options": options,
                    "executed_program_sha256": hashlib.sha256(
                        compiler_text.encode("utf-8")
                    ).hexdigest(),
                    "actual_stores_sha256": hashlib.sha256(actual_words.tobytes()).hexdigest(),
                    "emitted_files": [
                        {
                            "name": file.name,
                            "sha256": file.sha256,
                            "byte_count": str(len(file.payload)),
                        }
                        for file in files
                    ],
                }
            )
        )
        # Then: stored words must match the exact finite subnormal, allowing uniform zero flush
        # only when flushes_subnormal_floats(device.platform) declares that the route flushes.
        assert left.devices() == right.devices() == result.devices() == {device}
        assert observe_runtime_device(anchor) == observed_device
        assert result.dtype == (jnp.bfloat16 if result_dtype == "bf16" else jnp.float32)
        assert bool(jax.device_get(finite))
        assert 0 < (control.expected_word & _BF16_MAGNITUDE_MASK) < _BF16_SMALLEST_NORMAL_WORD
        _assert_subnormal_route_stored_words(
            actual_words,
            expected_preserved,
            result_dtype,
            route_flushes_subnormals=flushes_subnormal_floats(device.platform),
        )
