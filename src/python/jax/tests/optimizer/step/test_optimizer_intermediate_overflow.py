"""CPU firing controls for native optimizer status, not numerical qualification."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from kamerton_jax._internal.optimizer_device_adapter import (
    NAN_PRESERVING_MIN_MAX,
    compile_optimizer_program,
)
from kamerton_jax.optimizer.device_program.programs import (
    _adamw_update,
    hybrid_blockwise_parameter,
)

# Derived: 64x64 = 4,096 values, the size from which XLA's CPU max and min drop NaN,
# split into sixteen 256-value q8 blocks.
_LARGE_MATRIX_SHAPE = (64, 64)
_Q8_BLOCK_COUNT = 16
_SIGNED_ZERO_CODE = 127  # Specified: the signed q8 codebook's zero entry.


@pytest.mark.parametrize(
    ("first", "second", "second_product", "epsilon", "finite_outputs"),
    (
        pytest.param(1.0, 2.0**126, 1.0 - 2.0**-24, 1.0, True, id="corrected-second-and-root"),
        pytest.param(2.0**126, 0.0, 0.5, 2.0**-20, False, id="adaptive-overflow"),
    ),
)
def test_should_refuse_intermediate_overflow_when_finite_operands_are_supplied(
    first: float,
    second: float,
    second_product: float,
    epsilon: float,
    finite_outputs: bool,
) -> None:
    # Given: 4,096 finite operands, the size from which XLA's CPU max drops NaN;
    # the second-moment case even hides overflow in finite outputs.
    shape = (4096,)
    operands = (
        jnp.full(shape, 1.0, dtype=jnp.float32),
        jnp.full(shape, 0.0, dtype=jnp.float32),
        jnp.full(shape, first, dtype=jnp.float32),
        jnp.full(shape, second, dtype=jnp.float32),
    )
    products = (
        jnp.full(shape, 0.5, dtype=jnp.float32),
        jnp.full(shape, second_product, dtype=jnp.float32),
    )
    scalars = (
        jnp.float32(0.25),
        jnp.float32(0.5),
        jnp.float32(0.5),
        jnp.float32(epsilon),
        jnp.float32(0),
    )
    assert all(np.isfinite(np.asarray(value)).all() for value in (*operands, *products, *scalars))
    # When: the actual native update evaluates the contract-defined intermediate status on CPU.
    result = jax.jit(
        lambda: _adamw_update(operands, products, scalars, apply_weight_decay=False),
        compiler_options=NAN_PRESERVING_MIN_MAX,
    )()
    # Then: neither finite final stores nor a later division may hide intermediate overflow.
    assert bool(result[-1])
    assert all(np.isfinite(np.asarray(value)).all() for value in result[:-1]) is finite_outputs


@pytest.mark.parametrize(
    ("nan_offset", "refused"),
    (
        pytest.param(0, True, id="nan-in-first-block"),
        pytest.param(4095, True, id="nan-in-last-block"),
        pytest.param(None, False, id="finite-control"),
    ),
)
def test_should_refuse_a_nan_gradient_when_a_q8_update_holds_4096_values(
    nan_offset: int | None, refused: bool
) -> None:
    # Given: a zero 64x64 q8 moment pair and a gradient with at most one NaN; at this size the
    # block-scale max cannot be relied on to carry the NaN
    gradient = np.full(_LARGE_MATRIX_SHAPE, 0.5, dtype=np.float32)
    if nan_offset is not None:
        gradient.flat[nan_offset] = np.float32(np.nan)
    operands = (
        jnp.full(_LARGE_MATRIX_SHAPE, 1.0, dtype=jnp.float32),
        jnp.asarray(gradient),
        jnp.full(_LARGE_MATRIX_SHAPE, _SIGNED_ZERO_CODE, dtype=jnp.uint8),
        jnp.zeros((_Q8_BLOCK_COUNT,), dtype=jnp.float32),
        jnp.zeros(_LARGE_MATRIX_SHAPE, dtype=jnp.uint8),
        jnp.zeros((_Q8_BLOCK_COUNT,), dtype=jnp.float32),
    )
    products = (jnp.full((1,), 0.5, dtype=jnp.float32), jnp.full((1,), 0.25, dtype=jnp.float32))
    scalars = (
        jnp.float32(0.125),
        jnp.float32(0.5),
        jnp.float32(0.25),
        jnp.float32(0.125),
        jnp.float32(0),
    )
    program = compile_optimizer_program(
        hybrid_blockwise_parameter, "cohort_address", "apply_weight_decay"
    )

    # When: the engine's compiled q8 update runs on CPU, with every value in cohort zero
    result = program(
        operands,
        products,
        scalars,
        cohort_address=(0, _LARGE_MATRIX_SHAPE[0] * _LARGE_MATRIX_SHAPE[1], 1, False),
        apply_weight_decay=False,
    )

    # Then: the pre-encode finite status refuses exactly the NaN cases
    assert bool(result[-1]) is refused
