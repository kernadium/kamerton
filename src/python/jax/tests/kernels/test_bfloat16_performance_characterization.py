"""Own ordinary BF16 contraction characterization, not whole-route qualification."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from engine.graph_test_support import require_rocm_anchor

from kamerton_jax._internal import jax_backend
from kamerton_jax.data_type import ElementDataType
from kamerton_jax.engine._differentiable_graph import _projection
from kamerton_jax.engine._graph_numeric_route import GraphNumericRoute


@pytest.mark.rocm
def test_should_disclose_subnormal_flush_when_the_owned_bfloat16_projection_executes() -> None:
    # Given: physical BF16 transport of the minimum subnormal beside an ordinary one.
    anchor = require_rocm_anchor()
    device = next(iter(jax_backend.logical_array(anchor).devices()))
    # Compile-target: one existing 16-lane graph tile on this named gfx1151 target.
    extent = 16
    left_words = np.zeros((extent, extent), dtype=np.uint16)
    right_words = np.zeros_like(left_words)
    left_words[0, 0], left_words[1, 0], right_words[0, 0] = 0x0001, 0x3F80, 0x3F80
    left = jax.lax.bitcast_convert_type(jax.device_put(left_words, device), jnp.bfloat16)
    right = jax.lax.bitcast_convert_type(jax.device_put(right_words, device), jnp.bfloat16)
    np.testing.assert_array_equal(np.asarray(left).view(np.uint16), left_words)
    np.testing.assert_array_equal(np.asarray(right).view(np.uint16), right_words)
    # When: this engine's existing ordinary graph contraction runs and completes.
    route = GraphNumericRoute(ElementDataType.BF16)
    compiled = jax.jit(
        lambda left_arr, right_arr: _projection(route, left_arr, right_arr.astype(jnp.float32)),
        compiler_options={"xla_gpu_gemm_rewrite_size_threshold": 100},
    )
    output, finite = compiled(left, right)
    output.block_until_ready()
    words = np.asarray(output).view(np.uint16)
    # Then: actual FTZ is distinguished from transport corruption or skipped all-zero work.
    assert bool(finite)
    assert int(words[0, 0]) == 0x0000
    assert int(words[1, 0]) == 0x3F80
    assert output.dtype == jnp.bfloat16
    print(
        {
            "left_subnormal": int(left_words[0, 0]),
            "result_subnormal": int(words[0, 0]),
            "result_normal": int(words[1, 0]),
            "device": str(device),
        }
    )
