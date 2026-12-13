"""Compound SwiGLU shape refusal and optional reverse-trace dependency boundaries."""

import numpy as np
import pytest

from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.kernels import swiglu_backward, swiglu_forward
from kamerton_canonical.kernels.numeric_trace import NumericTraceRecorder
from kamerton_canonical.kernels.operators import NumericContext
from kamerton_canonical.kernels.swiglu import SwiGLUTraceRoute


@pytest.mark.parametrize("direction", ("forward", "backward"), ids=("forward", "backward"))
def test_should_refuse_swiglu_when_nonempty_operand_shapes_differ(direction: str) -> None:
    # Given: individually valid binary32 matrices with incompatible compound-operation shapes
    up = np.asarray([[2.0, -4.0]], dtype=np.float32)
    gate = np.asarray([[0.0]], dtype=np.float32)
    gradient = np.asarray([[3.0, 2.0]], dtype=np.float32)
    snapshots = tuple(value.copy() for value in (up, gate, gradient))
    recorder = NumericTraceRecorder()
    context = NumericContext("fp32", recorder)
    route = SwiGLUTraceRoute("boundary.swiglu")

    # When: forward or reverse admits the complete operand shape tuple
    # Then: shape refusal precedes every store and leaves each caller-owned operand untouched
    with pytest.raises(CanonicalReferenceError, match="operand shapes must match exactly"):
        if direction == "forward":
            swiglu_forward(up, gate, context, route)
        else:
            swiglu_backward(up, gate, gradient, context, route)
    assert recorder.freeze().stores == ()
    for value, snapshot in zip((up, gate, gradient), snapshots, strict=True):
        np.testing.assert_array_equal(value, snapshot)


def test_should_retain_local_reverse_trace_when_the_optional_upstream_site_is_absent() -> None:
    # Given: zero gates whose exact sigmoid derivative makes the two branch values hand-checkable
    up = np.asarray([[2.0, -4.0]], dtype=np.float32)
    gate = np.asarray([[0.0, 0.0]], dtype=np.float32)
    gradient = np.asarray([[3.0, 2.0]], dtype=np.float32)
    recorder = NumericTraceRecorder()

    # When: a traced compound reverse call omits only its optional external gradient-source site
    result = swiglu_backward(
        up, gate, gradient, NumericContext("fp32", recorder), SwiGLUTraceRoute("boundary.swiglu")
    )
    trace = recorder.freeze()

    # Then: both exact branch stores and local elementary evidence survive without invented edges
    np.testing.assert_array_equal(result.up_projection_gradient, np.zeros_like(up))
    np.testing.assert_array_equal(result.gate_gradient, np.asarray([[3.0, -4.0]], dtype=np.float32))
    assert tuple(store.site for store in trace.stores) == (
        "boundary.swiglu.up_gradient",
        "boundary.swiglu.gate_gradient",
    )
    assert trace.elementary_functions
    assert all(
        edge.physical_reason_id not in ("product_dependency", "silu_backward_dependency")
        for edge in trace.analytic_dependencies
    )
    assert not np.shares_memory(result.up_projection_gradient, up)
    assert not np.shares_memory(result.gate_gradient, gate)
