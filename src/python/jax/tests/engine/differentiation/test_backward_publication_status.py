"""Finite-status batching checks actual copies without claiming a failed backward cache."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from engine.graph_test_support import (
    assert_complete_backward,
    graph_configuration,
    graph_input,
    graph_target,
    initialize_graph_for_test,
)
from kamerton_jax._internal import jax_backend
from kamerton_jax.data_type import NormalizedLayoutTransform
from kamerton_jax.engine import (
    GraphBackwardError,
    GraphBackwardErrorCode,
    backward_with_jax_grad,
    forward,
)
from kamerton_jax.engine.cache.activation_cache import _retained_views


def test_should_name_the_failed_gradient_when_a_copied_output_is_nonfinite(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a real CPU backward request and a copy fault in its last parameter gradient.
    configuration = graph_configuration()
    configuration = replace(
        configuration,
        execution_configuration=replace(
            configuration.execution_configuration,
            backend_id="cpu_jax",
            target_id="cpu",
            device_id="cpu",
        ),
    )
    anchor = jax_backend.admit_array(
        jax.device_put(np.zeros((1,), dtype=np.float32), jax.devices("cpu")[0]),
        NormalizedLayoutTransform.identity(1),
    )
    registry = initialize_graph_for_test(configuration, anchor)
    produced = forward(configuration, registry, graph_input(anchor), batch_identity="copy_fault")
    target = graph_target("mean_squared_error", anchor)
    arguments = (configuration, registry, produced, target)
    copies = 0
    fresh_device_copy = jax_backend.fresh_device_copy

    def copy_with_fault(array: object) -> jax.Array:
        nonlocal copies
        copied = fresh_device_copy(array)
        copies += 1
        if copies == len(registry) + 2:
            return jnp.full_like(copied, jnp.nan)
        return copied

    # When: the real retained reverse passes its own status, but its publication copy fails.
    with monkeypatch.context() as context:
        context.setattr(jax_backend, "fresh_device_copy", copy_with_fault)
        with pytest.raises(GraphBackwardError) as refusal:
            backward_with_jax_grad(*arguments)
    retry = backward_with_jax_grad(*arguments)

    # Then: the existing role-specific publication error survives, and the same cache can retry.
    assert refusal.value.code is GraphBackwardErrorCode.RESULT_PUBLICATION_FAILED
    assert str(refusal.value.__cause__) == (
        f"gradient {registry.entries[-1].name.canonical_name} failed publication authentication"
    )
    borrowed = (
        *(entry.tensor_view for entry in registry),
        *_retained_views(produced.activation_cache),
        target,
    )
    assert_complete_backward(retry, registry, borrowed)
