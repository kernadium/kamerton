"""Reference-counted release and one-use custody checks for JAX ActivationCache."""

from __future__ import annotations

import gc
import weakref
from dataclasses import replace

import numpy as np
import pytest
from kamerton_canonical.configuration import ConfigurationRecord

from engine.graph_test_support import (
    graph_configuration,
    graph_input,
    graph_target,
    initialize_graph_for_test,
)
from kamerton_jax import kernels
from kamerton_jax._internal import jax_backend
from kamerton_jax._internal.execution_device import CPU_DEVICE, select_execution_device
from kamerton_jax.engine import backward, forward


def _cpu_graph_configuration() -> ConfigurationRecord:
    base = graph_configuration(compute_dtype="bf16")
    return replace(
        base,
        execution_configuration=replace(
            base.execution_configuration,
            target_id="cpu",
            backend_id="cpu_jax",
            device_id="cpu",
            configuration_id="jax_grad",
        ),
    )


def test_should_release_activation_cache_by_refcount_when_cyclic_gc_is_disabled() -> None:
    # Given: a complete CPU forward+backward step under disabled cyclic garbage collection.
    select_execution_device(CPU_DEVICE)
    configuration = _cpu_graph_configuration()
    anchor = jax_backend.admit_host_array(np.asarray([0.0], dtype=np.float32))
    parameters = initialize_graph_for_test(configuration, anchor)
    input_tensor = graph_input(anchor)
    target = graph_target("mean_squared_error", anchor)

    was_enabled = gc.isenabled()
    gc.disable()
    try:
        # When: one forward cache is consumed by backward and all local references are dropped.
        forward_result = forward(configuration, parameters, input_tensor, batch_identity="cycle_0")
        cache_ref = weakref.ref(forward_result.activation_cache)
        backward(configuration, parameters, forward_result, target)
        assert cache_ref() is not None
        del forward_result

        # Then: no strong cache <-> binding reference cycle retains activations or old parameters.
        assert cache_ref() is None
    finally:
        if was_enabled:
            gc.enable()


def test_should_refuse_second_backward_claim_when_binding_uses_weak_backref() -> None:
    # Given: a CPU forward result whose activation cache was already consumed once.
    select_execution_device(CPU_DEVICE)
    configuration = _cpu_graph_configuration()
    anchor = jax_backend.admit_host_array(np.asarray([0.0], dtype=np.float32))
    parameters = initialize_graph_for_test(configuration, anchor)
    input_tensor = graph_input(anchor)
    target = graph_target("mean_squared_error", anchor)
    forward_result = forward(configuration, parameters, input_tensor, batch_identity="once_only")
    backward(configuration, parameters, forward_result, target)

    # When: a caller tries to reuse the consumed activation cache.
    with pytest.raises(kernels.KernelError) as captured:
        backward(configuration, parameters, forward_result, target)

    # Then: one-use custody still refuses reuse cleanly.
    assert captured.value.code is kernels.KernelErrorCode.STALE_OR_MISSING_CACHE
