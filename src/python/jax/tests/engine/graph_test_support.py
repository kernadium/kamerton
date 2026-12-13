"""Synthetic python_jax graph lifecycle fixtures, not calibrated numerical evidence."""

from __future__ import annotations

from dataclasses import replace
from typing import Literal

import numpy as np
from kamerton_canonical.configuration import (
    CONFIGURATION_CONTRACT_ID,
    ConfigurationRecord,
    ExecutionConfiguration,
    ModelConfiguration,
    WorkloadConfiguration,
)
from kamerton_canonical.data_type.bfloat16 import (
    bfloat16_bits_from_float64,
    float64_from_bfloat16_bits,
)

from engine.parameters.initialization_test_support import initialize_for_test
from kamerton_jax._internal import jax_backend
from kamerton_jax.data_type import ElementDataType, TensorView, TensorViewClass
from kamerton_jax.engine import BackwardResult, ParameterRegistry

type LossIdentity = Literal["mean_squared_error", "softmax_cross_entropy"]


def independently_rounded_bfloat16_input(values: np.ndarray) -> np.ndarray:
    """Build the exact widened input store through the canonical scalar converter."""
    return np.asarray(
        [
            float64_from_bfloat16_bits(bfloat16_bits_from_float64(float(value)))
            for value in values.flat
        ],
        dtype=np.float32,
    ).reshape(values.shape)


def graph_configuration(
    *,
    output_bias: bool = False,
    loss_identity: LossIdentity = "mean_squared_error",
    compute_dtype: Literal["bf16", "fp32"] = "fp32",
) -> ConfigurationRecord:
    """Return one validated non-square, two-block graph configuration."""

    return ConfigurationRecord(
        contract_id=CONFIGURATION_CONTRACT_ID,
        model_configuration=ModelConfiguration(
            input_width=3,
            model_width=4,
            intermediate_width=5,
            block_count=2,
            output_width=2,
            output_bias=output_bias,
            rms_epsilon=1.0e-5,
        ),
        workload_configuration=WorkloadConfiguration(batch_size=2, loss_identity=loss_identity),
        optimizer_configuration=None,
        execution_configuration=ExecutionConfiguration(
            engine_id="python_jax",
            backend_id="gpu_jax",
            provider_id="project_owned_jax",
            configuration_id="graph_test",
            target_id="gpu",
            device_id="hip_gpu0",
            master_dtype="fp32",
            compute_dtype=compute_dtype,
            accumulation_dtype="fp32",
            storage_dtype=compute_dtype,
            materialization_permission="none",
        ),
    )


def initialize_graph_for_test(
    configuration: ConfigurationRecord,
    anchor: TensorView,
    *,
    parameter_seed: int = 0x0123_4567_89AB_CDEF,
) -> ParameterRegistry:
    """Initialize the graph fixture from its explicit batch-free seed authority."""

    return initialize_for_test(
        replace(configuration, workload_configuration=None),
        anchor,
        parameter_seed=parameter_seed,
    )


def graph_workload(configuration: ConfigurationRecord) -> WorkloadConfiguration:
    """Require the explicit workload of one current graph test configuration."""

    workload = configuration.workload_configuration
    assert workload is not None
    return workload


def require_rocm_anchor() -> TensorView:
    """Return the selected physical ROCm anchor; fail closed when ROCm is absent."""

    anchor = jax_backend.admit_host_array(np.empty((1,), dtype=np.float32))
    assert jax_backend.is_rocm_device(anchor), "an executable JAX ROCm device is required"
    return anchor


def graph_input(anchor: TensorView) -> TensorView:
    """Return a nondegenerate synthetic structural input on the selected device."""

    values = np.asarray(
        ((0.25, 1.5, -1.0), (-0.75, 0.5, 2.0)),
        dtype=np.float32,
    )
    return jax_backend.admit_host_array_on_device(values, anchor)


def graph_target(loss_identity: LossIdentity, anchor: TensorView) -> TensorView:
    """Return the selected-loss target on the same physical device."""

    if loss_identity == "mean_squared_error":
        return jax_backend.admit_host_array_on_device(
            np.asarray(((0.25, -0.5), (1.5, 0.75)), dtype=np.float32),
            anchor,
        )
    return jax_backend.admit_host_array_on_device(
        np.asarray((1, 0), dtype=np.uint32),
        anchor,
    )


def assert_complete_backward(
    result: BackwardResult,
    registry: ParameterRegistry,
    borrowed: tuple[TensorView, ...],
) -> None:
    """Check names, shapes, finiteness, freshness, and ownership only.

    Numerical qualification separately requires authenticated selftest fixtures and
    registered TOL reason IDs; these synthetic fixtures cannot establish it.
    """

    assert result.loss.descriptor.shape_dimensions == ()
    assert result.loss.descriptor.element_dtype is ElementDataType.FP32
    assert len(result.input_gradient.descriptor.shape_dimensions) == 2
    assert (
        result.input_gradient.descriptor.shape_dimensions[1]
        == (registry["input_projection.weight"].descriptor.shape.dimensions[1])
    )
    assert np.isfinite(np.asarray(jax_backend.copy_to_host(result.loss))).all()
    assert np.isfinite(np.asarray(jax_backend.copy_to_host(result.input_gradient))).all()
    gradients = result.gradient_registry
    assert gradients.source_parameter_generation_id == registry.parameter_generation_id
    assert tuple(entry.name for entry in gradients) == tuple(entry.name for entry in registry)
    for parameter, gradient in zip(registry, gradients, strict=True):
        actual = np.asarray(jax_backend.copy_to_host(gradient.tensor_view))
        assert gradient.tensor_view.descriptor.shape_dimensions == (
            parameter.descriptor.shape.dimensions
        )
        assert gradient.tensor_view.descriptor.element_dtype is ElementDataType.FP32
        assert gradient.tensor_view.view_class is (TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR)
        assert np.isfinite(actual).all()
    published = (
        result.loss,
        result.input_gradient,
        *(entry.tensor_view for entry in gradients),
    )
    published_identities = {view.descriptor.storage_identity for view in published}
    borrowed_identities = {view.descriptor.storage_identity for view in borrowed}
    assert len(published_identities) == len(published)
    assert published_identities.isdisjoint(borrowed_identities)
