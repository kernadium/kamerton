"""Shared small graph configuration and deterministic parameter fixtures."""

import numpy as np
from numpy.typing import NDArray

from kamerton_canonical.configuration import (
    LossIdentity,
    ModelConfiguration,
    WorkloadConfiguration,
)
from kamerton_canonical.engine import (
    CachedForwardRequest,
    ForwardNumericRequest,
    parameter_specs,
)

_CONFIGURATION_SHA256 = "c" * 64
_DEFAULT_FORWARD_NUMERIC_REQUEST = ForwardNumericRequest()


def configuration(
    *,
    block_count: int = 1,
    rms_epsilon: float = 1.0e-6,
    output_bias: bool = False,
) -> ModelConfiguration:
    return ModelConfiguration(
        input_width=2,
        model_width=2,
        intermediate_width=3,
        block_count=block_count,
        output_width=2,
        rms_epsilon=rms_epsilon,
        output_bias=output_bias,
    )


def workload(
    loss_identity: LossIdentity | None = "mean_squared_error",
    *,
    batch_size: int = 2,
) -> WorkloadConfiguration:
    return WorkloadConfiguration(batch_size=batch_size, loss_identity=loss_identity)


def parameters(config: ModelConfiguration) -> dict[str, NDArray[np.float32]]:
    result: dict[str, NDArray[np.float32]] = {}
    value = np.float32(0.05)
    for spec in parameter_specs(config):
        if spec.kind == "normalization_scale":
            tensor = np.ones(spec.shape, dtype=np.float32)
        elif spec.kind == "bias":
            tensor = np.array([0.25, -0.5], dtype=np.float32)
        else:
            tensor = np.arange(np.prod(spec.shape), dtype=np.float32).reshape(spec.shape)
            tensor = (tensor + np.float32(1.0)) * value
            value += np.float32(0.01)
        result[spec.name] = tensor
    return result


def _forward_request(
    batch_identity: str,
    numeric_request: ForwardNumericRequest = _DEFAULT_FORWARD_NUMERIC_REQUEST,
) -> CachedForwardRequest:
    return CachedForwardRequest(batch_identity, _CONFIGURATION_SHA256, numeric_request)
