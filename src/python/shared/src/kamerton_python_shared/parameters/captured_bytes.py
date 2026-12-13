"""Python-family array-to-byte projection for an explicitly captured FP32 registry."""

from collections.abc import Mapping

import numpy as np
from kamerton_canonical.configuration import ParameterShapePlan
from kamerton_python_shared.initialization.values import HostParameter, parameter_fingerprint
from numpy.typing import NDArray

type CapturedParameterRegistry = Mapping[str, NDArray[np.float32]]


def captured_parameter_fingerprint(
    plan: ParameterShapePlan, parameters: CapturedParameterRegistry
) -> str:
    """Fingerprint an explicit complete ordered host snapshot, never a transaction epoch."""

    expected = tuple(descriptor.name.canonical_name for descriptor in plan)
    if tuple(parameters) != expected:
        raise ValueError("captured parameter inventory/order differs from the architecture")
    captured: list[HostParameter] = []
    for descriptor in plan:
        value = parameters[descriptor.name.canonical_name]
        if (
            type(value) is not np.ndarray
            or value.dtype != np.dtype(np.float32)
            or value.shape != descriptor.shape.dimensions
            or not value.flags.c_contiguous
            or not bool(np.isfinite(value).all())
        ):
            raise ValueError("captured parameter is not a canonical finite fp32 tensor")
        captured.append(
            HostParameter(descriptor, value.astype("<f4", copy=False).tobytes(order="C"))
        )
    return parameter_fingerprint(tuple(captured))
