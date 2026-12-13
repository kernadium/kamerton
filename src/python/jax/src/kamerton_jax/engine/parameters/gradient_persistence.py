"""Storage-only restoration of an externally authenticated complete JAX gradient snapshot."""

import hashlib

import numpy as np

from kamerton_jax.configuration import ConfigurationRecord, serialize_configuration
from kamerton_jax.data_type import TensorView
from kamerton_jax.kernels.storage_port import tensor_storage_operations
from kamerton_jax.tensorpack import TensorDType, TensorRecord

from .gradient_registry import (
    GradientRegistry,
    _GradientPublicationScope,
    _GradientRegistryCandidate,
)
from .parameter_registry import ParameterRegistry

_STORAGE_OPERATIONS = tensor_storage_operations()


def restore_gradient_records(
    configuration: ConfigurationRecord,
    parameters: ParameterRegistry,
    records: tuple[TensorRecord, ...],
    *,
    batch_identity: str,
    borrowed_views: tuple[TensorView, ...] = (),
) -> GradientRegistry:
    """Upload exact admitted records and seal fresh ownership; execute no graph or backward."""
    by_name = {item.name: item for item in records}
    if len(by_name) != len(records) or set(by_name) != {
        item.name.canonical_name for item in parameters
    }:
        raise ValueError("gradient snapshot differs from its complete parameter inventory")
    anchor = parameters.entries[0].tensor_view
    candidates = []
    for parameter in parameters:
        record = by_name[parameter.name.canonical_name]
        if (
            record.dtype is not TensorDType.FP32
            or record.shape != parameter.descriptor.shape.dimensions
        ):
            raise ValueError("gradient snapshot shape or dtype differs from its parameter")
        values = np.frombuffer(record.payload, dtype="<f4").reshape(record.shape)
        if not bool(np.isfinite(values).all()):
            raise ValueError("externally admitted gradient snapshot is nonfinite")
        view = _STORAGE_OPERATIONS.admit_host_array_on_device(values, anchor)
        candidates.append(_GradientRegistryCandidate(record.name, view))
    return GradientRegistry._create(
        parameters,
        tuple(candidates),
        _GradientPublicationScope(
            borrowed_views,
            hashlib.sha256(serialize_configuration(configuration)).hexdigest(),
            batch_identity,
        ),
    )
