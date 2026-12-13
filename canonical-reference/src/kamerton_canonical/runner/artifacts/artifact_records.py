"""Runner/artifact mappings between canonical state tensors and TensorPack records.

This layer composes the numerical domain with the dtypes-only TensorPack leaf. Optimizer variant and
parameter generation remain authenticated outer-container fields; they are never inferred here.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from types import MappingProxyType
from typing import cast

import numpy as np

from ...configuration import ModelConfiguration, OptimizerVariant, plan_parameter_shapes
from ...data_type import FloatTensor
from ...engine import parameter_specs, validate_parameters
from ...errors import CanonicalReferenceError
from ...optimizer.state_persistence.state_records import (
    optimizer_state_records as _optimizer_state_records,
)
from ...optimizer.state_persistence.state_records import (
    optimizer_state_tensors_from_records as _optimizer_state_tensors_from_records,
)
from ...optimizer.state_persistence.state_records import tensor_array, tensor_record
from ...optimizer.update.core import OptimizerState
from ...tensorpack import TensorDType, TensorPackResourceBudget, TensorRecord, decode_tensorpack


def stored_tensor_records(payload: bytes) -> tuple[TensorRecord, ...]:
    """Decode an authenticated native store with the shared checking-only bounds."""
    return decode_tensorpack(
        payload,
        expected_sha256=hashlib.sha256(payload).hexdigest(),
        resource_budget=TensorPackResourceBudget(
            maximum_file_byte_count=len(payload),
            maximum_tensor_count=1024,
            maximum_total_payload_byte_count=len(payload),
        ),
    )


def _array(record: TensorRecord, dtype: TensorDType, shape: tuple[int, ...]) -> np.ndarray:
    return tensor_array(
        record,
        dtype,
        shape,
        unsupported_dtype_message="unsupported domain-object TensorPack dtype",
    )


def _by_name(
    records: tuple[TensorRecord, ...], expected_names: tuple[str, ...], role: str
) -> Mapping[str, TensorRecord]:
    expected = tuple(sorted(expected_names, key=lambda name: name.encode("utf-8")))
    if tuple(record.name for record in records) != expected:
        raise CanonicalReferenceError(f"{role} TensorPack inventory is incomplete or unexpected")
    return MappingProxyType({record.name: record for record in records})


def _registry_records(
    configuration: ModelConfiguration, registry: Mapping[str, FloatTensor]
) -> tuple[TensorRecord, ...]:
    validated = validate_parameters(configuration, registry)
    return tuple(
        tensor_record(spec.name, validated[spec.name], TensorDType.FP32, spec.shape)
        for spec in parameter_specs(configuration)
    )


def parameter_records(
    configuration: ModelConfiguration, parameters: Mapping[str, FloatTensor]
) -> tuple[TensorRecord, ...]:
    """Map a complete canonical parameter registry to fp32 records."""
    return _registry_records(configuration, parameters)


def gradient_records(
    configuration: ModelConfiguration, gradients: Mapping[str, FloatTensor]
) -> tuple[TensorRecord, ...]:
    """Map a complete gradient registry with exact parameter-key parity to fp32 records."""
    return _registry_records(configuration, gradients)


def _registry_from_records(
    configuration: ModelConfiguration, records: tuple[TensorRecord, ...], role: str
) -> Mapping[str, FloatTensor]:
    specs = parameter_specs(configuration)
    by_name = _by_name(records, tuple(spec.name for spec in specs), role)
    decoded = {
        spec.name: cast(FloatTensor, _array(by_name[spec.name], TensorDType.FP32, spec.shape))
        for spec in specs
    }
    return validate_parameters(configuration, decoded)


def parameters_from_records(
    configuration: ModelConfiguration, records: tuple[TensorRecord, ...]
) -> Mapping[str, FloatTensor]:
    """Map strict decoded records to one exact parameter inventory."""
    return _registry_from_records(configuration, records, "parameter")


def gradients_from_records(
    configuration: ModelConfiguration, records: tuple[TensorRecord, ...]
) -> Mapping[str, FloatTensor]:
    """Map strict decoded records to one exact gradient inventory."""
    return _registry_from_records(configuration, records, "gradient")


def optimizer_state_records(
    configuration: ModelConfiguration, state: OptimizerState
) -> tuple[TensorRecord, ...]:
    """Map optimizer tensors; variant and parameter generation remain outer identity."""
    return _optimizer_state_records(plan_parameter_shapes(configuration), state)


def optimizer_state_tensors_from_records(
    configuration: ModelConfiguration,
    records: tuple[TensorRecord, ...],
    *,
    optimizer_variant: OptimizerVariant,
) -> Mapping[str, np.ndarray]:
    """Decode optimizer tensors without inventing its tagged outer state container."""
    return _optimizer_state_tensors_from_records(
        plan_parameter_shapes(configuration),
        records,
        optimizer_variant=optimizer_variant,
    )


__all__ = [
    "gradient_records",
    "gradients_from_records",
    "optimizer_state_records",
    "optimizer_state_tensors_from_records",
    "parameter_records",
    "parameters_from_records",
    "stored_tensor_records",
]
