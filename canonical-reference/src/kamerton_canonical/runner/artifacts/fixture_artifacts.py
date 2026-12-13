"""Materialize mode-specific SCEN operands and their exact TensorPack records."""

from dataclasses import dataclass
from typing import cast, final

import numpy as np

from ...configuration import ModelConfiguration, WorkloadConfiguration
from ...data_type import (
    ClassTensor,
    FloatTensor,
    NumericMode,
    Target,
    require_finite,
    require_numeric_mode,
    require_tensor,
    store_float_tensor,
)
from ...errors import CanonicalReferenceError
from ...tensorpack import TensorDType, TensorRecord


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class ModeFixtureArtifacts:
    """Pair decoded compute operands with their exact physical artifact records."""

    input_tensor: FloatTensor
    target: Target
    input_record: TensorRecord
    target_record: TensorRecord


def _float_record(name: str, value: FloatTensor, mode: NumericMode) -> TensorRecord:
    binary32_payload = value.astype("<f4", copy=False).tobytes(order="C")
    if mode == "fp32":
        return TensorRecord(
            name=name,
            dtype=TensorDType.FP32,
            shape=value.shape,
            payload=binary32_payload,
        )
    bits = np.frombuffer(binary32_payload, dtype="<u4")
    if bool((bits & np.uint32(0xFFFF)).any()):
        raise CanonicalReferenceError(f"{name} does not contain exact bfloat16 values")
    return TensorRecord(
        name=name,
        dtype=TensorDType.BF16,
        shape=value.shape,
        payload=(bits >> np.uint32(16)).astype("<u2").tobytes(order="C"),
    )


def materialize_mode_fixture(
    graph_configuration: ModelConfiguration,
    workload_configuration: WorkloadConfiguration,
    input_tensor: FloatTensor,
    target: Target,
    numeric_mode: NumericMode,
) -> ModeFixtureArtifacts:
    """Round one logical fixture independently for bf16 or fp32 artifact consumption."""

    if type(graph_configuration) is not ModelConfiguration:
        raise CanonicalReferenceError("graph_configuration must be an exact ModelConfiguration")
    checked_mode = require_numeric_mode(numeric_mode)
    checked_input = require_tensor(
        input_tensor,
        np.float32,
        (workload_configuration.batch_size, graph_configuration.input_width),
        "input",
    )
    require_finite(checked_input, "input")
    stored_input = store_float_tensor(checked_input.astype(np.float64), checked_mode)
    stored_target: Target
    target_record: TensorRecord
    if workload_configuration.loss_identity == "mean_squared_error":
        checked_target = require_tensor(
            target,
            np.float32,
            (workload_configuration.batch_size, graph_configuration.output_width),
            "mean_squared_error target",
        )
        require_finite(checked_target, "target")
        stored_target = store_float_tensor(checked_target.astype(np.float64), checked_mode)
        target_record = _float_record("target", stored_target, checked_mode)
    else:
        class_target = require_tensor(
            target,
            np.uint32,
            (workload_configuration.batch_size,),
            "softmax_cross_entropy target",
        )
        if bool(np.any(class_target >= graph_configuration.output_width)):
            raise CanonicalReferenceError("softmax_cross_entropy class_index is out of range")
        stored_target = cast(
            ClassTensor,
            np.frombuffer(
                class_target.astype("<u4", copy=False).tobytes(order="C"), dtype=np.uint32
            ),
        )
        target_record = TensorRecord(
            name="target",
            dtype=TensorDType.UINT32,
            shape=stored_target.shape,
            payload=stored_target.astype("<u4", copy=False).tobytes(order="C"),
        )
    return ModeFixtureArtifacts(
        input_tensor=stored_input,
        target=stored_target,
        input_record=_float_record("input", stored_input, checked_mode),
        target_record=target_record,
    )
