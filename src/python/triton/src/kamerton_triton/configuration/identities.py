"""Closed configuration identities."""

from enum import StrEnum

from kamerton_python_shared.optimizer.state.variant import OptimizerVariant

__all__ = ["LossIdentity", "NumericDataType", "OptimizerVariant"]


class LossIdentity(StrEnum):
    """Loss functions admitted by configuration contract 1.0."""

    MEAN_SQUARED_ERROR = "mean_squared_error"
    SOFTMAX_CROSS_ENTROPY = "softmax_cross_entropy"


class NumericDataType(StrEnum):
    """Numeric data types admitted at execution seams."""

    FP16 = "fp16"
    BF16 = "bf16"
    FP32 = "fp32"
    FP64 = "fp64"
