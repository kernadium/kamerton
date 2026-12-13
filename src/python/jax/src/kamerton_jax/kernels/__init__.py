"""Public JAX kernel facade operations."""

from ._direct_route import DIRECT_EXECUTION
from .conversion import DTypeConversionResult, dtype_conversion
from .dense import DenseForwardResult, dense_forward
from .errors import KernelError, KernelErrorCode
from .matrix import MatrixMultiplicationResult, matrix_multiplication
from .mean_squared_error import MeanSquaredErrorForwardResult, mean_squared_error_forward
from .residual import ResidualForwardResult, residual_forward
from .rms_norm import RmsNormForwardResult, rms_norm_forward
from .silu import SiluForwardResult, silu_forward
from .softmax_cross_entropy import (
    SoftmaxCrossEntropyForwardResult,
    softmax_cross_entropy_forward,
)
from .swiglu import SwiGluForwardResult, swiglu_forward

__all__ = [
    "DIRECT_EXECUTION",
    "DTypeConversionResult",
    "DenseForwardResult",
    "KernelError",
    "KernelErrorCode",
    "MatrixMultiplicationResult",
    "MeanSquaredErrorForwardResult",
    "ResidualForwardResult",
    "RmsNormForwardResult",
    "SiluForwardResult",
    "SoftmaxCrossEntropyForwardResult",
    "SwiGluForwardResult",
    "dense_forward",
    "dtype_conversion",
    "matrix_multiplication",
    "mean_squared_error_forward",
    "residual_forward",
    "rms_norm_forward",
    "silu_forward",
    "softmax_cross_entropy_forward",
    "swiglu_forward",
]
