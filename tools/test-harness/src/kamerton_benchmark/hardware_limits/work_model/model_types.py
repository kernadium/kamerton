"""Explicit diagnostic model inputs; never infer physical formats from an engine name."""

import math
from dataclasses import dataclass
from typing import Literal

from ..errors import ConfigurationError
from ..semantic_types import MAXIMUM_UNSIGNED_64

type Phase = Literal["forward", "loss", "backward", "optimizer"]
type FloatFormat = Literal["fp32", "bf16"]
type OptimizerKind = Literal["adamw32", "hybrid_blockwise_adamw8bit"]
# contract: GRAPH-001/canonical signed-int32 dimension domain and block ceiling.
MAXIMUM_DIMENSION = (1 << 31) - 1
_CANONICAL_BLOCK_MAX = 100_000_000
# derived: IEEE binary32 occupies four octets; GEMM has exactly three extents.
_FP32_BYTES = 4
_MATRIX_RANK = 3


def positive_finite(value: int | float) -> bool:
    try:
        return type(value) in {int, float} and math.isfinite(value) and value > 0.0
    except OverflowError:
        return False


def extent(*values: int) -> int:
    if any(type(value) is not int or value < 0 for value in values):
        raise ConfigurationError("diagnostic work extents require nonnegative exact integers")
    result = math.prod(values)
    if result > MAXIMUM_UNSIGNED_64:
        raise ConfigurationError("diagnostic work extent overflows uint64")
    return result


def total(values: tuple[int, ...]) -> int:
    for value in values:
        extent(value)
    result = sum(values)
    if result > MAXIMUM_UNSIGNED_64:
        raise ConfigurationError("aggregate diagnostic work overflows uint64")
    return result


@dataclass(frozen=True, slots=True)
class MatrixFormat:
    operand: FloatFormat
    accumulation: Literal["fp32"]
    output: FloatFormat

    def __post_init__(self) -> None:
        if (
            self.operand not in {"fp32", "bf16"}
            or self.accumulation != "fp32"
            or self.output not in {"fp32", "bf16"}
        ):
            raise ConfigurationError(
                "matrix probe formats must name actual FP32/BF16 operands/stores"
            )

    @property
    def working_set_element_bytes(self) -> tuple[int, int]:
        return (2 if self.operand == "bf16" else 4, 2 if self.output == "bf16" else 4)


@dataclass(frozen=True, slots=True)
class GraphShape:
    input_width: int
    model_width: int
    intermediate_width: int
    block_count: int
    output_width: int
    batch_size: int
    output_bias: bool

    def __post_init__(self) -> None:
        for value in (
            self.input_width,
            self.model_width,
            self.intermediate_width,
            self.output_width,
            self.batch_size,
        ):
            if not 1 <= extent(value) <= MAXIMUM_DIMENSION:
                raise ConfigurationError("graph dimension exceeds canonical positive int32")
        if not 1 <= extent(self.block_count) <= _CANONICAL_BLOCK_MAX:
            raise ConfigurationError("GRAPH-001 block count exceeds canonical domain")
        if type(self.output_bias) is not bool:
            raise ConfigurationError("output bias must be an exact Boolean")

    @property
    def parameter_count(self) -> int:
        return total(
            (
                extent(self.input_width, self.model_width),
                extent(self.block_count, self.model_width),
                extent(3, self.block_count, self.model_width, self.intermediate_width),
                self.model_width,
                extent(self.output_width, self.model_width),
                self.output_width if self.output_bias else 0,
            )
        )

    @property
    def cohort_count(self) -> int:
        return total(
            (
                extent(2, self.model_width),
                extent(self.block_count, self.model_width + self.intermediate_width),
                self.output_width,
            )
        )

    @property
    def weight_decay_element_count(self) -> int:
        return self.parameter_count - (self.output_width if self.output_bias else 0)


@dataclass(frozen=True, slots=True)
class StorageWidths:
    """Physical bytes per retained role, including wide-slot implementations such as Mojo."""

    activation: int
    activation_gradient: int
    target: int
    compute_parameter: int
    master: int
    parameter_gradient: int
    moment: int
    statistic: int
    cohort_activity: int
    q8_code: int

    def __post_init__(self) -> None:
        for width in (
            self.activation,
            self.activation_gradient,
            self.target,
            self.compute_parameter,
            self.master,
            self.parameter_gradient,
            self.moment,
            self.statistic,
        ):
            if type(width) is not int or width not in {2, 4, 8}:
                raise ConfigurationError(
                    "floating-role physical widths must be explicit 2/4/8-byte stores"
                )
        if any(
            width < _FP32_BYTES
            for width in (self.master, self.parameter_gradient, self.moment, self.statistic)
        ):
            raise ConfigurationError(
                "FP32 master/gradient/moment/statistic roles cannot use BF16 byte estimates"
            )
        if any(
            type(width) is not int or width not in {1, 4, 8}
            for width in (self.cohort_activity, self.q8_code)
        ):
            raise ConfigurationError("integer/code storage widths must be explicit")


@dataclass(frozen=True, slots=True)
class TrainingFormats:
    forward: MatrixFormat
    input_gradient: MatrixFormat
    weight_gradient: MatrixFormat
    storage: StorageWidths
    optimizer: OptimizerKind
    refresh_compute_parameters: bool

    def __post_init__(self) -> None:
        if self.optimizer not in {"adamw32", "hybrid_blockwise_adamw8bit"}:
            raise ConfigurationError("this diagnostic inventory has no implemented optimizer model")
        if type(self.refresh_compute_parameters) is not bool:
            raise ConfigurationError("compute refresh must be declared, not inferred")


@dataclass(frozen=True, slots=True)
class StageWork:
    phase: Phase
    name: str
    operation: str
    read_bytes: int
    written_bytes: int
    matrix_shape: tuple[int, int, int] | None = None
    matrix_format: MatrixFormat | None = None
    unmatched_compute: tuple[str, ...] = ()
    count: int = 1

    def __post_init__(self) -> None:
        total((self.read_bytes, self.written_bytes))
        if extent(self.count) == 0 or self.phase not in {
            "forward",
            "loss",
            "backward",
            "optimizer",
        }:
            raise ConfigurationError("stage phase/count must be explicit and positive")
        if (
            not self.name
            or not self.operation
            or (self.matrix_shape is None) != (self.matrix_format is None)
        ):
            raise ConfigurationError(
                "stage needs its exact operation and paired matrix shape/format"
            )
        if self.matrix_shape is not None:
            if len(self.matrix_shape) != _MATRIX_RANK or any(
                extent(value) == 0 for value in self.matrix_shape
            ):
                raise ConfigurationError("matrix work requires positive (rows,contraction,columns)")
            extent(2, *self.matrix_shape)

    @property
    def matrix_operations(self) -> int:
        return 0 if self.matrix_shape is None else extent(2, *self.matrix_shape, self.count)

    @property
    def semantic_bytes(self) -> int:
        return extent(total((self.read_bytes, self.written_bytes)), self.count)
