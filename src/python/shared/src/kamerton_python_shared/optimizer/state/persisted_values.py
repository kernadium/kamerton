"""Saved python_triton persisted-value and extent rules shared by the Python engine family.

No optimizer calculation or codec execution lives here. Engines own native
constructors, allocation/upload ports, receipt admission and typed refusals;
this leaf shares stored-byte rules and transfer orchestration through those ports.
"""

import struct
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Literal, Protocol

from kamerton_python_shared.data_type.storage import ExpectedParameterShape
from kamerton_python_shared.optimizer.state.custody import StateTensorScope


class _CohortModelDimensions(Protocol):
    @property
    def model_width(self) -> int: ...

    @property
    def intermediate_width(self) -> int: ...

    @property
    def block_count(self) -> int: ...

    @property
    def output_width(self) -> int: ...


# Contract: OPT-STATE-001 block size, zero codes and IEEE binary32 words.
_BLOCK_SIZE = 256
_EXPONENT_MASK = 0x7F80_0000
_SIGN_BIT = 0x8000_0000
_MAGNITUDE_MASK = 0x7FFF_FFFF
_ONE_BITS = 0x3F80_0000


def _words(name: str, payload: bytes) -> list[int]:
    words = [bits for (bits,) in struct.iter_unpack("<I", payload)]
    if any(bits & _EXPONENT_MASK == _EXPONENT_MASK for bits in words):
        raise ValueError(f"{name} contains a non-finite value")
    return words


def is_exact_binary32(value: float) -> bool:
    """Reuse the engines' exact binary32 representability check without conversion policy."""

    try:
        return float(struct.unpack("<f", struct.pack("<f", value))[0]) == value
    except OverflowError, struct.error:
        return False


def cohort_product_count(model: _CohortModelDimensions, maximum_count: int) -> int:
    """Reuse the OPT-AGE-001 dense extent and always enforce the caller's target limit."""

    count = cohort_product_extent(model)
    if count > maximum_count:
        raise ValueError("optimizer cohort-product storage is not representable on this target")
    return count


def cohort_product_extent(model: _CohortModelDimensions) -> int:
    """Return the OPT-AGE-001 extent; target representability belongs to the caller."""

    return (
        2 * model.model_width
        + model.block_count * (model.model_width + model.intermediate_width)
        + model.output_width
    )


def require_state_extent(layout: Iterable[tuple[str, int]], maximum_bytes: int) -> None:
    """Preserve duplicate/overflow checks over engine-selected state inventory."""

    total_extent = 0
    names: set[str] = set()
    for name, byte_extent in layout:
        if name in names or byte_extent > maximum_bytes:
            raise ValueError("optimizer-state inventory is duplicate or not target-representable")
        names.add(name)
        if total_extent > maximum_bytes - byte_extent:
            raise ValueError("complete optimizer-state byte extent is not target-representable")
        total_extent += byte_extent


def validate_binary32_moment(
    name: str, payload: bytes, role: Literal["first_moment", "second_moment"]
) -> None:
    """Preserve python_triton's signed-zero and nonnegative-second-moment persisted rules."""
    words = _words(name, payload)
    if role == "second_moment" and any(
        bits & _SIGN_BIT and bits & _MAGNITUDE_MASK for bits in words
    ):
        raise ValueError(f"{name} entries must be nonnegative")


def validate_blockwise_moment(
    code_name: str,
    codes: bytes,
    scale_name: str,
    scales: bytes,
    role: Literal["first_moment", "second_moment"],
) -> None:
    """Preserve Triton's finite scale, zero-code and endpoint rules without decoding values."""
    signed = role == "first_moment"
    zero_code = 127 if signed else 0
    endpoints = (0, 255) if signed else (255,)
    for block_number, scale_bits in enumerate(_words(scale_name, scales)):
        if scale_bits & _SIGN_BIT:
            raise ValueError(f"{scale_name} must use nonnegative positive-signed scales")
        start = block_number * _BLOCK_SIZE
        block = codes[start : start + _BLOCK_SIZE]
        if scale_bits == 0:
            if block.count(zero_code) != len(block):
                raise ValueError(f"{code_name} zero-scale block must use its canonical zero code")
        elif not any(code in block for code in endpoints):
            raise ValueError(f"{code_name} nonzero block must contain its endpoint code")


def validate_beta_product(name: str, payload: bytes) -> None:
    """Preserve positive-zero beta products in [0,1] exactly."""
    if any(bits & _SIGN_BIT or bits > _ONE_BITS for bits in _words(name, payload)):
        raise ValueError(f"{name} entries must be positive-zero values in [0,1]")


__all__ = [
    "cohort_product_count",
    "cohort_product_extent",
    "is_exact_binary32",
    "require_state_extent",
    "state_tensor_specs",
    "validate_beta_product",
    "validate_binary32_moment",
    "validate_blockwise_moment",
]


class _MomentSpecs[TensorSpec](Protocol):
    @property
    def tensors(self) -> tuple[TensorSpec, ...]: ...


class _Binary32Moment[Tensor](Protocol):
    @property
    def values(self) -> Tensor: ...


class _BlockwiseMoment[Tensor](Protocol):
    @property
    def moment_code(self) -> Tensor: ...

    @property
    def moment_scale(self) -> Tensor: ...


def moment_tensor_values[Tensor](
    actual: object,
    expected_storage_kind: str,
    representations: tuple[type[_Binary32Moment[Tensor]], type[_BlockwiseMoment[Tensor]]],
    refusal: Callable[[str], Exception],
    messages: tuple[str, str],
) -> tuple[Tensor, ...]:
    """Read the exact caller-owned representation, preserving its two native refusal messages."""

    binary32_type, blockwise_type = representations
    if expected_storage_kind == "binary32":
        if type(actual) is not binary32_type:
            raise refusal(messages[0])
        return (actual.values,)
    if type(actual) is not blockwise_type:
        raise refusal(messages[1])
    return actual.moment_code, actual.moment_scale


class _ParameterMomentSpecs[TensorSpec](Protocol):
    @property
    def first_moment(self) -> _MomentSpecs[TensorSpec]: ...

    @property
    def second_moment(self) -> _MomentSpecs[TensorSpec]: ...


class _ParameterMoments[Moment](Protocol):
    @property
    def first_moment(self) -> Moment: ...

    @property
    def second_moment(self) -> Moment: ...


def ordered_moment_storage[Moment, Storage](
    parameters: Iterable[_ParameterMoments[Moment]],
    read_moment: Callable[[Moment], tuple[Storage, ...]],
    first_product: Storage,
    second_product: Storage,
) -> tuple[Storage, ...]:
    """Traverse first/second moments and products; native readers select their actual storage."""

    specs: list[Storage] = []
    for parameter in parameters:
        specs.extend(read_moment(parameter.first_moment))
        specs.extend(read_moment(parameter.second_moment))
    specs.extend((first_product, second_product))
    return tuple(specs)


def state_tensor_specs[TensorSpec](
    parameters: Iterable[_ParameterMomentSpecs[TensorSpec]],
    first_product: TensorSpec,
    second_product: TensorSpec,
) -> tuple[TensorSpec, ...]:
    """Flatten already-admitted inventory fields in the sole family storage order."""

    return ordered_moment_storage(
        parameters, lambda moment: moment.tensors, first_product, second_product
    )


class _TensorSpecification(Protocol):
    @property
    def canonical_name(self) -> str: ...

    @property
    def shape(self) -> ExpectedParameterShape: ...

    @property
    def element_dtype(self) -> object: ...


class _MomentSpecification(Protocol):
    @property
    def storage_kind(self) -> str: ...

    @property
    def tensors(self) -> tuple[_TensorSpecification, ...]: ...


@dataclass(frozen=True, slots=True)
class MomentStorageReader[Tensor]:
    """Share representation and ordered inventory checks with exact native refusals."""

    representations: tuple[type[_Binary32Moment[Tensor]], type[_BlockwiseMoment[Tensor]]]
    refusal: Callable[[str], Exception]
    messages: tuple[str, str, str]
    require_tensor: Callable[[Tensor, StateTensorScope], None]

    def tensors(self, actual: object, expected: _MomentSpecification) -> tuple[Tensor, ...]:
        return moment_tensor_values(
            actual, expected.storage_kind, self.representations, self.refusal, self.messages[:2]
        )

    def require(
        self, actual: object, expected: _MomentSpecification, occupied: set[object]
    ) -> None:
        tensors = self.tensors(actual, expected)
        count_refusal = self.messages[2]
        if len(tensors) != len(expected.tensors):
            raise self.refusal(count_refusal)
        for tensor, spec in zip(tensors, expected.tensors, strict=True):
            self.require_tensor(
                tensor,
                StateTensorScope(
                    spec.canonical_name, spec.shape.dimensions, spec.element_dtype, occupied
                ),
            )
