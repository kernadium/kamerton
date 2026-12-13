"""Immutable TensorPack records and their fixed-width validation."""

import re
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, unique
from typing import BinaryIO, Final

from ..errors import CanonicalReferenceError

# Contract: TENSORPACK-001 fixes these record and name bounds for v1.
MAXIMUM_RANK: Final = 8
MAXIMUM_NAME_BYTE_COUNT: Final = 512

# Derived: fixed-width unsigned wire fields bound checked arithmetic in every implementation.
MAXIMUM_U32: Final = (1 << 32) - 1
MAXIMUM_U64: Final = (1 << 64) - 1
NAME_PATTERN: Final = re.compile(r"^[a-z][a-z0-9_]*(\.(?:[a-z][a-z0-9_]*|[0-9]+))*$")


def _require_u64(value: object, role: str, error_type: type[ValueError]) -> int:
    """Validate one unsigned wire or extent value without narrowing it."""
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= MAXIMUM_U64:
        raise error_type(f"{role} must be an unsigned u64")
    return value


def _checked_u64_add(
    left: int,
    right: int,
    role: str,
    error_type: type[ValueError],
) -> int:
    """Add two admitted u64 values or refuse before the addition overflows."""
    if right > MAXIMUM_U64 - left:
        raise error_type(f"{role} overflows u64")
    return left + right


@unique
class TensorDType(Enum):
    # Contract: tuple fields are the frozen wire name, code, and element byte count.
    FP32 = ("fp32", 1, 4)
    FP64 = ("fp64", 2, 8)
    FP16 = ("fp16", 3, 2)
    BF16 = ("bf16", 4, 2)
    UINT8 = ("uint8", 5, 1)
    INT8 = ("int8", 6, 1)
    UINT32 = ("uint32", 7, 4)
    UINT64 = ("uint64", 8, 8)

    @property
    def code(self) -> int:
        return self.value[1]

    @property
    def byte_count(self) -> int:
        return self.value[2]


def canonical_name_bytes(name: str) -> bytes:
    """Return one canonical TensorPack name as strict UTF-8 bytes."""

    if not isinstance(name, str):
        raise CanonicalReferenceError("tensor name must be a string")
    try:
        encoded = name.encode("utf-8", errors="strict")
    except UnicodeEncodeError as error:
        raise CanonicalReferenceError("tensor name is not strict UTF-8") from error
    valid = 1 <= len(encoded) <= MAXIMUM_NAME_BYTE_COUNT and NAME_PATTERN.fullmatch(name)
    if not valid:
        raise CanonicalReferenceError("tensor name is outside the canonical byte bound or grammar")
    return encoded


def checked_element_count(shape: tuple[int, ...], error_type: type[ValueError]) -> int:
    """Return the checked TensorPack element count using the caller's refusal type."""

    valid = all(
        not isinstance(dimension, bool)
        and isinstance(dimension, int)
        and 0 < dimension <= MAXIMUM_U64
        for dimension in shape
    )
    if not valid:
        raise error_type("every non-scalar dimension must be an unsigned nonzero u64")
    element_count = 1
    for dimension in shape:
        if element_count > MAXIMUM_U64 // dimension:
            raise error_type("shape element count overflows u64")
        element_count *= dimension
    return element_count


def _validate_record_metadata(
    name: str,
    dtype: TensorDType,
    shape: tuple[int, ...],
    payload_byte_count: int,
) -> None:
    canonical_name_bytes(name)
    valid_types = (
        type(dtype) is TensorDType
        and type(shape) is tuple
        and len(shape) <= MAXIMUM_RANK
        and not isinstance(payload_byte_count, bool)
        and isinstance(payload_byte_count, int)
        and 0 <= payload_byte_count <= MAXIMUM_U64
    )
    if not valid_types:
        raise CanonicalReferenceError(
            "record needs canonical dtype/shape and an unsigned u64 payload byte count"
        )
    element_count = checked_element_count(shape, CanonicalReferenceError)
    if element_count > MAXIMUM_U64 // dtype.byte_count:
        raise CanonicalReferenceError("payload byte count overflows u64")
    if payload_byte_count != element_count * dtype.byte_count:
        raise CanonicalReferenceError("payload byte count does not match shape and dtype")


@dataclass(frozen=True, slots=True, kw_only=True)
class TensorRecord:
    """Own one immutable canonical dense row-major tensor payload."""

    name: str
    dtype: TensorDType
    shape: tuple[int, ...]
    payload: bytes

    def __post_init__(self) -> None:
        if type(self.payload) is not bytes:
            raise CanonicalReferenceError("record needs canonical dtype/shape and immutable bytes")
        _validate_record_metadata(self.name, self.dtype, self.shape, len(self.payload))


@dataclass(frozen=True, slots=True, kw_only=True)
class TensorRecordSource:
    """Describe one tensor whose exact-length payload can be opened at least twice."""

    name: str
    dtype: TensorDType
    shape: tuple[int, ...]
    payload_byte_count: int
    open_payload: Callable[[], BinaryIO]

    def __post_init__(self) -> None:
        _validate_record_metadata(
            self.name,
            self.dtype,
            self.shape,
            self.payload_byte_count,
        )
        if not callable(self.open_payload):
            raise CanonicalReferenceError("record source needs a callable payload opener")


@dataclass(frozen=True, slots=True, kw_only=True)
class TensorPackResourceBudget:
    """Bound work and retained payloads before a TensorPack reader admits them."""

    maximum_file_byte_count: int
    maximum_tensor_count: int
    maximum_total_payload_byte_count: int

    def __post_init__(self) -> None:
        limits = (
            (self.maximum_file_byte_count, MAXIMUM_U64),
            (self.maximum_tensor_count, MAXIMUM_U32),
            (self.maximum_total_payload_byte_count, MAXIMUM_U64),
        )
        valid = all(
            not isinstance(value, bool) and isinstance(value, int) and 0 <= value <= maximum
            for value, maximum in limits
        )
        if not valid:
            raise CanonicalReferenceError(
                "resource budget limits must be unsigned fixed-width integers"
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class TensorPackWriteReceipt:
    """Authenticate one fully reread canonical publication."""

    file_byte_count: int
    sha256: str

    def __post_init__(self) -> None:
        valid = (
            not isinstance(self.file_byte_count, bool)
            and isinstance(self.file_byte_count, int)
            and 0 <= self.file_byte_count <= MAXIMUM_U64
            and isinstance(self.sha256, str)
            and re.fullmatch(r"[0-9a-f]{64}", self.sha256) is not None
        )
        if not valid:
            raise CanonicalReferenceError(
                "write receipt needs a u64 byte count and lowercase SHA-256"
            )


__all__ = [
    "TensorDType",
    "TensorPackResourceBudget",
    "TensorPackWriteReceipt",
    "TensorRecord",
    "TensorRecordSource",
]
