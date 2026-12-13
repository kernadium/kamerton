"""Two-pass bounded authentication for ephemeral binary32 reset slices."""

import hashlib
import hmac
import re
from collections.abc import Callable
from typing import Final, cast

import numpy as np

from ...data_type import FloatTensor
from ..artifact_ports import OptimizerBoundedByteSource, _cleanup_scope, _suppress_cleanup_failures
from ..ports import (
    OptimizerResetMaterialError,
    OptimizerResetMaterialResult,
    OptimizerResetSliceMaterial,
    OptimizerResetTensorMaterial,
)

_BINARY32_BYTE_COUNT: Final = 4
_CHUNK_BYTE_COUNT: Final = 1 << 16
_MAXIMUM_U64: Final = (1 << 64) - 1
_SHA256 = re.compile(r"[0-9a-f]{64}\Z", flags=re.ASCII)
_RESET_SLICE_MATERIAL_FIELDS: Final = (
    "up_projection_row",
    "gate_projection_row",
    "down_projection_column",
)


def _digest(value: object) -> str:
    if type(value) is not str or _SHA256.fullmatch(value) is None:
        raise OptimizerResetMaterialError(
            "reset tensor payload SHA-256 must be 64 lowercase hexadecimal characters"
        )
    return value


def _pass(
    source: OptimizerBoundedByteSource,
    *,
    byte_count: int,
    expected_sha256: str,
    destination: np.ndarray | None,
) -> None:
    sha256 = hashlib.sha256()
    carry = bytearray()
    element_offset = 0
    remaining = byte_count
    try:
        stream = source.open_source()
        with _cleanup_scope(stream.close):
            while remaining:
                request = min(remaining, _CHUNK_BYTE_COUNT)
                chunk = stream.read(request)
                if type(chunk) is not bytes or not chunk or len(chunk) > request:
                    raise OptimizerResetMaterialError(
                        "reset tensor source violates its exact byte extent"
                    )
                remaining -= len(chunk)
                sha256.update(chunk)
                combined = bytes(carry) + chunk
                complete = len(combined) - len(combined) % _BINARY32_BYTE_COUNT
                if complete:
                    decoded = np.frombuffer(combined[:complete], dtype="<f4")
                    if not bool(np.isfinite(decoded).all()):
                        raise OptimizerResetMaterialError(
                            "reset tensor payload must contain finite binary32"
                        )
                    if destination is not None:
                        end = element_offset + decoded.size
                        destination[element_offset:end] = decoded
                        element_offset = end
                carry = bytearray(combined[complete:])
            trailing = stream.read(1)
            if type(trailing) is not bytes or trailing:
                raise OptimizerResetMaterialError(
                    "reset tensor source violates its exact byte extent"
                )
            if carry:
                raise OptimizerResetMaterialError("reset tensor payload is not complete binary32")
            if not hmac.compare_digest(sha256.hexdigest(), expected_sha256):
                raise OptimizerResetMaterialError("reset tensor payload SHA-256 mismatch")
    finally:
        carry.clear()


def decode_reset_fp32_source(
    source: object,
    *,
    expected_element_count: int,
    expected_sha256: str,
) -> FloatTensor:
    """Authenticate once, then require a stable second pass while filling private state."""

    if not isinstance(source, OptimizerBoundedByteSource):
        raise OptimizerResetMaterialError(
            "reset tensor source must implement OptimizerBoundedByteSource"
        )
    if (
        type(expected_element_count) is not int
        or expected_element_count < 1
        or expected_element_count > _MAXIMUM_U64 // _BINARY32_BYTE_COUNT
    ):
        raise OptimizerResetMaterialError("reset tensor element count exceeds unsigned u64")
    expected_byte_count = expected_element_count * _BINARY32_BYTE_COUNT
    source_byte_count = source.byte_count
    if type(source_byte_count) is not int or source_byte_count != expected_byte_count:
        raise OptimizerResetMaterialError("reset tensor payload byte count mismatch")
    digest = _digest(expected_sha256)
    _pass(
        source,
        byte_count=expected_byte_count,
        expected_sha256=digest,
        destination=None,
    )
    decoded = np.empty(expected_element_count, dtype=np.float32)
    try:
        _pass(
            source,
            byte_count=expected_byte_count,
            expected_sha256=digest,
            destination=decoded,
        )
    except BaseException:
        decoded.fill(np.float32(0.0))
        raise
    decoded.setflags(write=False)
    return cast(FloatTensor, decoded)


def _required_field(value: object, field_name: str, role: str) -> object:
    try:
        return object.__getattribute__(value, field_name)
    except AttributeError as error:
        raise OptimizerResetMaterialError(f"{role} must be complete") from error


def _register_source_cleanup(
    source: object,
    cleanups: list[Callable[[], None]],
    identities: set[int],
) -> None:
    identity = id(source)
    if identity in identities:
        return
    try:
        close = object.__getattribute__(source, "close")
    except BaseException:
        return
    if callable(close):
        cleanups.append(cast(Callable[[], None], close))
        identities.add(identity)


def _register_slice_source_cleanups(
    materialized: OptimizerResetSliceMaterial,
    cleanups: list[Callable[[], None]],
    identities: set[int],
) -> None:
    for field_name in _RESET_SLICE_MATERIAL_FIELDS:
        material = _required_field(materialized, field_name, "reset provider slice")
        if type(material) is OptimizerResetTensorMaterial:
            source = _required_field(
                material,
                "little_endian_fp32_source",
                "reset tensor material",
            )
            _register_source_cleanup(source, cleanups, identities)


def _reset_material_source_cleanups(
    result: OptimizerResetMaterialResult,
) -> tuple[Callable[[], None], ...]:
    """Register each discoverable provider source immediately during admission."""

    cleanups: list[Callable[[], None]] = []
    identities: set[int] = set()
    try:
        slices = _required_field(result, "slices", "reset provider result")
        if type(slices) is not tuple:
            return ()
        for materialized in cast(tuple[object, ...], slices):
            if type(materialized) is not OptimizerResetSliceMaterial:
                continue
            _register_slice_source_cleanups(materialized, cleanups, identities)
    except BaseException:
        _suppress_cleanup_failures(*cleanups)
        raise
    return tuple(cleanups)


__all__ = ["decode_reset_fp32_source"]
