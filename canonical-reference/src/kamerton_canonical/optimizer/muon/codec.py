"""Cohort-aligned linear q8 Muon momentum, with exact quotient/RNE encoding."""

from dataclasses import dataclass
from typing import final

import numpy as np
from numpy.typing import NDArray

from ...configuration import GraphParameterRole
from ...data_type import FloatTensor
from ..ports import OptimizerError
from ..state_persistence.codec import _divide_float32_rne, _multiply_float32_rne
from .blocks import muon_blocks, muon_scale_shape
from .codebook import MUON_MAXIMUM_CODE, MUON_ZERO_CODE, muon_codebook


def _snapshot(value: np.ndarray) -> np.ndarray:
    return np.frombuffer(value.tobytes(order="C"), dtype=value.dtype).reshape(value.shape)


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class MuonMomentumEncoding:
    """Own immutable logical-shape codes and exact rank-two neuronal block scales."""

    parameter_role: GraphParameterRole
    moment_code: NDArray[np.uint8]
    moment_scale: FloatTensor

    def __post_init__(self) -> None:
        codes, scales = self.moment_code, self.moment_scale
        if not isinstance(codes, np.ndarray) or codes.dtype != np.dtype(np.uint8):
            raise OptimizerError("Muon moment_code must be a uint8 tensor")
        shape = muon_scale_shape(codes.shape, self.parameter_role)
        if (
            not isinstance(scales, np.ndarray)
            or scales.dtype != np.dtype(np.float32)
            or scales.shape != shape
            or not bool(np.isfinite(scales).all())
            or bool(np.signbit(scales).any())
        ):
            raise OptimizerError("Muon moment_scale must have its exact finite nonnegative shape")
        codes, scales = _snapshot(codes), _snapshot(scales)
        if bool((codes > MUON_MAXIMUM_CODE).any()):
            raise OptimizerError("Muon momentum code255 is reserved")
        for index, coordinate in muon_blocks(codes.shape, self.parameter_role):
            block = codes[index]
            if scales[coordinate] == np.float32(0.0):
                if bool((block != MUON_ZERO_CODE).any()):
                    raise OptimizerError("Muon zero-scale block must have canonical code127")
            elif not bool(((block == 0) | (block == MUON_MAXIMUM_CODE)).any()):
                raise OptimizerError("Muon positive-scale block must contain an endpoint")
        object.__setattr__(self, "moment_code", codes)
        object.__setattr__(self, "moment_scale", scales)


def authenticate_muon_momentum(value: object) -> MuonMomentumEncoding:
    """Snapshot and revalidate exact stored bytes, including forged exact-type values."""
    if type(value) is not MuonMomentumEncoding:
        raise OptimizerError("Muon momentum must use its exact encoding type")
    try:
        return MuonMomentumEncoding(
            parameter_role=value.parameter_role,
            moment_code=value.moment_code,
            moment_scale=value.moment_scale,
        )
    except AttributeError as error:
        raise OptimizerError("Muon momentum must be a complete encoding") from error


def decode_muon_momentum(value: MuonMomentumEncoding) -> FloatTensor:
    """Authenticate representation without imposing a decode/re-encode fixed point."""
    captured = authenticate_muon_momentum(value)
    table = muon_codebook()
    decoded = np.empty(captured.moment_code.shape, dtype=np.float32)
    for index, coordinate in muon_blocks(decoded.shape, captured.parameter_role):
        block = captured.moment_code[index]
        output = np.empty(block.shape, dtype=np.float32)
        for element_number, code in enumerate(block):
            # contract: code127 decodes to positive zero, independent of scale.
            output[element_number] = (
                np.float32(0.0)
                if code == MUON_ZERO_CODE
                else _multiply_float32_rne(captured.moment_scale[coordinate], table[int(code)])
            )
        decoded[index] = output
    return _snapshot(decoded)


def _encode_block(values: FloatTensor) -> tuple[NDArray[np.uint8], np.float32]:
    scale = np.float32(max(abs(float(value)) for value in values))
    codes = np.full(values.shape, MUON_ZERO_CODE, dtype=np.uint8)
    if scale != np.float32(0.0):
        for element_number, value in enumerate(values):
            normalized = _divide_float32_rne(value, scale)
            scaled = _multiply_float32_rne(np.float32(MUON_ZERO_CODE), normalized)
            integer = round(float(scaled))
            if not -MUON_ZERO_CODE <= integer <= MUON_ZERO_CODE:
                raise OptimizerError("Muon encoded momentum is outside its linear domain")
            codes[element_number] = integer + MUON_ZERO_CODE
    return codes, scale


def encode_muon_momentum(
    values: FloatTensor,
    parameter_role: GraphParameterRole,
    *,
    previous: MuonMomentumEncoding | None = None,
    active: NDArray[np.bool_] | None = None,
) -> MuonMomentumEncoding:
    """Encode updated blocks once, preserving every wholly frozen stored block."""
    if (
        not isinstance(values, np.ndarray)
        or values.dtype != np.dtype(np.float32)
        or not bool(np.isfinite(values).all())
    ):
        raise OptimizerError("Muon momentum must contain finite binary32 values")
    shape = muon_scale_shape(values.shape, parameter_role)
    codes = np.full(values.shape, MUON_ZERO_CODE, dtype=np.uint8)
    scales = np.zeros(shape, dtype=np.float32)
    if previous is not None:
        previous = authenticate_muon_momentum(previous)
        if previous.parameter_role != parameter_role or previous.moment_code.shape != values.shape:
            raise OptimizerError("Muon previous momentum layout differs")
        codes = previous.moment_code.copy()
        scales = previous.moment_scale.copy()
    if active is not None and (
        not isinstance(active, np.ndarray)
        or active.dtype != np.dtype(np.bool_)
        or active.shape != values.shape
    ):
        raise OptimizerError("Muon momentum active mask differs from its parameter")
    for index, coordinate in muon_blocks(values.shape, parameter_role):
        if active is not None:
            selected = active[index]
            if not bool(selected.any()):
                if previous is None:
                    raise OptimizerError("Frozen Muon momentum requires prior stored bytes")
                continue
            if not bool(selected.all()):
                raise OptimizerError("Muon momentum blocks require complete cohort selection")
        codes[index], scales[coordinate] = _encode_block(values[index])
    return MuonMomentumEncoding(
        parameter_role=parameter_role, moment_code=codes, moment_scale=scales
    )
