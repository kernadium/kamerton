"""Canonical persisted-format codec for Hybrid Blockwise AdamW8bit moments."""

import hashlib
from dataclasses import dataclass
from math import prod
from typing import Final, Literal, cast, final

import numpy as np
from numpy.typing import NDArray

from ...configuration import OptimizerVariant
from ...data_type import DataTypeError, FloatTensor, require_finite
from ...data_type.binary32 import BINARY32_FORMAT, round_ratio_to_ieee_bits
from ..ports import OptimizerError, OptimizerParameterMetadata
from ..tolerance.q8_tolerance_records import CODEC_BLOCK_SIZE, MomentKind
from ._codebook_data import (
    SIGNED_FIRST_MOMENT_CODEBOOK_WORD_HEX,
    UNSIGNED_SECOND_MOMENT_CODEBOOK_WORD_HEX,
)

type MomentCodeTensor = NDArray[np.uint8]
type OptimizerStorageEligibility = Literal["fp32_moment", "blockwise_q8_moment"]

Q8_MATRIX_ELEMENT_THRESHOLD: Final = 4096
SIGNED_CODEBOOK_SHA256: Final = "e732639a65f497b4ad684bb166a4467708255edd5207757de8b8f0c7e1fda89c"
UNSIGNED_CODEBOOK_SHA256: Final = "284627ec834de2ed9ae7938ba0c678234eb451b01f5cb053274000998db5b821"

_CODE_COUNT: Final = 256
_FLOAT32_FRACTION_BITS: Final = 23
_FLOAT32_FRACTION_MASK: Final = (1 << _FLOAT32_FRACTION_BITS) - 1
_FLOAT32_IMPLICIT_BIT: Final = 1 << _FLOAT32_FRACTION_BITS
_FLOAT32_SIGN_BIT: Final = 1 << 31
_FLOAT32_MAGNITUDE_MASK: Final = _FLOAT32_SIGN_BIT - 1
_FLOAT32_EXPONENT_FIELD_MASK: Final = (1 << 8) - 1
_FLOAT32_EXPONENT_BIAS: Final = 127
_SUBNORMAL_SCALE_POWER: Final = 149
_SIGNED_ZERO_CODE: Final = 127
_UNSIGNED_ZERO_CODE: Final = 0
_ENDPOINT_CODE: Final = 255
_MATRIX_RANK: Final = 2
_MATRIX_WEIGHT_ROLES: Final = frozenset(
    {
        "input_projection_weight",
        "block_up_projection_weight",
        "block_gate_projection_weight",
        "block_down_projection_weight",
        "output_projection_weight",
    }
)


def _readonly_float32(value: FloatTensor) -> FloatTensor:
    return np.frombuffer(value.tobytes(order="C"), dtype=np.float32).reshape(value.shape)


def _readonly_uint8(value: MomentCodeTensor) -> MomentCodeTensor:
    return np.frombuffer(value.tobytes(order="C"), dtype=np.uint8).reshape(value.shape)


def _float32_from_bits(raw_bits: int) -> np.float32:
    return cast(np.float32, np.asarray([raw_bits], dtype=np.uint32).view(np.float32)[0])


def _float32_bits(value: np.float32) -> int:
    return int(np.asarray(value).view(np.uint32).item())


def _round_rational_to_float32(
    numerator: int, denominator: int, *, negative_zero: bool = False
) -> np.float32:
    return _float32_from_bits(
        round_ratio_to_ieee_bits(
            numerator, denominator, BINARY32_FORMAT, negative_zero=negative_zero
        )
    )


def _float32_ratio(value: np.float32) -> tuple[int, int, bool]:
    raw_bits = _float32_bits(value)
    negative = bool(raw_bits & _FLOAT32_SIGN_BIT)
    exponent_field = (raw_bits >> _FLOAT32_FRACTION_BITS) & _FLOAT32_EXPONENT_FIELD_MASK
    fraction = raw_bits & _FLOAT32_FRACTION_MASK
    if exponent_field == 0:
        significand = fraction
        exponent = -_SUBNORMAL_SCALE_POWER
    else:
        significand = _FLOAT32_IMPLICIT_BIT | fraction
        exponent = exponent_field - _FLOAT32_EXPONENT_BIAS - _FLOAT32_FRACTION_BITS
    numerator = -significand if negative else significand
    if exponent >= 0:
        return numerator << exponent, 1, negative
    return numerator, 1 << -exponent, negative


def _float32_as_float64(value: np.float32) -> float:
    numerator, denominator, _ = _float32_ratio(value)
    return numerator / denominator


def _divide_float32_rne(numerator: np.float32, denominator: np.float32) -> np.float32:
    left_numerator, left_denominator, left_negative = _float32_ratio(numerator)
    right_numerator, right_denominator, right_negative = _float32_ratio(denominator)
    return _round_rational_to_float32(
        left_numerator * right_denominator,
        left_denominator * right_numerator,
        negative_zero=left_negative != right_negative,
    )


def _multiply_float32_rne(left: np.float32, right: np.float32) -> np.float32:
    left_numerator, left_denominator, left_negative = _float32_ratio(left)
    right_numerator, right_denominator, right_negative = _float32_ratio(right)
    return _round_rational_to_float32(
        left_numerator * right_numerator,
        left_denominator * right_denominator,
        negative_zero=left_negative != right_negative,
    )


def _require_kind(kind: MomentKind) -> None:
    if kind not in ("signed_first_moment", "unsigned_second_moment"):
        raise OptimizerError("moment kind is outside OPT-STATE-001")


def _require_finite_codec_tensor(value: FloatTensor, role: str) -> None:
    try:
        require_finite(value, role)
    except DataTypeError as error:
        raise OptimizerError(str(error)) from error


def _require_code_tensor(value: MomentCodeTensor) -> MomentCodeTensor:
    if not isinstance(value, np.ndarray) or value.dtype != np.dtype(np.uint8):
        raise OptimizerError("moment_code must be a NumPy tensor with dtype uint8")
    if value.size == 0:
        raise OptimizerError("moment_code must contain at least one element")
    return np.array(value, dtype=np.uint8, order="C", copy=True)


def _require_scale_tensor(value: FloatTensor, block_count: int) -> FloatTensor:
    if not isinstance(value, np.ndarray) or value.dtype != np.dtype(np.float32):
        raise OptimizerError("moment_scale must be a NumPy tensor with dtype float32")
    if value.shape != (block_count,):
        raise OptimizerError("moment_scale shape does not match the codec block count")
    captured = np.array(value, dtype=np.float32, order="C", copy=True)
    _require_finite_codec_tensor(captured, "moment_scale")
    raw_bits = captured.view(np.uint32)
    negative = (raw_bits & _FLOAT32_SIGN_BIT) != 0
    zero = (raw_bits & _FLOAT32_MAGNITUDE_MASK) == 0
    if bool((negative & ~zero).any()):
        raise OptimizerError("moment_scale entries must be nonnegative")
    if bool((negative & zero).any()):
        raise OptimizerError("moment_scale must use positive rather than negative zero")
    return captured


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class BlockwiseMomentEncoding:
    """Own canonical q8 codes and one fp32 scale per consecutive tensor-local block.

    Validation covers structure, canonical zero blocks, and necessary endpoint presence; it does
    not claim that every positive-scale code tuple belongs to the complete encoder-output image.
    """

    kind: MomentKind
    moment_code: MomentCodeTensor
    moment_scale: FloatTensor

    def __post_init__(self) -> None:
        _require_kind(self.kind)
        codes = _require_code_tensor(self.moment_code)
        block_count = (codes.size + CODEC_BLOCK_SIZE - 1) // CODEC_BLOCK_SIZE
        scales = _require_scale_tensor(self.moment_scale, block_count)
        zero_code = _SIGNED_ZERO_CODE if self.kind == "signed_first_moment" else _UNSIGNED_ZERO_CODE
        flat_codes = codes.reshape(-1)
        for block_number, scale in enumerate(scales):
            start = block_number * CODEC_BLOCK_SIZE
            stop = min(start + CODEC_BLOCK_SIZE, flat_codes.size)
            block_codes = flat_codes[start:stop]
            if _float32_bits(scale) == 0:
                if bool((block_codes != zero_code).any()):
                    raise OptimizerError("zero-scale block must use its canonical zero code")
            elif self.kind == "signed_first_moment":
                if not bool(((block_codes == 0) | (block_codes == _ENDPOINT_CODE)).any()):
                    raise OptimizerError("nonzero signed block must contain an endpoint code")
            elif not bool((block_codes == _ENDPOINT_CODE).any()):
                raise OptimizerError("nonzero unsigned block must contain endpoint code 255")
        object.__setattr__(self, "moment_code", _readonly_uint8(codes))
        object.__setattr__(self, "moment_scale", _readonly_float32(scales))


def _codebook_from_word_hex(word_hex: str) -> FloatTensor:
    words = tuple(int(word, 16) for word in word_hex.split())
    return np.asarray(words, dtype=np.uint32).view(np.float32)


def _expected_codebook_sha256(kind: MomentKind) -> str:
    return SIGNED_CODEBOOK_SHA256 if kind == "signed_first_moment" else UNSIGNED_CODEBOOK_SHA256


def verify_codebook(codebook: FloatTensor, kind: MomentKind) -> FloatTensor:
    """Return an immutable table only when its complete fp32 payload is authenticated."""

    _require_kind(kind)
    if not isinstance(codebook, np.ndarray) or codebook.dtype != np.dtype(np.float32):
        raise OptimizerError("codebook must be a NumPy tensor with dtype float32")
    if codebook.shape != (_CODE_COUNT,):
        raise OptimizerError("codebook must contain exactly 256 entries")
    captured = np.array(codebook, dtype=np.float32, order="C", copy=True)
    _require_finite_codec_tensor(captured, "codebook")
    if kind == "unsigned_second_moment" and bool((captured <= np.float32(0.0)).any()):
        raise OptimizerError("unsigned codebook entries must be positive")
    observed = hashlib.sha256(captured.astype("<f4", copy=False).tobytes(order="C")).hexdigest()
    if observed != _expected_codebook_sha256(kind):
        raise OptimizerError("codebook SHA-256 mismatch")
    return _readonly_float32(captured)


SIGNED_FIRST_MOMENT_CODEBOOK: Final = verify_codebook(
    _codebook_from_word_hex(SIGNED_FIRST_MOMENT_CODEBOOK_WORD_HEX), "signed_first_moment"
)
UNSIGNED_SECOND_MOMENT_CODEBOOK: Final = verify_codebook(
    _codebook_from_word_hex(UNSIGNED_SECOND_MOMENT_CODEBOOK_WORD_HEX), "unsigned_second_moment"
)


def _codebook_for(kind: MomentKind) -> FloatTensor:
    codebook = (
        SIGNED_FIRST_MOMENT_CODEBOOK
        if kind == "signed_first_moment"
        else UNSIGNED_SECOND_MOMENT_CODEBOOK
    )
    return verify_codebook(codebook, kind)


def _capture_moment(moment: FloatTensor, role: str) -> FloatTensor:
    if not isinstance(moment, np.ndarray) or moment.dtype != np.dtype(np.float32):
        raise OptimizerError(f"{role} must be a NumPy tensor with dtype float32")
    if moment.size == 0:
        raise OptimizerError(f"{role} must contain at least one element")
    captured = np.array(moment, dtype=np.float32, order="C", copy=True)
    _require_finite_codec_tensor(captured, role)
    return captured


def _nearest_code(normalized_value: np.float32, codebook: FloatTensor) -> int:
    distances = np.abs(codebook.astype(np.float64) - _float32_as_float64(normalized_value))
    return int(np.argmin(distances))


def _encode_nonzero_block(
    block: FloatTensor, scale: np.float32, kind: MomentKind, codebook: FloatTensor
) -> MomentCodeTensor:
    codes = np.empty(block.size, dtype=np.uint8)
    for offset, value in enumerate(block):
        value_bits = _float32_bits(value)
        if kind == "signed_first_moment" and value_bits & _FLOAT32_MAGNITUDE_MASK == 0:
            codes[offset] = _SIGNED_ZERO_CODE
        else:
            normalized = _divide_float32_rne(value, scale)
            codes[offset] = _nearest_code(normalized, codebook)
    return codes


def _encode_moment(moment: FloatTensor, kind: MomentKind) -> BlockwiseMomentEncoding:
    captured = _capture_moment(moment, kind.replace("_", " "))
    raw_magnitudes = captured.view(np.uint32) & _FLOAT32_MAGNITUDE_MASK
    if kind == "unsigned_second_moment" and bool(
        ((captured.view(np.uint32) & _FLOAT32_SIGN_BIT != 0) & (raw_magnitudes != 0)).any()
    ):
        raise OptimizerError("second moment entries must be nonnegative")
    codebook = _codebook_for(kind)
    flat_moment = captured.reshape(-1)
    flat_codes = np.empty(flat_moment.size, dtype=np.uint8)
    block_count = (flat_moment.size + CODEC_BLOCK_SIZE - 1) // CODEC_BLOCK_SIZE
    scales = np.zeros(block_count, dtype=np.float32)
    for block_number in range(block_count):
        start = block_number * CODEC_BLOCK_SIZE
        stop = min(start + CODEC_BLOCK_SIZE, flat_moment.size)
        block = flat_moment[start:stop]
        scale_bits = int(np.max(block.view(np.uint32) & _FLOAT32_MAGNITUDE_MASK))
        scale = _float32_from_bits(scale_bits)
        if scale_bits == 0:
            zero_code = _SIGNED_ZERO_CODE if kind == "signed_first_moment" else _UNSIGNED_ZERO_CODE
            flat_codes[start:stop] = zero_code
        else:
            scales[block_number] = scale
            flat_codes[start:stop] = _encode_nonzero_block(block, scale, kind, codebook)
    return BlockwiseMomentEncoding(
        kind=kind,
        moment_code=flat_codes.reshape(captured.shape),
        moment_scale=scales,
    )


def encode_first_moment(moment: FloatTensor) -> BlockwiseMomentEncoding:
    """Encode one finite fp32 signed first-moment tensor in tensor-local blocks."""

    return _encode_moment(moment, "signed_first_moment")


def encode_second_moment(moment: FloatTensor) -> BlockwiseMomentEncoding:
    """Encode one finite nonnegative fp32 second-moment tensor in tensor-local blocks."""

    return _encode_moment(moment, "unsigned_second_moment")


def decode_moment(encoding: BlockwiseMomentEncoding) -> FloatTensor:
    """Decode with exactly one fp32-rounded scale-table multiplication per element."""

    if type(encoding) is not BlockwiseMomentEncoding:
        raise OptimizerError("encoding must be a BlockwiseMomentEncoding")
    codebook = _codebook_for(encoding.kind)
    flat_codes = encoding.moment_code.reshape(-1)
    decoded = np.empty(flat_codes.size, dtype=np.float32)
    for element_number, code in enumerate(flat_codes):
        scale = encoding.moment_scale[element_number // CODEC_BLOCK_SIZE]
        decoded[element_number] = _multiply_float32_rne(scale, codebook[int(code)])
    return _readonly_float32(decoded.reshape(encoding.moment_code.shape))


def is_q8_eligible(spec: OptimizerParameterMetadata) -> bool:
    """Apply matrix-only threshold law to one prevalidated GRAPH-001 parameter specification."""

    try:
        kind = spec.kind
        graph_role = spec.graph_role
        shape = spec.shape
    except AttributeError as error:
        raise OptimizerError(
            "q8 eligibility requires optimizer-owned parameter metadata"
        ) from error
    if kind != "matrix_weight":
        return False
    if (
        graph_role not in _MATRIX_WEIGHT_ROLES
        or len(shape) != _MATRIX_RANK
        or any(type(dimension) is not int or dimension <= 0 for dimension in shape)
    ):
        raise OptimizerError("matrix q8 eligibility requires a canonical GRAPH-001 role and shape")
    return prod(shape) >= Q8_MATRIX_ELEMENT_THRESHOLD


def optimizer_storage_eligibility(
    optimizer_variant: OptimizerVariant,
    spec: OptimizerParameterMetadata,
) -> OptimizerStorageEligibility:
    """Derive current-variant moment storage only from authenticated graph facts."""

    if optimizer_variant == "adamw32":
        return "fp32_moment"
    if optimizer_variant == "hybrid_blockwise_adamw8bit":
        return "blockwise_q8_moment" if is_q8_eligible(spec) else "fp32_moment"
    raise OptimizerError("optimizer_variant is outside OPT-STATE-001")


def _encode_updated_q8_moment(
    *,
    logical: FloatTensor,
    previous: BlockwiseMomentEncoding,
    active: NDArray[np.bool_],
    second: bool,
) -> BlockwiseMomentEncoding:
    """Encode active/mixed blocks while retaining entirely frozen stored bytes."""

    flat_logical = logical.reshape(-1)
    flat_active = active.reshape(-1)
    next_codes = previous.moment_code.copy().reshape(-1)
    next_scales = previous.moment_scale.copy()
    for block_number in range(next_scales.size):
        start = block_number * CODEC_BLOCK_SIZE
        stop = min(start + CODEC_BLOCK_SIZE, flat_logical.size)
        if not bool(flat_active[start:stop].any()):
            continue
        encoded = (
            encode_second_moment(flat_logical[start:stop])
            if second
            else encode_first_moment(flat_logical[start:stop])
        )
        next_codes[start:stop] = encoded.moment_code.reshape(-1)
        next_scales[block_number] = encoded.moment_scale[0]
    return BlockwiseMomentEncoding(
        kind=previous.kind,
        moment_code=next_codes.reshape(logical.shape),
        moment_scale=next_scales,
    )


__all__ = [
    "CODEC_BLOCK_SIZE",
    "Q8_MATRIX_ELEMENT_THRESHOLD",
    "SIGNED_CODEBOOK_SHA256",
    "SIGNED_FIRST_MOMENT_CODEBOOK",
    "UNSIGNED_CODEBOOK_SHA256",
    "UNSIGNED_SECOND_MOMENT_CODEBOOK",
    "BlockwiseMomentEncoding",
    "MomentCodeTensor",
    "MomentKind",
    "OptimizerStorageEligibility",
    "decode_moment",
    "encode_first_moment",
    "encode_second_moment",
    "is_q8_eligible",
    "optimizer_storage_eligibility",
    "verify_codebook",
]
