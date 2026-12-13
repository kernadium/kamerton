"""The q8 per-element format, written once for the host codec and the GPU device program.

One value's share of its block scale, the code of one value under its block scale, and the
value of one code. The block loops stay with their callers: the host codec walks a block
serially, the GPU device program gives each element a thread. The host reads its
fixed word table directly; the device reads the same words from the authenticated
little-endian upload.
"""

from std.collections import Array
from std.math import isfinite
from std.memory import Pointer, bitcast
from kamerton_mojo.data_type.ordered_fp32 import _divide32, _multiply32

# hardware: not_hardware contract: OPT-STATE-001 q8 block of 256 values.
comptime _Q8_BLOCK_SIZE = 256
comptime _Q8_FP32_SIGN_BIT = UInt32(0x80000000)
comptime _Q8_FP32_MAGNITUDE_MASK = UInt32(0x7FFFFFFF)
comptime _Q8_FP32_INFINITY_BITS = UInt32(0x7F800000)
# A block holding a non-finite value, or a negative second moment, has no scale.
comptime _Q8_INVALID_SCALE_BITS = UInt32(0xFFFFFFFF)
comptime _Q8_SIGNED_ZERO_CODE = UInt8(127)
comptime _Q8_UNSIGNED_ZERO_CODE = UInt8(0)


trait _Q8Codebook:
    def value(self, code: UInt8) -> Float32:
        ...


@fieldwise_init
struct _Q8WordCodebook(Movable, _Q8Codebook):
    var words: Array[UInt32, 256]

    @always_inline
    def value(self, code: UInt8) -> Float32:
        return bitcast[DType.float32](self.words[Int(code)])


struct _Q8PackedCodebook(ImplicitlyCopyable, _Q8Codebook):
    """Short-lived view; the caller retains the upload buffer for every lookup."""

    var _bytes: Pointer[UInt8, MutUntrackedOrigin]

    @always_inline
    def __init__(out self, bytes: Pointer[UInt8, MutAnyOrigin]):
        self._bytes = bytes.unsafe_origin_cast[MutUntrackedOrigin]()

    @always_inline
    def value(self, code: UInt8) -> Float32:
        var offset = 4 * Int(code)
        var bits = (
            UInt32(self._bytes.unsafe_offset(offset)[])
            | (UInt32(self._bytes.unsafe_offset(offset + 1)[]) << UInt32(8))
            | (UInt32(self._bytes.unsafe_offset(offset + 2)[]) << UInt32(16))
            | (UInt32(self._bytes.unsafe_offset(offset + 3)[]) << UInt32(24))
        )
        return bitcast[DType.float32](bits)


@always_inline
def _q8_zero_code(second_moment: Int32) -> UInt8:
    return (
        _Q8_UNSIGNED_ZERO_CODE if second_moment != 0 else _Q8_SIGNED_ZERO_CODE
    )


@always_inline
def _q8_scale_word_is_valid(bits: UInt32) -> Bool:
    """True when a stored block scale word is finite and non-negative."""
    return (bits & _Q8_FP32_SIGN_BIT) == 0 and (
        bits & _Q8_FP32_MAGNITUDE_MASK
    ) < _Q8_FP32_INFINITY_BITS


@always_inline
def _q8_is_endpoint_code(code: UInt8, second_moment: Int32) -> Bool:
    """True when a code reaches the +1 or (for first moment) -1 endpoint."""
    return code == UInt8(255) or (second_moment == 0 and code == UInt8(0))


@always_inline
def _nearest_q8_code[
    CodebookType: _Q8Codebook
](normalized: Float32, codebook: CodebookType) -> UInt8:
    """The nearest code by binary64 distance; a tie keeps the lower code."""
    var exact = Float64(normalized)
    var low = 0
    var high = 256
    while low < high:
        var middle = (low + high) // 2
        if Float64(codebook.value(UInt8(middle))) < exact:
            low = middle + 1
        else:
            high = middle
    if low == 0:
        return UInt8(0)
    if low == 256:
        return UInt8(255)
    var lower_distance = exact - Float64(codebook.value(UInt8(low - 1)))
    var upper_distance = Float64(codebook.value(UInt8(low))) - exact
    return UInt8(low) if upper_distance < lower_distance else UInt8(low - 1)


@always_inline
def _q8_magnitude_bits(value: Float32, second_moment: Int32) -> UInt32:
    """One value's share of its block scale: its FP32 magnitude, or the invalid marker."""
    var bits = bitcast[DType.uint32](value)
    var magnitude = bits & _Q8_FP32_MAGNITUDE_MASK
    if not isfinite(value) or (
        second_moment != 0
        and (bits & _Q8_FP32_SIGN_BIT) != 0
        and magnitude != 0
    ):
        return _Q8_INVALID_SCALE_BITS
    return magnitude


@always_inline
def _encode_q8_value[
    CodebookType: _Q8Codebook
](
    value: Float32,
    scale_bits: UInt32,
    second_moment: Int32,
    codebook: CodebookType,
) -> UInt8:
    """One value's code under its block's valid scale (the block maximum magnitude)."""
    if scale_bits == 0:
        return _q8_zero_code(second_moment)
    if (bitcast[DType.uint32](value) & _Q8_FP32_MAGNITUDE_MASK) == 0:
        return _q8_zero_code(second_moment)
    return _nearest_q8_code(
        _divide32(value, bitcast[DType.float32](scale_bits)), codebook
    )


@always_inline
def _decode_q8_element[
    CodebookType: _Q8Codebook
](code: UInt8, scale: Float32, codebook: CodebookType) -> Float32:
    """One code's value: one R32 multiply of the block scale and the table value."""
    return _multiply32(scale, codebook.value(code))
