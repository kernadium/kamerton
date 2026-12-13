"""Runtime-guarded x86 SHA-NI block compression for FIPS 180-4 SHA-256."""

from std.collections import Array
from std.memory import Pointer, bitcast
from std.sys import CompilationTarget, inlined_assembly


@fieldwise_init
struct _CpuidRegs(TrivialRegisterPassable):
    var eax: UInt32
    var ebx: UInt32
    var ecx: UInt32
    var edx: UInt32


@always_inline
def _cpuid(leaf: UInt32, subleaf: UInt32) -> _CpuidRegs:
    return inlined_assembly[
        "cpuid",
        _CpuidRegs,
        constraints="={eax},={ebx},={ecx},={edx},0,2",
        has_side_effect=False,
    ](leaf, subleaf)


def _cpuid_has_sha_ni() -> Bool:
    """Return True when the running x86 CPU advertises SSSE3, SSE4.1, and SHA."""
    comptime if not CompilationTarget.is_x86():
        return False
    var leaf0 = _cpuid(UInt32(0), UInt32(0))
    if leaf0.eax < UInt32(7):
        return False
    var leaf1 = _cpuid(UInt32(1), UInt32(0))
    var sse_mask = (UInt32(1) << UInt32(9)) | (UInt32(1) << UInt32(19))
    if (leaf1.ecx & sse_mask) != sse_mask:
        return False
    var leaf7 = _cpuid(UInt32(7), UInt32(0))
    return (leaf7.ebx & (UInt32(1) << UInt32(29))) != UInt32(0)


@always_inline
def _shani_rnds2(
    state1: SIMD[DType.uint32, 4],
    state0: SIMD[DType.uint32, 4],
    msg_plus_k: SIMD[DType.uint32, 4],
) -> SIMD[DType.uint32, 4]:
    return inlined_assembly[
        "sha256rnds2 %xmm0, $2, $0",
        SIMD[DType.uint32, 4],
        constraints="=x,0,x,{xmm0}",
        has_side_effect=False,
    ](state1, state0, msg_plus_k)


@always_inline
def _shani_msg1(
    left: SIMD[DType.uint32, 4], right: SIMD[DType.uint32, 4]
) -> SIMD[DType.uint32, 4]:
    return inlined_assembly[
        "sha256msg1 $2, $0",
        SIMD[DType.uint32, 4],
        constraints="=x,0,x",
        has_side_effect=False,
    ](left, right)


@always_inline
def _shani_msg2(
    left: SIMD[DType.uint32, 4], right: SIMD[DType.uint32, 4]
) -> SIMD[DType.uint32, 4]:
    return inlined_assembly[
        "sha256msg2 $2, $0",
        SIMD[DType.uint32, 4],
        constraints="=x,0,x",
        has_side_effect=False,
    ](left, right)


@always_inline
def _palignr4(
    high: SIMD[DType.uint32, 4], low: SIMD[DType.uint32, 4]
) -> SIMD[DType.uint32, 4]:
    return inlined_assembly[
        "palignr $$4, $2, $0",
        SIMD[DType.uint32, 4],
        constraints="=x,0,x",
        has_side_effect=False,
    ](high, low)


@always_inline
def _bswap_u32x4(value: SIMD[DType.uint32, 4]) -> SIMD[DType.uint32, 4]:
    var byte0 = (value & UInt32(0x000000FF)) << UInt32(24)
    var byte1 = (value & UInt32(0x0000FF00)) << UInt32(8)
    var byte2 = (value & UInt32(0x00FF0000)) >> UInt32(8)
    var byte3 = (value & UInt32(0xFF000000)) >> UInt32(24)
    return byte0 | byte1 | byte2 | byte3


@always_inline
def _shani_step4[
    round_k0: UInt32, round_k1: UInt32, round_k2: UInt32, round_k3: UInt32
](
    mut state_abef: SIMD[DType.uint32, 4],
    mut state_cdgh: SIMD[DType.uint32, 4],
    words: SIMD[DType.uint32, 4],
):
    var msg = words + SIMD[DType.uint32, 4](
        round_k0, round_k1, round_k2, round_k3
    )
    state_cdgh = _shani_rnds2(state_cdgh, state_abef, msg)
    msg = msg.shuffle[2, 3, 0, 1]()
    state_abef = _shani_rnds2(state_abef, state_cdgh, msg)


@always_inline
def _shani_step4_sched[
    round_k0: UInt32, round_k1: UInt32, round_k2: UInt32, round_k3: UInt32
](
    mut state_abef: SIMD[DType.uint32, 4],
    mut state_cdgh: SIMD[DType.uint32, 4],
    current_words: SIMD[DType.uint32, 4],
    previous_words: SIMD[DType.uint32, 4],
    mut next_words: SIMD[DType.uint32, 4],
):
    var msg = current_words + SIMD[DType.uint32, 4](
        round_k0, round_k1, round_k2, round_k3
    )
    state_cdgh = _shani_rnds2(state_cdgh, state_abef, msg)
    next_words = _shani_msg2(
        next_words + _palignr4(current_words, previous_words), current_words
    )
    msg = msg.shuffle[2, 3, 0, 1]()
    state_abef = _shani_rnds2(state_abef, state_cdgh, msg)


@always_inline
def _shani_load_word_quad(
    block_ptr: Pointer[UInt8, ImmutAnyOrigin], byte_offset: Int
) -> SIMD[DType.uint32, 4]:
    return _bswap_u32x4(
        bitcast[DType.uint32, 4](block_ptr.unsafe_load[width=16](byte_offset))
    )


@always_inline
def _shani_compress_one_block(
    mut state_abef: SIMD[DType.uint32, 4],
    mut state_cdgh: SIMD[DType.uint32, 4],
    block_ptr: Pointer[UInt8, ImmutAnyOrigin],
):
    var abef_save = state_abef
    var cdgh_save = state_cdgh
    var msg0 = _shani_load_word_quad(block_ptr, 0)
    var msg1 = _shani_load_word_quad(block_ptr, 16)
    var msg2 = _shani_load_word_quad(block_ptr, 32)
    var msg3 = _shani_load_word_quad(block_ptr, 48)
    _shani_step4[0x428A2F98, 0x71374491, 0xB5C0FBCF, 0xE9B5DBA5](
        state_abef, state_cdgh, msg0
    )
    _shani_step4[0x3956C25B, 0x59F111F1, 0x923F82A4, 0xAB1C5ED5](
        state_abef, state_cdgh, msg1
    )
    msg0 = _shani_msg1(msg0, msg1)
    _shani_step4[0xD807AA98, 0x12835B01, 0x243185BE, 0x550C7DC3](
        state_abef, state_cdgh, msg2
    )
    msg1 = _shani_msg1(msg1, msg2)
    _shani_step4_sched[0x72BE5D74, 0x80DEB1FE, 0x9BDC06A7, 0xC19BF174](
        state_abef, state_cdgh, msg3, msg2, msg0
    )
    msg2 = _shani_msg1(msg2, msg3)
    _shani_step4_sched[0xE49B69C1, 0xEFBE4786, 0x0FC19DC6, 0x240CA1CC](
        state_abef, state_cdgh, msg0, msg3, msg1
    )
    msg3 = _shani_msg1(msg3, msg0)
    _shani_step4_sched[0x2DE92C6F, 0x4A7484AA, 0x5CB0A9DC, 0x76F988DA](
        state_abef, state_cdgh, msg1, msg0, msg2
    )
    msg0 = _shani_msg1(msg0, msg1)
    _shani_step4_sched[0x983E5152, 0xA831C66D, 0xB00327C8, 0xBF597FC7](
        state_abef, state_cdgh, msg2, msg1, msg3
    )
    msg1 = _shani_msg1(msg1, msg2)
    _shani_step4_sched[0xC6E00BF3, 0xD5A79147, 0x06CA6351, 0x14292967](
        state_abef, state_cdgh, msg3, msg2, msg0
    )
    msg2 = _shani_msg1(msg2, msg3)
    _shani_step4_sched[0x27B70A85, 0x2E1B2138, 0x4D2C6DFC, 0x53380D13](
        state_abef, state_cdgh, msg0, msg3, msg1
    )
    msg3 = _shani_msg1(msg3, msg0)
    _shani_step4_sched[0x650A7354, 0x766A0ABB, 0x81C2C92E, 0x92722C85](
        state_abef, state_cdgh, msg1, msg0, msg2
    )
    msg0 = _shani_msg1(msg0, msg1)
    _shani_step4_sched[0xA2BFE8A1, 0xA81A664B, 0xC24B8B70, 0xC76C51A3](
        state_abef, state_cdgh, msg2, msg1, msg3
    )
    msg1 = _shani_msg1(msg1, msg2)
    _shani_step4_sched[0xD192E819, 0xD6990624, 0xF40E3585, 0x106AA070](
        state_abef, state_cdgh, msg3, msg2, msg0
    )
    msg2 = _shani_msg1(msg2, msg3)
    _shani_step4_sched[0x19A4C116, 0x1E376C08, 0x2748774C, 0x34B0BCB5](
        state_abef, state_cdgh, msg0, msg3, msg1
    )
    msg3 = _shani_msg1(msg3, msg0)
    _shani_step4_sched[0x391C0CB3, 0x4ED8AA4A, 0x5B9CCA4F, 0x682E6FF3](
        state_abef, state_cdgh, msg1, msg0, msg2
    )
    _shani_step4_sched[0x748F82EE, 0x78A5636F, 0x84C87814, 0x8CC70208](
        state_abef, state_cdgh, msg2, msg1, msg3
    )
    _shani_step4[0x90BEFFFA, 0xA4506CEB, 0xBEF9A3F7, 0xC67178F2](
        state_abef, state_cdgh, msg3
    )
    state_abef = state_abef + abef_save
    state_cdgh = state_cdgh + cdgh_save


def _sha256_compress_blocks_shani(
    mut state: Array[UInt32, 8],
    data_ptr: Pointer[UInt8, ImmutAnyOrigin],
    num_blocks: Int,
):
    """Compress num_blocks contiguous 64-byte FIPS 180-4 blocks using SHA-NI."""
    comptime if not CompilationTarget.is_x86():
        return
    var state_abef = SIMD[DType.uint32, 4](
        state[5], state[4], state[1], state[0]
    )
    var state_cdgh = SIMD[DType.uint32, 4](
        state[7], state[6], state[3], state[2]
    )
    for block_index in range(num_blocks):
        _shani_compress_one_block(
            state_abef, state_cdgh, data_ptr.unsafe_offset(block_index * 64)
        )
    state[0] = state_abef[3]
    state[1] = state_abef[2]
    state[2] = state_cdgh[3]
    state[3] = state_cdgh[2]
    state[4] = state_abef[1]
    state[5] = state_abef[0]
    state[6] = state_cdgh[1]
    state[7] = state_cdgh[0]
