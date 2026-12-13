"""Dependency-free FIPS 180-4 SHA-256 used for artifact authentication."""

from std.builtin.globals import global_constant
from std.collections import Array, List
from std.memory import Pointer

from kamerton_mojo.cryptography.sha256_shani import (
    _cpuid_has_sha_ni,
    _sha256_compress_blocks_shani,
)


comptime _ROUND_CONSTANTS: Array[UInt32, 64] = [
    0x428A2F98,
    0x71374491,
    0xB5C0FBCF,
    0xE9B5DBA5,
    0x3956C25B,
    0x59F111F1,
    0x923F82A4,
    0xAB1C5ED5,
    0xD807AA98,
    0x12835B01,
    0x243185BE,
    0x550C7DC3,
    0x72BE5D74,
    0x80DEB1FE,
    0x9BDC06A7,
    0xC19BF174,
    0xE49B69C1,
    0xEFBE4786,
    0x0FC19DC6,
    0x240CA1CC,
    0x2DE92C6F,
    0x4A7484AA,
    0x5CB0A9DC,
    0x76F988DA,
    0x983E5152,
    0xA831C66D,
    0xB00327C8,
    0xBF597FC7,
    0xC6E00BF3,
    0xD5A79147,
    0x06CA6351,
    0x14292967,
    0x27B70A85,
    0x2E1B2138,
    0x4D2C6DFC,
    0x53380D13,
    0x650A7354,
    0x766A0ABB,
    0x81C2C92E,
    0x92722C85,
    0xA2BFE8A1,
    0xA81A664B,
    0xC24B8B70,
    0xC76C51A3,
    0xD192E819,
    0xD6990624,
    0xF40E3585,
    0x106AA070,
    0x19A4C116,
    0x1E376C08,
    0x2748774C,
    0x34B0BCB5,
    0x391C0CB3,
    0x4ED8AA4A,
    0x5B9CCA4F,
    0x682E6FF3,
    0x748F82EE,
    0x78A5636F,
    0x84C87814,
    0x8CC70208,
    0x90BEFFFA,
    0xA4506CEB,
    0xBEF9A3F7,
    0xC67178F2,
]

comptime _INITIAL_STATE: Array[UInt32, 8] = [
    0x6A09E667,
    0xBB67AE85,
    0x3C6EF372,
    0xA54FF53A,
    0x510E527F,
    0x9B05688C,
    0x1F83D9AB,
    0x5BE0CD19,
]


@always_inline
def _rotate_right(value: UInt32, distance: UInt32) -> UInt32:
    return (value >> distance) | (value << (UInt32(32) - distance))


@always_inline
def _expand_schedule(mut schedule: Array[UInt32, 64]):
    """Expand words 0..15 of one FIPS 180-4 block into words 16..63."""

    for word_index in range(16, 64):
        var previous = schedule[word_index - 15]
        var sigma_zero = (
            _rotate_right(previous, 7)
            ^ _rotate_right(previous, 18)
            ^ (previous >> UInt32(3))
        )
        previous = schedule[word_index - 2]
        var sigma_one = (
            _rotate_right(previous, 17)
            ^ _rotate_right(previous, 19)
            ^ (previous >> UInt32(10))
        )
        schedule[word_index] = (
            schedule[word_index - 16]
            + sigma_zero
            + schedule[word_index - 7]
            + sigma_one
        )


def _message_schedule_ptr(
    data_ptr: Pointer[UInt8, ImmutAnyOrigin], chunk_start: Int
) -> Array[UInt32, 64]:
    var schedule = Array[UInt32, 64](fill=0)
    for word_index in range(16):
        var offset = chunk_start + word_index * 4
        schedule[word_index] = (
            (UInt32(data_ptr.unsafe_offset(offset)[]) << UInt32(24))
            | (UInt32(data_ptr.unsafe_offset(offset + 1)[]) << UInt32(16))
            | (UInt32(data_ptr.unsafe_offset(offset + 2)[]) << UInt32(8))
            | UInt32(data_ptr.unsafe_offset(offset + 3)[])
        )
    _expand_schedule(schedule)
    return schedule^


def _compress_blocks(
    mut state: Array[UInt32, 8],
    data_ptr: Pointer[UInt8, ImmutAnyOrigin],
    num_blocks: Int,
    use_shani: Bool,
):
    if num_blocks <= 0:
        return
    if use_shani:
        _sha256_compress_blocks_shani(state, data_ptr, num_blocks)
        return
    for block_idx in range(num_blocks):
        _compress(state, _message_schedule_ptr(data_ptr, block_idx * 64))


@always_inline
def _compress(
    mut state: Array[UInt32, 8],
    schedule: Array[UInt32, 64],
):
    var working_zero = state[0]
    var working_one = state[1]
    var working_two = state[2]
    var working_three = state[3]
    var working_four = state[4]
    var working_five = state[5]
    var working_six = state[6]
    var working_seven = state[7]
    for round_index in range(64):
        var sum_one = (
            _rotate_right(working_four, 6)
            ^ _rotate_right(working_four, 11)
            ^ _rotate_right(working_four, 25)
        )
        var choose = (working_four & working_five) ^ (
            (~working_four) & working_six
        )
        var temporary_one = (
            working_seven
            + sum_one
            + choose
            + global_constant[_ROUND_CONSTANTS]()[round_index]
            + schedule[round_index]
        )
        var sum_zero = (
            _rotate_right(working_zero, 2)
            ^ _rotate_right(working_zero, 13)
            ^ _rotate_right(working_zero, 22)
        )
        var temporary_two = sum_zero + (
            (working_zero & working_one)
            ^ (working_zero & working_two)
            ^ (working_one & working_two)
        )
        working_seven = working_six
        working_six = working_five
        working_five = working_four
        working_four = working_three + temporary_one
        working_three = working_two
        working_two = working_one
        working_one = working_zero
        working_zero = temporary_one + temporary_two
    state[0] = state[0] + working_zero
    state[1] = state[1] + working_one
    state[2] = state[2] + working_two
    state[3] = state[3] + working_three
    state[4] = state[4] + working_four
    state[5] = state[5] + working_five
    state[6] = state[6] + working_six
    state[7] = state[7] + working_seven


def _sha256(bytes: List[UInt8]) raises -> List[UInt8]:
    """Return the 32-byte SHA-256 digest of a complete in-memory message."""
    if UInt64(len(bytes)) > UInt64.MAX // UInt64(8):
        raise Error("SHA-256 message length overflows unsigned-64 bits")
    var stream = _Sha256Stream()
    stream.update(bytes, len(bytes))
    return stream._finish_digest()


struct _Sha256Stream(Movable):
    """Bounded incremental transport using the same FIPS compression primitive."""

    var _state: Array[UInt32, 8]
    var _pending: List[UInt8]
    var _byte_count: UInt64
    var _finished: Bool
    var _use_shani: Bool

    def __init__(out self):
        self._state = materialize[_INITIAL_STATE]()
        self._pending = List[UInt8](capacity=64)
        self._byte_count = 0
        self._finished = False
        self._use_shani = _cpuid_has_sha_ni()

    def _drain_pending(
        mut self, data_ptr: Pointer[UInt8, ImmutAnyOrigin], count: Int
    ) -> Int:
        var cursor = 0
        if len(self._pending) == 0:
            return 0
        while cursor < count and len(self._pending) < 64:
            self._pending.append(data_ptr.unsafe_offset(cursor)[])
            cursor += 1
        if len(self._pending) == 64:
            var pend_ptr = (
                self._pending.unsafe_ptr()
                .as_imm()
                .unsafe_origin_cast[ImmutAnyOrigin]()
            )
            _compress_blocks(self._state, pend_ptr, 1, self._use_shani)
            self._pending.clear()
        return cursor

    def update_ptr(
        mut self, data_ptr: Pointer[UInt8, ImmutAnyOrigin], count: Int
    ) raises:
        if self._finished or count < 0:
            raise Error("sha256_stream_input_invalid")
        if UInt64(count) > UInt64.MAX // 8 - self._byte_count:
            raise Error("sha256_stream_length_overflow")
        if count == 0:
            return
        self._byte_count += UInt64(count)
        var cursor = self._drain_pending(data_ptr, count)
        var full_blocks = (count - cursor) // 64
        if full_blocks > 0:
            _compress_blocks(
                self._state,
                data_ptr.unsafe_offset(cursor),
                full_blocks,
                self._use_shani,
            )
            cursor += full_blocks * 64
        while cursor < count:
            self._pending.append(data_ptr.unsafe_offset(cursor)[])
            cursor += 1

    def update(mut self, bytes: List[UInt8], count: Int) raises:
        if count < 0 or count > len(bytes):
            raise Error("sha256_stream_input_invalid")
        if count == 0:
            if self._finished:
                raise Error("sha256_stream_input_invalid")
            return
        self.update_ptr(
            bytes.unsafe_ptr().as_imm().unsafe_origin_cast[ImmutAnyOrigin](),
            count,
        )
        _ = len(bytes)

    def update_u32_words(
        mut self,
        mut chunk: List[UInt8],
        storage_bits: List[UInt64],
        count: Int,
    ) raises:
        if len(chunk) < 4 or len(chunk) % 4 != 0 or count > len(storage_bits):
            raise Error("sha256_stream_input_invalid")
        var fill_offset = 0
        for index in range(count):
            var bits = UInt32(storage_bits[index])
            chunk[fill_offset] = UInt8(bits)
            chunk[fill_offset + 1] = UInt8(bits >> UInt32(8))
            chunk[fill_offset + 2] = UInt8(bits >> UInt32(16))
            chunk[fill_offset + 3] = UInt8(bits >> UInt32(24))
            fill_offset += 4
            if fill_offset == len(chunk):
                self.update(chunk, fill_offset)
                fill_offset = 0
        if fill_offset > 0:
            self.update(chunk, fill_offset)

    def finish_into_array(mut self, mut out_digest: Array[UInt8, 32]) raises:
        if self._finished:
            raise Error("sha256_stream_already_finished")
        self._finished = True
        self._pending.append(0x80)
        while len(self._pending) % 64 != 56:
            self._pending.append(0)
        var bits = self._byte_count * UInt64(8)
        for index in range(8):
            self._pending.append(UInt8(bits >> UInt64(56 - index * 8)))
        var pend_ptr = (
            self._pending.unsafe_ptr()
            .as_imm()
            .unsafe_origin_cast[ImmutAnyOrigin]()
        )
        _compress_blocks(
            self._state, pend_ptr, len(self._pending) // 64, self._use_shani
        )
        _ = len(self._pending)
        for index in range(8):
            var word = self._state[index]
            out_digest[4 * index] = UInt8(word >> UInt32(24))
            out_digest[4 * index + 1] = UInt8(word >> UInt32(16))
            out_digest[4 * index + 2] = UInt8(word >> UInt32(8))
            out_digest[4 * index + 3] = UInt8(word)

    def _finish_digest(mut self) raises -> List[UInt8]:
        var raw = Array[UInt8, 32](fill=UInt8(0))
        self.finish_into_array(raw)
        var digest = List[UInt8](capacity=32)
        for idx in range(32):
            digest.append(raw[idx])
        return digest^

    def finish_hex(mut self) raises -> String:
        return _digest_hex(self._finish_digest())


def _array_digest_hex(digest: Array[UInt8, 32]) raises -> String:
    var alphabet = String("0123456789abcdef").as_bytes()
    var encoded = List[UInt8](capacity=64)
    for idx in range(32):
        var value = digest[idx]
        encoded.append(alphabet[Int(value >> UInt8(4))])
        encoded.append(alphabet[Int(value & UInt8(0x0F))])
    return String(from_utf8=encoded)


def _sha256_ptr_into_array(
    data_ptr: Pointer[UInt8, ImmutAnyOrigin],
    count: Int,
    mut out_digest: Array[UInt8, 32],
) -> Bool:
    """Hash count bytes at data_ptr into out_digest; return False on error."""
    if count < 0 or UInt64(count) > UInt64.MAX // UInt64(8):
        return False
    try:
        var stream = _Sha256Stream()
        stream.update_ptr(data_ptr, count)
        stream.finish_into_array(out_digest)
        return True
    except _:
        return False


def _sha256_ptr_hex(
    data_ptr: Pointer[UInt8, ImmutAnyOrigin], count: Int
) raises -> String:
    """Return the lowercase hexadecimal SHA-256 of count bytes at data_ptr."""
    var raw = Array[UInt8, 32](fill=UInt8(0))
    if not _sha256_ptr_into_array(data_ptr, count, raw):
        raise Error("SHA-256 message length overflows unsigned-64 bits")
    return _array_digest_hex(raw)


def _digest_hex(digest: List[UInt8]) raises -> String:
    var alphabet = String("0123456789abcdef").as_bytes()
    var encoded = List[UInt8](capacity=64)
    for value in digest:
        encoded.append(alphabet[Int(value >> UInt8(4))])
        encoded.append(alphabet[Int(value & UInt8(0x0F))])
    return String(from_utf8=encoded)


def _sha256_hex(bytes: List[UInt8]) raises -> String:
    """Return the lowercase hexadecimal SHA-256 identity."""
    var digest = _sha256(bytes)
    return _digest_hex(digest)


def _is_lowercase_sha256(value: String) -> Bool:
    """Return True when value is an exact 64-byte lowercase hexadecimal digest."""
    var bytes = value.as_bytes()
    if len(bytes) != 64:
        return False
    for byte in bytes:
        if not (
            (byte >= UInt8(ord("0")) and byte <= UInt8(ord("9")))
            or (byte >= UInt8(ord("a")) and byte <= UInt8(ord("f")))
        ):
            return False
    return True
