"""Backend-free Philox4x32-10 permutation leaf."""


comptime _FIRST_MULTIPLIER = UInt32(0xD2511F53)
comptime _SECOND_MULTIPLIER = UInt32(0xCD9E8D57)
comptime _FIRST_KEY_INCREMENT = UInt32(0x9E3779B9)
comptime _SECOND_KEY_INCREMENT = UInt32(0xBB67AE85)
comptime _ROUND_COUNT = 10


@fieldwise_init
struct _PhiloxBlock(ImplicitlyCopyable):
    """Own the four words of one permutation input or result."""

    var word_zero: UInt32
    var word_one: UInt32
    var word_two: UInt32
    var word_three: UInt32

    def _word(self, lane: UInt8) -> UInt32:
        if lane == 0:
            return self.word_zero
        if lane == 1:
            return self.word_one
        if lane == 2:
            return self.word_two
        return self.word_three


def _low_word(value: UInt64) -> UInt32:
    return UInt32(value & UInt64(0xFFFFFFFF))


def _high_word(value: UInt64) -> UInt32:
    return UInt32(value >> UInt64(32))


def _philox4x32_10(
    counter: _PhiloxBlock, key_low: UInt32, key_high: UInt32
) -> _PhiloxBlock:
    """Apply exactly ten Random123 Philox4x32 rounds."""
    var current = counter
    var current_key_low = key_low
    var current_key_high = key_high
    for round_number in range(_ROUND_COUNT):
        var first_product = UInt64(_FIRST_MULTIPLIER) * UInt64(
            current.word_zero
        )
        var second_product = UInt64(_SECOND_MULTIPLIER) * UInt64(
            current.word_two
        )
        current = _PhiloxBlock(
            _high_word(second_product) ^ current.word_one ^ current_key_low,
            _low_word(second_product),
            _high_word(first_product) ^ current.word_three ^ current_key_high,
            _low_word(first_product),
        )
        if round_number + 1 < _ROUND_COUNT:
            current_key_low = _low_word(
                UInt64(current_key_low) + UInt64(_FIRST_KEY_INCREMENT)
            )
            current_key_high = _low_word(
                UInt64(current_key_high) + UInt64(_SECOND_KEY_INCREMENT)
            )
    return current
