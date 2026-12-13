"""BDD tests for the independent Mojo Philox leaf."""

from std.collections import List
from std.testing import assert_equal, TestSuite

from kamerton_mojo.random_number_generation import (
    construct_stream,
    generate_words,
    uniform_fraction,
    RandomInputError,
    RandomStream,
    WordOffset,
)
from kamerton_mojo.random_number_generation.permutation import (
    _philox4x32_10,
    _PhiloxBlock,
)
from std.memory import bitcast


def _admit_stream(key: UInt64, stream_id: UInt64) raises -> RandomStream:
    try:
        return construct_stream(key, stream_id)
    except error:
        raise Error("unexpected_random_stream_refusal:" + error.identifier())


def _admit_offset(value: String) raises -> WordOffset:
    try:
        return WordOffset.from_canonical_decimal(value)
    except error:
        raise Error("unexpected_word_offset_refusal:" + error.identifier())


def _admit_offset_parts(
    block_counter: UInt64, lane: UInt8
) raises -> WordOffset:
    try:
        return WordOffset(block_counter, lane)
    except error:
        raise Error("unexpected_word_offset_refusal:" + error.identifier())


def _admit_words(
    stream: RandomStream, start: WordOffset, count: UInt64
) raises -> List[UInt32]:
    try:
        return generate_words(stream, start, count)
    except error:
        raise Error("unexpected_word_generation_refusal:" + error.identifier())


def _assert_stream_refusal(case_id: String, stream_id: UInt64) raises:
    var refused = False
    try:
        _ = construct_stream(0, stream_id)
    except error:
        refused = True
        if error != RandomInputError.unassigned_stream_id:
            raise Error(case_id + ":wrong_error:" + error.identifier())
        assert_equal(error.identifier(), "unassigned_stream_id")
    if not refused:
        raise Error(case_id + ":stream_was_admitted")


def test_should_match_official_words_when_known_answer_vectors_are_used() raises:
    # Given: Three official Random123 counter/key vectors.
    var zero = _PhiloxBlock(0, 0, 0, 0)
    var maximum = _PhiloxBlock(UInt32.MAX, UInt32.MAX, UInt32.MAX, UInt32.MAX)
    var nonzero = _PhiloxBlock(0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344)
    # When: Ten independent Philox rounds are evaluated.
    var zero_result = _philox4x32_10(zero, 0, 0)
    var maximum_result = _philox4x32_10(maximum, UInt32.MAX, UInt32.MAX)
    var nonzero_result = _philox4x32_10(nonzero, 0xA4093822, 0x299F31D0)
    # Then: Every result word matches the official KAT.
    assert_equal(zero_result._word(0), UInt32(0x6627E8D5))
    assert_equal(zero_result._word(1), UInt32(0xE169C58D))
    assert_equal(zero_result._word(2), UInt32(0xBC57AC4C))
    assert_equal(zero_result._word(3), UInt32(0x9B00DBD8))
    assert_equal(maximum_result._word(0), UInt32(0x408F276D))
    assert_equal(maximum_result._word(1), UInt32(0x41C83B0E))
    assert_equal(maximum_result._word(2), UInt32(0xA20BC7C6))
    assert_equal(maximum_result._word(3), UInt32(0x6D5451FD))
    assert_equal(nonzero_result._word(0), UInt32(0xD16CFE09))
    assert_equal(nonzero_result._word(1), UInt32(0x94FDCCEB))
    assert_equal(nonzero_result._word(2), UInt32(0x5001E420))
    assert_equal(nonzero_result._word(3), UInt32(0x24126EA1))


def test_should_preserve_random_access_when_word_offset_crosses_a_block() raises:
    # Given: One stream and an address at the last lane of block zero.
    var stream = _admit_stream(0xA4093822299F31D0, 0x3000000000000001)
    var start = _admit_offset("3")
    # When: Three consecutive words are requested.
    var words = _admit_words(stream, start, 3)
    # Then: Addressing crosses into block one without hidden state.
    assert_equal(
        words[0], _admit_words(stream, _admit_offset_parts(0, 3), 1)[0]
    )
    assert_equal(
        words[1], _admit_words(stream, _admit_offset_parts(1, 0), 1)[0]
    )
    assert_equal(
        words[2], _admit_words(stream, _admit_offset_parts(1, 1), 1)[0]
    )


def test_should_reject_range_when_unsigned_66_boundary_is_crossed() raises:
    # Given: The largest canonical unsigned-66 word address.
    var maximum = _admit_offset("73786976294838206463")
    var stream = _admit_stream(0, 0x1000000000000000)
    # When: Its empty range is requested.
    var empty = _admit_words(stream, maximum, 0)
    # Then: A nonempty crossing range and noncanonical decimal are refused.
    assert_equal(len(empty), 0)
    var range_refused = False
    try:
        _ = generate_words(stream, maximum, 2)
    except error:
        range_refused = True
        if error != RandomInputError.word_range_out_of_range:
            raise Error(
                "PRNG_RANGE_U66_END_PLUS_ONE:wrong_error:" + error.identifier()
            )
    if not range_refused:
        raise Error("PRNG_RANGE_U66_END_PLUS_ONE:range_was_admitted")
    var offset_refused = False
    try:
        _ = WordOffset.from_canonical_decimal("00")
    except error:
        offset_refused = True
        if error != RandomInputError.word_offset_out_of_range:
            raise Error(
                "PRNG_OFFSET_NONCANONICAL_ZERO:wrong_error:"
                + error.identifier()
            )
    if not offset_refused:
        raise Error("PRNG_OFFSET_NONCANONICAL_ZERO:offset_was_admitted")


def test_should_match_binary32_bits_when_full24_words_are_converted() raises:
    # Given: Full24 boundary words.
    # When: Each is mapped into the closed-open unit interval.
    # Then: Exact binary32 patterns match PRNG-001.
    assert_equal(
        bitcast[DType.uint32](uniform_fraction(0x00000000)), UInt32(0x00000000)
    )
    assert_equal(
        bitcast[DType.uint32](uniform_fraction(0x000000FF)), UInt32(0x00000000)
    )
    assert_equal(
        bitcast[DType.uint32](uniform_fraction(0x00000100)), UInt32(0x33800000)
    )
    assert_equal(
        bitcast[DType.uint32](uniform_fraction(0x80000000)), UInt32(0x3F000000)
    )
    assert_equal(
        bitcast[DType.uint32](uniform_fraction(0xFFFFFFFF)), UInt32(0x3F7FFFFF)
    )


def test_should_admit_construction_when_stream_id_is_exactly_registered() raises:
    # Given: Boundary values and sparse SCEN-001 assignments from every registry class.
    var stream_ids: List[UInt64] = [
        0x1000000000000000,
        0x1000000011E1A301,
        0x1800000000000000,
        0x18000008F0D180FF,
        0x2000000000000000,
        0x2000000000000003,
        0x2000000000000004,
        0x2000000000000006,
        0x3000000000000000,
        0x3000000000000001,
        0x3000000000000003,
        0x3000000000000004,
        0x3000000000000006,
        0x4000000000000000,
        0x4FFFFFFD2D8CBCFF,
        0x5000000000000000,
        0x5000000000000006,
    ]
    # When: Each stream identity crosses the public construction boundary.
    for stream_id in stream_ids:
        _ = _admit_stream(0, stream_id)
    # Then: Every exact registered assignment is admitted without an alias.
    assert_equal(len(stream_ids), 17)


def test_should_refuse_construction_when_stream_id_is_reserved_or_unassigned() raises:
    # Given: Stable rows covering every gap, sparse-set hole, reserved tail, and outer domain.
    var case_ids = [
        "PRNG_STREAM_ZERO",
        "PRNG_STREAM_UNIFORM_AFTER_LAST",
        "PRNG_STREAM_BEFORE_NORMAL",
        "PRNG_STREAM_NORMAL_AFTER_LAST",
        "PRNG_STREAM_INPUT_GAP_1",
        "PRNG_STREAM_INPUT_GAP_2",
        "PRNG_STREAM_INPUT_GAP_5",
        "PRNG_STREAM_INPUT_AFTER_LAST",
        "PRNG_STREAM_TARGET_GAP_2",
        "PRNG_STREAM_TARGET_GAP_5",
        "PRNG_STREAM_TARGET_AFTER_LAST",
        "PRNG_STREAM_NEURON_RESET_RESERVED_TAIL",
        "PRNG_STREAM_CASE_AFTER_LAST",
        "PRNG_STREAM_OUTSIDE_DOMAINS",
    ]
    var stream_ids: List[UInt64] = [
        0x0000000000000000,
        0x1000000011E1A302,
        0x17FFFFFFFFFFFFFF,
        0x18000008F0D18100,
        0x2000000000000001,
        0x2000000000000002,
        0x2000000000000005,
        0x2000000000000007,
        0x3000000000000002,
        0x3000000000000005,
        0x3000000000000007,
        0x4FFFFFFD2D8CBD00,
        0x5000000000000007,
        0x6000000000000000,
    ]
    # When: Each value crosses the public stream-construction boundary.
    for index in range(len(stream_ids)):
        _assert_stream_refusal(case_ids[index], stream_ids[index])
    # Then: Every refusal has the typed stable identity, never a prose classification.
    assert_equal(len(stream_ids), 14)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
