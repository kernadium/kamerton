"""The 24 shared q8 hard cases, read from the one canonical fixture, on the host codec."""

from std.collections import List
from std.testing import assert_equal, TestSuite
from kamerton_mojo.optimizer import OptimizerMomentKind
from kamerton_mojo.optimizer.q8.q8_codec import _decode_q8
from tests.optimizer.state.optimizer_state_create_support import _codec_encoded
from tests.optimizer.step.q8_hard_case_support import (
    _CASE_COUNT,
    _ENCODE_CASE_COUNT,
    _codes,
    _fixture_cases,
    _is_encode,
    _kind,
    _text,
    _word,
    _words,
)


def _decode(
    codes: List[UInt8], scale_word: UInt32, kind: OptimizerMomentKind
) raises -> List[UInt32]:
    var scale_words: List[UInt32] = [scale_word]
    try:
        return _decode_q8(codes, scale_words, kind)
    except error:
        raise Error("q8 hard case decode: " + error.identifier())


def test_should_encode_every_stored_block_when_q8_hard_cases_are_encoded() raises:
    # Given: The 18 encode blocks of the shared fixture, each one whole active block.
    var encode_count = 0
    for hard_case in _fixture_cases():
        if not _is_encode(hard_case):
            continue
        encode_count += 1
        var case_id = _text(hard_case, "id")
        var kind = _kind(hard_case)
        # When: The host codec encodes the block and decodes its own result.
        var encoded = _codec_encoded(_words(hard_case, "input_words"), kind)
        var codes: List[UInt8]
        var scale_words: List[UInt32]
        try:
            codes = encoded.q8_codes()
            scale_words = encoded.q8_scale_bits()
        except error:
            raise Error("q8 hard case encode: " + error.identifier())
        assert_equal(len(scale_words), 1, case_id)
        var decoded = _decode(codes, scale_words[0], kind)
        # Then: Scale word, codes and decoded words equal the stored canonical values.
        assert_equal(
            scale_words[0],
            _word(_text(hard_case, "expected_scale_word")),
            case_id,
        )
        assert_equal(codes, _codes(hard_case, "expected_codes"), case_id)
        assert_equal(
            decoded, _words(hard_case, "expected_decoded_words"), case_id
        )
    assert_equal(encode_count, _ENCODE_CASE_COUNT)


def test_should_decode_every_stored_block_when_q8_hard_cases_are_decoded() raises:
    # Given: All 24 blocks of the shared fixture, with their stored codes and scale word.
    var cases = _fixture_cases()
    assert_equal(len(cases), _CASE_COUNT)
    for hard_case in cases:
        var is_encode = _is_encode(hard_case)
        var codes = _codes(
            hard_case, "expected_codes" if is_encode else "codes"
        )
        var scale_word = _word(
            _text(
                hard_case,
                "expected_scale_word" if is_encode else "scale_word",
            )
        )
        # When: The host codec decodes the stored block.
        var decoded = _decode(codes, scale_word, _kind(hard_case))
        # Then: Every decoded word equals the stored canonical decoded word.
        assert_equal(
            decoded,
            _words(hard_case, "expected_decoded_words"),
            _text(hard_case, "id"),
        )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
