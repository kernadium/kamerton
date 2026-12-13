"""Exact regression guards for SDK number conversion and its runner consumers."""

from std.collections import List
from std.memory import bitcast
from std.testing import assert_equal, TestSuite

from kamerton_mojo.runner.canonical_json import _canonicalize_json_value
from kamerton_mojo.runner.errors import RunnerRequestError
from kamerton_mojo.runner.json_parser import _JsonParser
from kamerton_mojo.runner.parameter.parameter_producer_train_chain import (
    _require_stored_loss,
)
from kamerton_mojo.runner.types import RunnerJsonTokenKind, RunnerJsonValue
from tests.byte_support import _bytes
from tests.configuration.json_number_cases import _number_cases, _NumberFailures


def _parse_number(token: String) raises -> RunnerJsonValue:
    var parser = _JsonParser(_bytes(token))
    try:
        return RunnerJsonValue(parser.parse())
    except error:
        raise Error("unexpected_number_refusal:" + error.identifier())


def _emit_number(token: String) raises -> String:
    var value = _parse_number(token)
    var bytes: List[UInt8]
    try:
        bytes = _canonicalize_json_value(value)
    except error:
        raise Error("unexpected_emitter_refusal:" + error.identifier())
    return String(from_utf8=bytes)


def _stored_loss_observation(
    token: String,
) raises -> Tuple[Bool, Int32, String]:
    var value = _parse_number(token)
    try:
        _require_stored_loss(value)
    except error:
        return (False, error.exit_code(), error.message())
    return (True, Int32(0), String())


def test_should_preserve_binary64_bits_when_retained_number_tokens_parse() raises:
    # Given: Independent answers including the original misrounded/refused tokens.
    var rows = _number_cases()
    var failures = _NumberFailures(len(rows))
    for row in rows:
        print("binary64:" + row.row_id)
        # When: The SDK converts the original token; runner parsing also consumes it.
        var observed_bits: String
        var bits_match = False
        try:
            var bits = bitcast[DType.uint64](Float64(row.token))
            observed_bits = String(bits)
            bits_match = bits == row.bits
        except error:
            observed_bits = "conversion_error:" + String(error)
        var observed_tokens: String
        var tokens_match = False
        try:
            var parsed = _parse_number(row.token)
            var tokens = parsed.tokens()
            observed_tokens = "tokens=" + String(len(tokens))
            tokens_match = len(tokens) == 1
            for token in tokens:
                tokens_match = (
                    tokens_match
                    and token.kind() == RunnerJsonTokenKind.number
                    and token.text() == row.token
                )
                observed_tokens += (
                    "; kind="
                    + token.kind().identifier()
                    + "; text="
                    + token.text()
                )
        except error:
            observed_tokens = "parse_error:" + String(error)
        # Then: Conversion is exact and tokenization preserves the original bytes.
        failures.record(
            "binary64:" + row.row_id + " token=" + row.token,
            bits_match and tokens_match,
            "bits="
            + String(row.bits)
            + "; tokens=1; kind=number; text="
            + row.token,
            "bits=" + observed_bits + "; " + observed_tokens,
        )
    failures.finish()


def test_should_round_trip_emitted_bits_when_number_tokens_are_canonicalized() raises:
    # Given: The same independent bit answers and independently retained RFC8785 text.
    var rows = _number_cases()
    var failures = _NumberFailures(len(rows))
    for row in rows:
        print("emitter:" + row.row_id)
        var expected_bits = row.bits
        if row.bits == UInt64(0x8000000000000000):
            expected_bits = 0
        # When: The production emitter canonicalizes and its result is parsed again.
        var emitted: String
        var emission_succeeded = False
        try:
            emitted = _emit_number(row.token)
            emission_succeeded = True
        except error:
            emitted = "emission_error:" + String(error)
        var reread_bits = String("not_reached")
        var reread_matches = False
        if emission_succeeded:
            try:
                var reread = _parse_number(emitted)
                var tokens = reread.tokens()
                if len(tokens) == 1:
                    var bits = bitcast[DType.uint64](Float64(tokens[0].text()))
                    reread_bits = String(bits)
                    reread_matches = bits == expected_bits
                else:
                    reread_bits = "token_count=" + String(len(tokens))
            except error:
                reread_bits = "reread_error:" + String(error)
        # Then: Every value round trips exactly except the explicit negative-zero law.
        if row.bits == UInt64(0x8000000000000000):
            failures.record(
                "negative_zero:" + row.row_id, emitted == "0", "0", emitted
            )
        failures.record(
            "emitter:" + row.row_id + " token=" + row.token,
            emitted == row.canonical and reread_matches,
            "emitted="
            + row.canonical
            + "; reread_bits="
            + String(expected_bits),
            "emitted=" + emitted + "; reread_bits=" + reread_bits,
        )
    failures.finish()


def test_should_keep_stored_fp32_policy_when_binary64_loss_tokens_are_read() raises:
    # Given: The same exact conversion answers, without widening stored-loss admission.
    var rows = _number_cases()
    var failures = _NumberFailures(len(rows))
    for row in rows:
        print("stored_loss:" + row.row_id)
        var expected = bitcast[DType.float64](row.bits)
        var exact_fp32 = Float64(Float32(expected)) == expected
        # When: The shipping train-chain reader consumes the original number token.
        var observed: String
        var holds = False
        try:
            var outcome = _stored_loss_observation(row.token)
            if outcome[0]:
                observed = "accepted"
                holds = exact_fp32
            else:
                observed = (
                    "exit=" + String(outcome[1]) + "; reason=" + outcome[2]
                )
                holds = (
                    not exact_fp32
                    and outcome[1] == Int32(2)
                    and outcome[2]
                    == "train_producer_loss_must_widen_exact_stored_fp32"
                )
        except error:
            observed = "unexpected_error:" + String(error)
        # Then: Only exact stored FP32 widenings pass, including signed zero.
        var expected_outcome = String("accepted")
        if not exact_fp32:
            expected_outcome = "exit=2; reason=train_producer_loss_must_widen_exact_stored_fp32"
        failures.record(
            "stored_loss:" + row.row_id + " token=" + row.token,
            holds,
            expected_outcome,
            observed,
        )
    failures.finish()


def test_should_refuse_invalid_numbers_when_json_grammar_or_finiteness_fails() raises:
    # Given: Adjacent malformed grammar and positive/negative overflow spellings.
    var tokens = [
        "+1",
        "01",
        "-01",
        ".1",
        "1.",
        "1e",
        "1e+",
        "--1",
        "1_0",
        "0x1",
        "NaN",
        "Infinity",
        "1 2",
        "1.7976931348623159e308",
        "-1.7976931348623159e308",
        "1e400",
        "-1e400",
    ]
    for token in tokens:
        print("number_refusal:" + token)
        var parser = _JsonParser(_bytes(token))
        var refused = False
        # When: The production JSON parser consumes each complete invalid document.
        try:
            _ = parser.parse()
        except error:
            refused = True
            assert_equal(error == RunnerRequestError.format, True)
        # Then: Every row fails with the existing format classification.
        assert_equal(refused, True)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
