#include "doctest/doctest.h"

#include <array>
#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "../../test/test_assertion_support.hpp"
#include "kamerton/contracts/protocol/json.hpp"

// Every refusal branch of the strict request JSON parser, each reached by one
// minimal document and identified by its exact message, plus the Unicode
// escape decoding and negative-number paths that no ordinary request uses.
// Documents holding Unicode escapes are ordinary string literals with doubled
// backslashes, so no toolchain or editor reads them as universal character
// names or decoded text.

namespace {
namespace detail = kamerton::contracts::protocol::detail;
namespace protocol = kamerton::contracts::protocol;

/** One malformed request document and the exact refusal it must produce. */
struct MalformedDocument final {
  std::string_view name;
  std::string document;
  std::string_view message;
};

using kamerton::test::bytes_of;

void require_malformed_refusal(
    std::string_view name, std::string_view document,
    std::string_view expected_message,
    detail::JsonValue (*parse)(std::span<const std::byte>) =
        detail::parse_protocol_json) {
  CAPTURE(name);
  const auto bytes = bytes_of(document);
  std::string refusal = "admitted";
  try {
    static_cast<void>(parse(bytes));
  } catch (const protocol::ProtocolError &error) {
    refusal = error.code() == protocol::ProtocolErrorCode::invalid_json_format
                  ? error.what()
                  : "another refusal code";
  }
  CAPTURE(refusal);
  REQUIRE_MESSAGE(refusal == expected_message,
                  "malformed request JSON was not refused exactly");
}

TEST_CASE(
    "Should refuse each malformed request document with its exact format error "
    "when given one document that violates exactly one strict JSON rule") {
  // Given: documents violating each strict JSON rule, with one stable case ID
  // per row.
  const std::array<MalformedDocument, 26U> malformed_documents{{
      {.name = "nesting_beyond_the_limit",
       .document = std::string(65U, '[') + std::string(65U, ']'),
       .message = "request JSON nesting exceeds the supported depth"},
      {.name = "unknown_token",
       .document = "[x]",
       .message = "request contains invalid JSON syntax"},
      {.name = "truncated_literal",
       .document = "[tru]",
       .message = "request contains invalid JSON syntax"},
      {.name = "member_without_colon",
       .document = R"({"key" 1})",
       .message = "request fields or syntax are not valid JSON"},
      {.name = "unescaped_control_character",
       .document = std::string("[\"a") + '\x01' + "\"]",
       .message = "request string contains an unescaped control character"},
      {.name = "unterminated_string",
       .document = R"(["abc)",
       .message = "request contains an unterminated string"},
      {.name = "truncated_escape",
       .document = R"(["abc\)",
       .message = "request string has a truncated escape"},
      {.name = "invalid_escape",
       .document = R"(["\x"])",
       .message = "request string contains an invalid escape"},
      {.name = "truncated_unicode_escape",
       .document = "[\"\\u12",
       .message = "request string has a truncated Unicode escape"},
      {.name = "invalid_unicode_escape",
       .document = "[\"\\u12G4\"]",
       .message = "request string has an invalid Unicode escape"},
      {.name = "lone_low_surrogate",
       .document = "[\"\\udc00\"]",
       .message = "request string contains a lone low surrogate"},
      {.name = "incomplete_surrogate_pair",
       .document = "[\"\\ud800x\"]",
       .message = "request string has an incomplete surrogate pair"},
      {.name = "invalid_surrogate_pair",
       .document = "[\"\\ud800\\u0041\"]",
       .message = "request string has an invalid surrogate pair"},
      {.name = "non_finite_number",
       .document = "[1e400]",
       .message = "request JSON number must be finite binary64"},
      {.name = "integer_beyond_the_safe_range",
       .document = "[9007199254740992]",
       .message = "request integer exceeds the interoperable JSON range"},
      {.name = "negative_integer_beyond_the_safe_range",
       .document = "[-9007199254740992]",
       .message = "request integer exceeds the interoperable JSON range"},
      {.name = "integer_beyond_int64",
       .document = "[123456789012345678901234567890]",
       .message = "request integer exceeds the interoperable JSON range"},
      {.name = "lone_minus_sign",
       .document = "-",
       .message = "request JSON number is incomplete"},
      {.name = "minus_without_digits",
       .document = "[-a]",
       .message = "request JSON number has invalid integer syntax"},
      {.name = "leading_zero",
       .document = "[01]",
       .message = "request JSON number has a leading zero"},
      {.name = "empty_fraction",
       .document = "[1.]",
       .message = "request JSON number has an empty fraction"},
      {.name = "empty_exponent",
       .document = "[1e]",
       .message = "request JSON number has an empty exponent"},
      {.name = "signed_empty_exponent",
       .document = "[1E+]",
       .message = "request JSON number has an empty exponent"},
      {.name = "byte_order_mark",
       .document = "\xef\xbb\xbf[]",
       .message = "request JSON must not have a UTF-8 byte-order mark"},
      {.name = "invalid_utf8",
       .document = "[\"\xff\"]",
       .message = "request must be strict UTF-8 JSON"},
      {.name = "trailing_bytes",
       .document = "[] x",
       .message = "request JSON contains trailing bytes"},
  }};
  // When: detail::parse_protocol_json reads each invalid document.
  for (const auto &entry : malformed_documents) {
    // Then: parsing refuses each violation with invalid_json_format and its
    // exact diagnostic message.
    require_malformed_refusal(entry.name, entry.document, entry.message);
  }
}

TEST_CASE("Should decode escapes into UTF-8 and read negative numbers when a "
          "request string or number uses them") {
  // Given: every escape class, one code point per UTF-8 length, both hex
  // cases, and negative integer, fraction and exponent numbers.
  const auto bytes = bytes_of("[\"\\\"\\\\\\/"
                              "\\b\\f\\n\\r\\t\\u0041\\u00e9\\u00E9\\u20ac\\ud8"
                              "3d\\ude00\",-1,-0.5,-2E-3,0]");
  // When: the strict parser reads the document.
  const auto document = detail::parse_protocol_json(bytes);
  // Then: the string holds the decoded bytes and the numbers their values.
  const auto &array = std::get<detail::JsonValue::Array>(document.storage);
  REQUIRE_MESSAGE(array.size() == 5U, "decoded array lost a member");
  REQUIRE_MESSAGE(
      std::get<std::string>(array[0].storage) ==
          "\"\\/\b\f\n\r\tA\xc3\xa9\xc3\xa9\xe2\x82\xac\xf0\x9f\x98\x80",
      "escape decoding differs from UTF-8");
  REQUIRE_MESSAGE(
      (std::get<detail::JsonNumber>(array[1].storage).value == -1.0 &&
       std::get<detail::JsonNumber>(array[2].storage).value == -0.5 &&
       std::get<detail::JsonNumber>(array[3].storage).value == -2e-3),
      "negative numbers were not read exactly");
}

TEST_CASE("Should preserve exact signed 64-bit receipt hash text only when "
          "strict math fixture JSON is parsed") {
  // Given: a strict-math fixture with an exact signed 64-bit receipt hash
  // outside the binary64 safe range, an overflowing hash, and an ordinary path.
  constexpr std::string_view valid_fixture =
      R"({"generator_receipt":{"python_startup":{"hash_kat":-1234567890123456789}}})";
  constexpr std::string_view overflowing_hash =
      R"({"generator_receipt":{"python_startup":{"hash_kat":99999999999999999999}}})";
  constexpr std::string_view non_receipt_path =
      R"({"generator_receipt":{"python_startup":{"other":-1234567890123456789}}})";

  // When: the fixture parser and the strict protocol parser read each document.
  const auto parsed =
      detail::parse_strict_math_fixture_json(bytes_of(valid_fixture));
  const auto &root = detail::require_object(parsed, "fixture");
  const auto &receipt = detail::require_object(
      detail::required(root, "generator_receipt", "fixture"), "receipt");
  const auto &startup = detail::require_object(
      detail::required(receipt, "python_startup", "receipt"), "startup");
  const auto hash_text = detail::require_string(
      detail::required(startup, "hash_kat", "startup"), "hash_kat");

  // Then: the receipt hash survives verbatim only under the fixture parser;
  // overflowing hashes, unrelated paths, and ordinary protocol requests refuse
  // with their exact invalid_json_format messages.
  CHECK(hash_text == "-1234567890123456789");
  require_malformed_refusal(
      "strict_fixture_refuses_overflowing_receipt_hash", overflowing_hash,
      "strict-math receipt hash must be a signed 64-bit integer",
      detail::parse_strict_math_fixture_json);
  require_malformed_refusal(
      "strict_fixture_refuses_non_receipt_unsafe_integer", non_receipt_path,
      "request integer exceeds the interoperable JSON range",
      detail::parse_strict_math_fixture_json);
  require_malformed_refusal(
      "protocol_parser_refuses_receipt_hash_exception", valid_fixture,
      "request integer exceeds the interoperable JSON range");
}

} // namespace
