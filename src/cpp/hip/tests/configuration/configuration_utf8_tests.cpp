#include "doctest/doctest.h"

#include <array>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "configuration_test_support.hpp"

// Strict UTF-8 admission of configuration bytes: every invalid sequence class
// (truncation, bad continuation, overlong, encoded surrogate, beyond U+10FFFF,
// invalid lead byte), each boundary lead byte's valid range, the byte-order
// mark, and UTF-16 key ordering across the supplementary planes.

using namespace kamerton::configuration::configuration_test_support;

namespace {

/** One configuration suffix whose bytes break strict UTF-8 in one way. */
struct InvalidUtf8 final {
  std::string_view name;
  std::string_view suffix;
};

constexpr std::string_view utf8_member_prefix =
    R"({"contract_id":"kamerton:configuration:1.0","z":")";

constexpr std::array<InvalidUtf8, 15U> invalid_utf8_cases{{
    {"truncated_two_byte", "\xc3"},
    {"two_byte_bad_continuation", "\xc3"
                                  "(\"}"},
    {"overlong_three_byte", "\xe0\x80\x80"
                            "\"}"},
    {"encoded_surrogate", "\xed\xa0\x80"
                          "\"}"},
    {"three_byte_bad_third", "\xe2\x82"
                             "(\"}"},
    {"truncated_three_byte", "\xe2\x82"},
    {"overlong_four_byte", "\xf0\x80\x80\x80"
                           "\"}"},
    {"beyond_unicode", "\xf4\x90\x80\x80"
                       "\"}"},
    {"four_byte_bad_second", "\xf1"
                             "(\x80\x80"
                             "\"}"},
    {"four_byte_bad_third", "\xf0\x9f"
                            "(\x80"
                            "\"}"},
    {"four_byte_bad_fourth", "\xf0\x9f\x98"
                             "(\"}"},
    {"truncated_four_byte", "\xf0\x9f\x98"},
    {"stray_continuation", "\x80"
                           "\"}"},
    {"invalid_lead_c0", "\xc0\x80"
                        "\"}"},
    {"invalid_lead_f5", "\xf5\x80\x80\x80"
                        "\"}"},
}};

TEST_CASE("Should refuse a configuration when its bytes are not strict "
          "UTF-8") {
  for (const auto &invalid : invalid_utf8_cases) {
    CAPTURE(invalid.name);
    // Given: one configuration whose string holds one invalid sequence.
    const std::string document =
        std::string(utf8_member_prefix) + std::string(invalid.suffix);
    // When: expect_parse_error_message exercises the stated case inputs.
    // Then: parsing at its own identity refuses it as non-UTF-8.
    expect_parse_error_message(bytes(document),
                               "configuration must be strict UTF-8 JSON",
                               "invalid UTF-8 was not refused exactly");
  }
}

TEST_CASE("Should refuse a configuration when it begins with a byte-order "
          "mark") {
  // Given: an otherwise empty object preceded by the UTF-8 byte-order mark.
  // When: expect_parse_error_message exercises the stated case inputs.
  // Then: parsing refuses the mark itself.
  expect_parse_error_message(bytes("\xef\xbb\xbf{}"),
                             "configuration must not have a UTF-8 BOM",
                             "a byte-order mark was admitted");
}

TEST_CASE("Should admit every boundary lead byte range when a configuration "
          "string is strict UTF-8") {
  // Given: one character from each lead byte class at its boundary, including
  // the first and last supplementary code points.
  const auto payload =
      bytes("{\"contract_id\":\"kamerton:configuration:1.0\",\"z\":\"\xc3"
            "\xa9"
            "\xe0"
            "\xa0"
            "\x80"
            "\xed"
            "\x9f"
            "\xbf"
            "\xe2"
            "\x82"
            "\xac"
            "\xf0"
            "\x9f"
            "\x98"
            "\x80"
            "\xf1"
            "\x80"
            "\x80"
            "\x80"
            "\xf4"
            "\x8f"
            "\xbf"
            "\xbf"
            "\"}");
  // When: parse_with_observed_identity exercises the stated case inputs.
  // Then: the parser admits the document.
  static_cast<void>(parse_with_observed_identity(payload));
}

TEST_CASE("Should order object keys by UTF-16 code units when a key is "
          "supplementary") {
  // Given: U+10000 (UTF-16 D800 DC00) sorts before U+FFFF (FFFF) in UTF-16
  // order, the reverse of code point order.
  const auto ordered =
      bytes("{\"contract_id\":\"kamerton:configuration:1.0\",\"\xf0"
            "\x90"
            "\x80"
            "\x80"
            "\":1,\"\xef"
            "\xbf"
            "\xbf"
            "\":2}");
  const auto reversed =
      bytes("{\"contract_id\":\"kamerton:configuration:1.0\",\"\xef"
            "\xbf"
            "\xbf"
            "\":2,\"\xf0"
            "\x90"
            "\x80"
            "\x80"
            "\":1}");
  // When: parse_with_observed_identity exercises the stated case inputs.
  // Then: the UTF-16 order is canonical and the code point order is not.
  static_cast<void>(parse_with_observed_identity(ordered));
  expect_parse_error_message(
      reversed, "configuration object keys must be unique and canonical",
      "code-point key order was admitted");
}

} // namespace
