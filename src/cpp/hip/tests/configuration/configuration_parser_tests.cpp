#include "doctest/doctest.h"

#include <array>
#include <cstddef>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "configuration_test_support.hpp"
#include "kamerton/configuration/configuration.hpp"
#include "kamerton/configuration/detail/json.hpp"

// Every refusal branch of the canonical configuration JSON parser, each
// reached by one minimal document authenticated at its own identity and
// identified by its exact message, plus the canonical escapes and literals no
// configuration fixture uses. Documents are ordinary literals with doubled
// backslashes, so no escape is read as a universal character name.

using namespace kamerton::configuration::configuration_test_support;

namespace {
namespace detail = kamerton::configuration::detail;

/** One malformed configuration document and the exact refusal it must give. */
struct MalformedConfiguration final {
  std::string_view name;
  std::string document;
  std::string_view message;
};

[[nodiscard]] std::string nested_arrays(std::size_t depth) {
  return std::string(depth, '[') + std::string(depth, ']');
}

[[nodiscard]] std::vector<MalformedConfiguration> malformed_configurations() {
  constexpr std::string_view noncanonical_keys =
      "configuration object keys must be unique and canonical";
  constexpr std::string_view noncanonical_escape =
      "configuration string escape is not RFC 8785 canonical";
  constexpr std::string_view noncanonical_number =
      "configuration number is not RFC 8785 canonical";
  constexpr std::string_view empty_exponent =
      "configuration number has an empty exponent";
  std::vector<MalformedConfiguration> entries{
      {"nesting_beyond_the_limit", nested_arrays(65U),
       "configuration JSON nesting exceeds the supported depth"},
      {"trailing_bytes", "{} x", "configuration has trailing bytes"},
      {"key_not_a_string", "{1:2}",
       "configuration object key must be a string"},
      {"keys_out_of_canonical_order", "{\"b\":1,\"a\":2}", noncanonical_keys},
      {"duplicate_key", "{\"a\":1,\"a\":2}", noncanonical_keys},
      {"unknown_token", "[x]", "configuration contains invalid JSON syntax"},
      {"member_without_colon", "{\"a\" 1}",
       "configuration fields or syntax are not canonical"},
      {"unescaped_control_character",
       "[\"a\x01"
       "\"]",
       "configuration string contains an unescaped control character"},
      {"unterminated_string", "[\"abc",
       "configuration contains an unterminated string"},
      {"truncated_escape", "[\"abc\\",
       "configuration string has a truncated escape"},
      {"integer_beyond_the_safe_range", "[9007199254740992]",
       "configuration integer number exceeds the JSON safe range"},
      {"non_finite_number", "[1e400]",
       "configuration number must be exact finite binary64"},
      {"non_canonical_fraction", "[1.0]", noncanonical_number},
      {"non_canonical_exponent", "[1e2]", noncanonical_number},
      {"lone_minus_sign", "-", "configuration number is incomplete"},
      {"leading_zero", "[01]", "configuration number has a leading zero"},
      {"minus_without_digits", "[-a]",
       "configuration number has invalid integer syntax"},
      {"empty_fraction", "[1.]", "configuration number has an empty fraction"},
      {"empty_exponent", "[1e]", empty_exponent},
      {"signed_empty_exponent", "[1E-]", empty_exponent},
      {"document_not_an_object", "[]", "configuration must be one JSON object"},
      {"contract_id_not_a_string", "{\"contract_id\":1}",
       "configuration contract_id must be an exact string"},
      {"contract_id_unsupported",
       "{\"contract_id\":\"kamerton:configuration:0.9\"}",
       "configuration contract_id is unsupported"},
      {"contract_id_missing", "{\"a\":null}",
       "configuration contract_id is missing"},
  };
  for (const auto &[name, document] :
       std::array<std::pair<std::string_view, std::string_view>, 6U>{{
           {"solidus_escape", "[\"\\/\"]"},
           {"non_control_unicode_escape", "[\"\\u0100\"]"},
           {"truncated_unicode_escape", "[\"\\u00"},
           {"uppercase_unicode_escape", "[\"\\u001F\"]"},
           {"printable_unicode_escape", "[\"\\u0041\"]"},
           {"short_form_control_escape", "[\"\\u0008\"]"},
       }}) {
    entries.push_back({name, std::string(document), noncanonical_escape});
  }
  return entries;
}

TEST_CASE("Should refuse each malformed configuration document with its exact "
          "parse error when given one document that violates exactly one "
          "canonical JSON rule") {
  for (const auto &malformed : malformed_configurations()) {
    CAPTURE(malformed.name);
    // Given: one document that violates exactly one canonical JSON rule.
    const auto payload = bytes(malformed.document);
    // When: expect_parse_error_message exercises the stated case inputs.
    // Then: parsing at its own identity refuses it with that message.
    expect_parse_error_message(
        payload, malformed.message,
        "malformed configuration was not refused exactly");
  }
}

TEST_CASE("Should decode canonical escapes and literals when a configuration "
          "document uses them") {
  // Given: every short escape, two control-character escapes, negative
  // numbers and every literal.
  const auto payload =
      bytes("{\"contract_id\":\"kamerton:configuration:1.0\",\"z\":"
            "\"\\\"\\\\\\b\\f\\n\\r\\t\\u0001\\u001f\",\"zz\":[-1,-0.5,true,"
            "false,null]}");
  // When: the canonical parser reads the document.
  static_cast<void>(parse_with_observed_identity(payload));
  const auto document = detail::parse_canonical_document(payload);
  // Then: the escaped member holds the decoded bytes.
  const auto &object = std::get<detail::JsonObject>(document.storage);
  expect(object.names.size() == 3U &&
             std::get<std::string>(object.values[1].storage) ==
                 "\"\\\b\f\n\r\t\x01\x1f",
         "canonical escapes decoded differently");
}

} // namespace
