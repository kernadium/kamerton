#include "doctest/doctest.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <typeinfo>
#include <vector>

#include "../../configuration/source/optimizer_descriptor_cursor.hpp"
#include "kamerton/optimizer/representation/artifact_cursor.hpp"

namespace {
using DescriptorCursor =
    kamerton::configuration::detail::OptimizerDescriptorCursor;
using kamerton::optimizer::representation::ArtifactCursor;

template <typename CursorType>
using CursorFailure = std::conditional_t<
    std::is_same_v<CursorType, DescriptorCursor>,
    kamerton::configuration::ConfigurationError,
    kamerton::optimizer::representation::ArtifactCursorError>;

template <typename CursorType> constexpr std::string_view diagnostic_prefix() {
  if constexpr (std::is_same_v<CursorType, DescriptorCursor>) {
    return "optimizer wire ";
  }
  return "artifact JSON ";
}

std::vector<std::byte> cursor_bytes(std::string_view text) {
  const auto bytes = std::as_bytes(std::span(text.data(), text.size()));
  return {bytes.begin(), bytes.end()};
}

enum class CursorAction : std::uint8_t {
  expect_object,
  ascii,
  sha256,
  quoted,
  u32,
};

struct RefusalCase final {
  CursorAction action;
  std::string_view case_id;
  std::string_view payload;
  std::string_view reason;
  std::uint64_t maximum = std::numeric_limits<std::uint64_t>::max();
};

// Literal views make the fixed fixture inventory non-throwing at startup.
constexpr std::array<RefusalCase, 23U> refusal_cases{{
    {CursorAction::expect_object, "grammar", "]", "grammar changed"},
    {CursorAction::ascii, "empty", "", "payload is empty"},
    {CursorAction::ascii, "truncated_ascii", "\"abc", "payload is truncated"},
    {CursorAction::ascii, "ascii_control", "\"\n\"",
     "string is not plain ASCII"},
    {CursorAction::ascii, "ascii_del", "\x22\x7f\x22",
     "string is not plain ASCII"},
    {CursorAction::ascii, "ascii_escape", "\"\\\"",
     "string is not plain ASCII"},
    {CursorAction::ascii, "trailing", "\"ok\"!", "payload has trailing bytes"},
    {CursorAction::sha256, "short_sha",
     R"("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")",
     "payload is truncated"},
    {CursorAction::sha256, "long_sha",
     R"("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")",
     "grammar changed"},
    {CursorAction::sha256, "uppercase_sha",
     R"("AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA")",
     "SHA-256 is not canonical"},
    {CursorAction::sha256, "nonhex_sha",
     R"("gggggggggggggggggggggggggggggggggggggggggggggggggggggggggggggggg")",
     "SHA-256 is not canonical"},
    {CursorAction::quoted, "empty_decimal", "\"\"",
     "decimal is outside its bound"},
    {CursorAction::quoted, "missing_quote", "\"1",
     "decimal is outside its bound"},
    {CursorAction::quoted, "malformed_decimal", "\"x\"",
     "decimal is malformed"},
    {CursorAction::quoted, "positive_zero", "\"0\"",
     "decimal is outside its bound"},
    {CursorAction::quoted, "leading_zero", "\"01\"",
     "decimal has a leading zero"},
    {CursorAction::quoted, "leading_before_overflow", "\"01x\"",
     "decimal has a leading zero", 0U},
    {CursorAction::quoted, "overflow_before_malformed", "\"9x\"",
     "decimal exceeds its bound", 5U},
    {CursorAction::quoted, "u64_overflow", "\"18446744073709551616\"",
     "decimal exceeds its bound"},
    {CursorAction::u32, "u32_overflow", "4294967296",
     "decimal exceeds its bound", std::numeric_limits<std::uint32_t>::max()},
    {CursorAction::u32, "u32_zero", "0", "decimal is outside its bound"},
    {CursorAction::u32, "u32_no_digits", ",", "decimal is outside its bound"},
    {CursorAction::u32, "delimiter_retained", "1,",
     "payload has trailing bytes"},
}};

struct DecimalCase final {
  std::string_view case_id;
  std::string_view payload;
  std::uint64_t maximum = 0U;
  bool positive = false;
  std::uint64_t expected = 0U;
};

template <typename CursorType>
void verify_remaining_integer(CursorType &cursor) {
  cursor.expect(",");
  CHECK(cursor.read_quoted_u64(99U, true) == 34U);
  CHECK_NOTHROW(cursor.finish());
}
} // namespace

TEST_CASE_TEMPLATE(
    "Should retain typed first refusals when fixed wire bytes are invalid",
    CursorType, DescriptorCursor, ArtifactCursor) {
  // Given: Identical malformed scalar bytes and exact per-domain diagnostics.
  for (const auto &test_case : refusal_cases) {
    CAPTURE(test_case.case_id);
    // When: The real production adapter consumes its fixed grammar and EOF.
    // Then: Type, message and the first failing check remain domain-owned.
    const auto bytes = cursor_bytes(test_case.payload);
    const std::string expected = std::string(diagnostic_prefix<CursorType>()) +
                                 std::string(test_case.reason);
    bool refused = false;
    try {
      CursorType cursor(bytes);
      switch (test_case.action) {
      case CursorAction::expect_object:
        cursor.expect("{");
        break;
      case CursorAction::ascii:
        static_cast<void>(cursor.read_ascii_string());
        break;
      case CursorAction::sha256:
        static_cast<void>(cursor.read_sha256());
        break;
      case CursorAction::quoted:
        static_cast<void>(cursor.read_quoted_u64(test_case.maximum, true));
        break;
      case CursorAction::u32:
        static_cast<void>(
            cursor.read_u32(static_cast<std::uint32_t>(test_case.maximum)));
        break;
      }
      cursor.finish();
    } catch (const CursorFailure<CursorType> &error) {
      refused = true;
      CHECK(typeid(error) == typeid(CursorFailure<CursorType>));
      CHECK(std::string_view(error.what()) == expected);
    }
    CHECK(refused);
  }
}

TEST_CASE_TEMPLATE(
    "Should retain exact integer bounds when canonical decimals are read",
    CursorType, DescriptorCursor, ArtifactCursor) {
  // Given: Exact zero and upper-bound quoted integers plus the unsigned32
  // maximum.
  constexpr std::array cases{
      DecimalCase{
          .case_id = "zero",
          .payload = "\"0\"",
          .maximum = 0U,
          .positive = false,
          .expected = 0U,
      },
      DecimalCase{
          .case_id = "one",
          .payload = "\"1\"",
          .maximum = 1U,
          .positive = true,
          .expected = 1U,
      },
      DecimalCase{
          .case_id = "u64_max",
          .payload = "\"18446744073709551615\"",
          .maximum = std::numeric_limits<std::uint64_t>::max(),
          .positive = true,
          .expected = std::numeric_limits<std::uint64_t>::max(),
      },
  };
  for (const auto &test_case : cases) {
    CAPTURE(test_case.case_id);
    // When: The real adapter parses without widening or changing checked
    // arithmetic.
    // Then: Every exact bound survives and its closing quote is consumed.
    const auto bytes = cursor_bytes(test_case.payload);
    CursorType cursor(bytes);
    const auto value =
        cursor.read_quoted_u64(test_case.maximum, test_case.positive);
    CHECK(value == test_case.expected);
    CHECK_NOTHROW(cursor.finish());
  }
  const auto bytes = cursor_bytes("4294967295,");
  CursorType cursor(bytes);
  CHECK(cursor.read_u32(std::numeric_limits<std::uint32_t>::max()) ==
        std::numeric_limits<std::uint32_t>::max());
  CHECK(cursor.next_is(','));
  cursor.expect(",");
  CHECK_NOTHROW(cursor.finish());
}

TEST_CASE_TEMPLATE(
    "Should preserve quoted fields when ASCII and SHA bytes are canonical",
    CursorType, DescriptorCursor, ArtifactCursor) {
  // Given: Empty and printable ASCII fields followed by exactly64 lowercase hex
  // characters.
  const std::string digest(64U, 'a');
  const auto bytes = cursor_bytes("\"\"\"plain ~!\"\"" + digest + "\"");
  CursorType cursor(bytes);
  // When: The real adapter extracts each field in order.
  const auto empty = cursor.read_ascii_string();
  const auto text = cursor.read_ascii_string();
  const auto actual_digest = cursor.read_sha256();
  // Then: Both domain validators accept the same exact digest and consume EOF.
  CHECK(empty.empty());
  CHECK(text == "plain ~!");
  CHECK(actual_digest == digest);
  CHECK_NOTHROW(cursor.finish());
}

TEST_CASE_TEMPLATE(
    "Should preserve independent positions when cursor copies are assigned",
    CursorType, DescriptorCursor, ArtifactCursor) {
  // Given: A partially consumed cursor and another valid source buffer.
  static_assert(std::is_copy_constructible_v<CursorType>);
  static_assert(std::is_copy_assignable_v<CursorType>);
  const auto bytes = cursor_bytes("\"12\",\"34\"");
  const auto other_bytes = cursor_bytes("\"9\"");
  CursorType original(bytes);
  CHECK(original.read_quoted_u64(99U, true) == 12U);
  // When: Copy construction and assignment retain position and static
  // diagnostics.
  CursorType copied(original);
  CursorType assigned(other_bytes);
  assigned = original;
  // Then: Advancing either copy leaves the original delimiter untouched.
  verify_remaining_integer(copied);
  verify_remaining_integer(assigned);
  CHECK(original.next_is(','));
}

TEST_CASE("Should preserve descriptor spans when flat records meet their exact "
          "bound") {
  // Given: Braces inside quotes and the exact flat-object byte bound.
  const std::string text = R"({"value":"}"})";
  const auto bytes = cursor_bytes(text + ",");
  DescriptorCursor cursor(bytes);
  // When: Only the descriptor adapter reads its schema-specific flat object.
  const auto object = cursor.read_flat_object(text.size());
  // Then: The original input span and following delimiter remain exact.
  CHECK(object.data() == bytes.data());
  CHECK(object.size() == text.size());
  CHECK(cursor.next_is(','));
  cursor.expect(",");
  CHECK_NOTHROW(cursor.finish());
}

TEST_CASE("Should retain flat object refusals when descriptor bounds or bytes "
          "are invalid") {
  // Given: Descriptor-only limits, nesting and backslash rules.
  struct FlatCase final {
    std::string_view case_id;
    std::string_view payload;
    std::size_t maximum = 0U;
    std::string_view message;
  };
  constexpr std::array cases{
      FlatCase{
          .case_id = "nested",
          .payload = "{{}}",
          .maximum = 4U,
          .message = "optimizer compatibility record must be flat",
      },
      FlatCase{
          .case_id = "backslash",
          .payload = R"({"x":"\"})",
          .maximum = 20U,
          .message = "optimizer compatibility strings must use plain ASCII",
      },
      FlatCase{
          .case_id = "short_bound",
          .payload = "{}",
          .maximum = 1U,
          .message = "optimizer compatibility record exceeds its exact bound",
      },
      FlatCase{
          .case_id = "zero_bound",
          .payload = "{}",
          .maximum = 0U,
          .message = "optimizer compatibility record exceeds its exact bound",
      },
      FlatCase{
          .case_id = "truncated",
          .payload = "{",
          .maximum = 2U,
          .message = "optimizer wire payload is truncated",
      },
  };
  for (const auto &test_case : cases) {
    CAPTURE(test_case.case_id);
    const auto bytes = cursor_bytes(test_case.payload);
    DescriptorCursor cursor(bytes);
    const std::string expected_message(test_case.message);
    // When: The descriptor-specific loop encounters its original first refusal.
    // Then: Its original exact ConfigurationError message remains intact.
    CHECK_THROWS_WITH_AS(
        static_cast<void>(cursor.read_flat_object(test_case.maximum)),
        expected_message.c_str(), kamerton::configuration::ConfigurationError);
  }
}
