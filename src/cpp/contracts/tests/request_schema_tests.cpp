#include "doctest/doctest.h"

#include <array>
#include <cstddef>
#include <functional>
#include <string>
#include <string_view>
#include <type_traits>
#include <variant>
#include <vector>

#include "../../test/protocol_json_test_support.hpp"
#include "kamerton/contracts/protocol/json.hpp"

// The request schema layer below parse_request: every value predicate rule
// (digests, artifact names, contract identities, media types, declared
// paths, positive counts) and every typed-member refusal, each reached
// directly with the exact invalid-schema message.

namespace {
namespace detail = kamerton::contracts::protocol::detail;
namespace protocol = kamerton::contracts::protocol;
using kamerton::contracts::CapabilityAnswer;
static_assert(!std::is_convertible_v<CapabilityAnswer, bool>);

[[nodiscard]] detail::JsonValue parsed(std::string_view text) {
  return kamerton::test::parse_protocol_json_text(text);
}

void expect_schema_error(const std::function<void()> &operation,
                         std::string_view message) {
  std::string refusal = "admitted";
  try {
    operation();
  } catch (const protocol::ProtocolError &error) {
    refusal =
        error.code() == protocol::ProtocolErrorCode::invalid_request_schema
            ? error.what()
            : "another refusal code";
  }
  CAPTURE(refusal);
  REQUIRE_MESSAGE(refusal == message, "schema refusal differs");
}

template <typename Predicate>
void check_schema_predicate(Predicate predicate,
                            const std::vector<std::string> &accepted,
                            const std::vector<std::string> &refused) {
  // When: the predicate evaluates every admitted and refused rule example.
  for (const auto &value : accepted) {
    CAPTURE(value);
    // Then: every accepted value passes and every refused value fails.
    REQUIRE_MESSAGE(predicate(value), "a valid value was refused");
  }
  for (const auto &value : refused) {
    CAPTURE(value);
    REQUIRE_MESSAGE(!predicate(value), "an invalid value was accepted");
  }
}

TEST_CASE(
    "Should preserve unclaimed answers when dtype values cross the wire") {
  // Given: only the three dtype questions have the successor answer union.
  const std::array<CapabilityAnswer, 3U> answers{CapabilityAnswer::proven_false,
                                                 CapabilityAnswer::proven_true,
                                                 CapabilityAnswer::not_claimed};
  // When: their shared wire representation is projected and read.
  // Then: exact values round-trip and no missing proof becomes a Boolean.
  for (const auto answer : answers) {
    CHECK(detail::require_dtype_capability_answer(
              detail::dtype_capability_answer_json(answer)) == answer);
  }
  CHECK_THROWS_AS(static_cast<void>(detail::require_boolean(
                      parsed(R"("not_claimed")"), "predicate")),
                  protocol::ProtocolError);
  for (const std::string_view text :
       {"null", "0", R"("false")", R"("unknown")"}) {
    CHECK_THROWS_AS(static_cast<void>(
                        detail::require_dtype_capability_answer(parsed(text))),
                    protocol::ProtocolError);
  }
}

TEST_CASE("Should classify request lower sha256 values exactly "
          "when the schema predicate is_lower_sha256 checks them") {
  // Given: accepted values and one refused value per rule of the predicate.
  // When: detail::is_lower_sha256 evaluates the admitted and refused inputs.
  check_schema_predicate(
      // Then: every accepted value passes and every refused value fails.
      detail::is_lower_sha256,
      {"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"},
      {"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcde",
       "0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF",
       "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdeg"});
}

TEST_CASE("Should classify request artifact name values exactly "
          "when the schema predicate is_artifact_name checks them") {
  // Given: accepted values and one refused value per rule of the predicate.
  // When: detail::is_artifact_name evaluates the admitted and refused inputs.
  check_schema_predicate(
      // Then: every accepted value passes and every refused value fails.
      detail::is_artifact_name, {"a", "a_b9"},
      {"", std::string(129U, 'a'), "A", "9a", "a-b", "a.b"});
}

TEST_CASE("Should classify request contract id values exactly "
          "when the schema predicate is_contract_id checks them") {
  // Given: accepted values and one refused value per rule of the predicate.
  // When: detail::is_contract_id evaluates the admitted and refused inputs.
  check_schema_predicate(
      // Then: every accepted value passes and every refused value fails.
      detail::is_contract_id, {"kamerton:tensorpack:1.0", "kamerton:a_b:10.0"},
      {"other:x:1.0", "kamerton:x:1." + std::string(250U, '0'), "kamerton:x",
       "kamerton:x:1:0", "kamerton:X:1.0", "kamerton:x:10", "kamerton:x:1.0.0",
       "kamerton:x:01.0", "kamerton:x:1.a", "kamerton:x:.1"});
}

TEST_CASE("Should classify request media type values exactly "
          "when the schema predicate is_media_type checks them") {
  // Given: accepted values and one refused value per rule of the predicate.
  // When: detail::is_media_type evaluates the admitted and refused inputs.
  check_schema_predicate(
      // Then: every accepted value passes and every refused value fails.
      detail::is_media_type,
      {"application/json", "application/vnd.kamerton.tensorpack.v1",
       "a/b+c-d.e"},
      {"applicationjson", "/json", "application/",
       "a/" + std::string(127U, 'b'), "a/b/c", "Application/json", "a/.b",
       "a/b c"});
}

TEST_CASE("Should classify request declared path values exactly "
          "when the schema predicate is_declared_path checks them") {
  // Given: accepted values and one refused value per rule of the predicate.
  // When: detail::is_declared_path evaluates the admitted and refused inputs.
  check_schema_predicate(
      // Then: every accepted value passes and every refused value fails.
      detail::is_declared_path, {"outputs/report.json", "a"},
      {"", std::string(4097U, 'a'), "/abs", "\\abs", "a\\b",
       std::string("a\0b", 3U), "a//b", "./a", "a/../b", "a/."});
}

TEST_CASE("Should classify request canonical positive u64 values exactly "
          "when the schema predicate is_canonical_positive_u64 checks them") {
  // Given: accepted values and one refused value per rule of the predicate.
  // When: detail::is_canonical_positive_u64 evaluates the admitted and refused
  // inputs.
  check_schema_predicate(
      // Then: every accepted value passes and every refused value fails.
      detail::is_canonical_positive_u64, {"1", "18446744073709551615"},
      {"0", "01", "", "18446744073709551616", "1a", "-1"});
}

TEST_CASE("Should refuse a request member with the exact schema error when "
          "its JSON type or field set is wrong") {
  // Given: small documents whose members have the wrong type or fields.
  const auto number = parsed("1");
  const auto object = parsed(R"({"a":1,"b":true})");
  const auto &fields = std::get<detail::JsonObject>(object.storage);
  const std::array<std::string_view, 2U> two{"a", "c"};
  const std::array<std::string_view, 1U> one{"a"};
  // When: expect_schema_error exercises the stated case inputs.
  expect_schema_error(
      // Then: each typed accessor refuses with its role in the message.
      [&] { static_cast<void>(detail::require_object(number, "item")); },
      "item must be an object");
  expect_schema_error(
      [&] { static_cast<void>(detail::required(fields, "z", "item")); },
      "item is missing field z");
  expect_schema_error(
      [&] { detail::require_exact_fields(fields, one, "item"); },
      "item has an unknown or missing field");
  expect_schema_error(
      [&] { detail::require_exact_fields(fields, two, "item"); },
      "item has unknown field b");
  expect_schema_error(
      [&] { static_cast<void>(detail::require_string(number, "item")); },
      "item must be a string");
  expect_schema_error(
      [&] { static_cast<void>(detail::require_boolean(number, "item")); },
      "item must be a boolean");
  expect_schema_error(
      [&] { static_cast<void>(detail::require_array(number, "item")); },
      "item must be an array");
  expect_schema_error(
      [&] { static_cast<void>(detail::parse_requested_execution(number)); },
      "requested_execution must be an object");
  REQUIRE_MESSAGE((detail::is_null(parsed("null")) && !detail::is_null(number)),
                  "null classification differs");
}

} // namespace
