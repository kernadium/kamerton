#include "doctest/doctest.h"

#include "../../../../test/common_selftest_test_support.hpp"
#include <algorithm>
#include <array>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

#include "../../../source/runner/runner_internal.hpp"
#include "../process_test_support.hpp"
#include "../runner_test_support.hpp"

namespace {
namespace runner = kamerton::hip::runner;
namespace detail = runner::detail;
namespace support = runner::test_support;
namespace cryptography = kamerton::cryptography;

[[nodiscard]] detail::JsonValue retained_generation_metadata() {
  const auto inventory =
      kamerton::common_selftest_test_support::inventory_bytes(
          KAMERTON_RUNNER_REPOSITORY);
  const auto document = detail::parse_protocol_json(inventory);
  return detail::required(
      detail::require_object(document, "selected inventory"),
      "generation_identity", "selected inventory");
}

// Parser-only declarations, not KAT answers or a shipping fixture roster.
[[nodiscard]] detail::JsonValue common_declarations() {
  constexpr std::array<std::string_view, 4> names{
      "dtype_scalar_conversion_kat",
      "initialization_kat",
      "normal_random_numbers_kat",
      "random_permutation_kat",
  };
  constexpr std::array<std::string_view, 4> contracts{
      "kamerton:scalar_conversion_kat:1.0",
      "kamerton:initialization:1.0",
      "kamerton:engine_protocol:1.0",
      "kamerton:engine_protocol:1.0",
  };
  constexpr std::array<std::string_view, 4> encodings{
      "little_endian_words_utf8_route_order_retained_vector_order",
      "retained_parameter_tensorpack",
      "binary32_little_endian_vector_order",
      "uint32_little_endian_vector_order",
  };
  const std::string digest(64U, 'a');
  std::string rows;
  std::string encoding;
  for (std::size_t index = 0U; index < names.size(); ++index) {
    if (index != 0U) {
      rows += ',';
      encoding += ',';
    }
    const std::string name(names[index]);
    rows +=
        "{\"fixture_id\":\"" + name + "\",\"purpose\":\"" + name +
        "\",\"contract_id\":\"" + std::string(contracts[index]) +
        "\",\"input_sha256\":\"" + digest +
        "\",\"comparison\":{\"kind\":\"exact_bytes\",\"expected_sha256\":\"" +
        digest + "\"}}";
    encoding += "\"" + name + "\":\"" + std::string(encodings[index]) + "\"";
  }
  auto result = detail::parse_protocol_json(support::bytes(
      "{\"contract_id\":\"kamerton:engine_protocol:1.0\","
      "\"artifact_set_kind\":\"selftest_fixture_inventory\","
      "\"artifacts\":[{\"sha256\":\"" +
      digest + "\",\"byte_count\":\"1\",\"path\":\"objects/sha256/aa/" +
      digest + "\"}],\"common_rows\":[" + rows +
      "],\"common_output_encoding\":{" + encoding + "}}"));
  // Preserve real authenticated generation metadata; no old-shape fabrication.
  auto &object = std::get<detail::JsonObject>(result.storage);
  object.names.emplace_back("generation_identity");
  object.values.push_back(retained_generation_metadata());
  return result;
}

[[nodiscard]] ::kamerton::contracts::protocol::ArtifactReference
inventory_identity(std::span<const std::byte> bytes) {
  return {
      "selftest_inventory",
      std::string(::kamerton::contracts::protocol::engine_protocol_contract_id),
      "application/json",
      "fixtures/inventory.json",
      std::to_string(bytes.size()),
      cryptography::sha256_hex(bytes)};
}

[[nodiscard]] detail::JsonValue route_declarations() {
  auto document = common_declarations();
  detail::JsonValue::Array templates;
  for (const std::string_view fixture :
       {"graph_case1a_forward_backward", "optimizer_apply_kat"}) {
    for (const std::string_view mode : {"bf16", "fp32"}) {
      const std::string comparison_member =
          fixture == "optimizer_apply_kat" ? "variants" : "comparisons";
      // Opaque parser-test bodies, never shared material or numerical answers.
      templates.push_back(detail::parse_protocol_json(support::bytes(
          "{\"numeric_mode\":\"" + std::string(mode) +
          "\",\"row\":{\"fixture_id\":\"" + std::string(fixture) +
          "\",\"purpose\":\"" + std::string(fixture) +
          "\",\"contract_id\":\"kamerton:engine_protocol:1.0\","
          "\"input_sha256\":\"" +
          std::string(64U, 'a') +
          "\",\"comparison\":{\"kind\":\"numerical\",\"" + comparison_member +
          "\":[{\"parser_body\":\"" + std::string(mode) + "\"}]}}}")));
    }
  }
  auto &object = std::get<detail::JsonObject>(document.storage);
  object.names.emplace_back("route_templates");
  object.values.push_back({.storage = std::move(templates)});
  return document;
}

} // namespace

TEST_CASE("Should retain the complete declared roster when the final shared "
          "inventory is selected") {
  // Given: the once-materialized shared inventory and its independent identity.
  const std::filesystem::path repository(KAMERTON_RUNNER_REPOSITORY);
  const auto inventory =
      kamerton::common_selftest_test_support::inventory_bytes(repository);
  const auto identity =
      ::kamerton::artifacts::selftest_inventory_reference(inventory);
  // When: the existing consumer expands dispatch-owned routes without
  // execution.
  const auto roster = detail::declared_selftest_roster(inventory, identity);
  const auto directory =
      runner::process_test_support::case_directory("declared-selftest-roster");
  runner::process_test_support::write_fixture(directory / "roster.json",
                                              roster);
  // Then: the array covers four common and two rows for the BF16 route.
  const auto document = detail::parse_protocol_json(roster);
  CHECK(detail::require_array(document, "roster").size() == 6U);
  CHECK(detail::canonicalize_protocol_json(document) == roster);
  CHECK(detail::authenticated_selftest_roster_sha256({
            .inventory = inventory,
            .roster = roster,
        }) == cryptography::sha256_hex(roster));
  CHECK(detail::build_selftest_roster_sha256() ==
        cryptography::sha256_hex(roster));
  auto substituted = roster;
  substituted.back() = std::byte{' '};
  CHECK_THROWS_AS(
      static_cast<void>(detail::authenticated_selftest_roster_sha256({
          .inventory = inventory,
          .roster = substituted,
      })),
      std::runtime_error);
  CHECK_THROWS_AS(
      static_cast<void>(detail::authenticated_selftest_roster_sha256({
          .inventory = inventory,
          .roster = {},
      })),
      std::runtime_error);
  auto changed_inventory = inventory;
  changed_inventory.back() = std::byte{' '};
  CHECK_THROWS_AS(
      static_cast<void>(detail::authenticated_selftest_roster_sha256({
          .inventory = changed_inventory,
          .roster = roster,
      })),
      runner::RunnerError);
}

TEST_CASE("Should preserve declared common rows when the selected inventory is "
          "authenticated") {
  // Given: parser declarations and their externally selected identity.
  const auto document = common_declarations();
  const auto bytes = detail::canonicalize_protocol_json(document);
  const auto identity = inventory_identity(bytes);
  // When: the native consumer extracts common rows without executing a KAT.
  const auto rows = detail::declared_common_selftest_rows(bytes, identity);
  // Then: no expected value, ordering or comparison declaration is regenerated.
  const auto &object = detail::require_object(document, "test inventory");
  const auto &expected =
      detail::required(object, "common_rows", "test inventory");
  CHECK(detail::canonicalize_protocol_json({.storage = rows}) ==
        detail::canonicalize_protocol_json(expected));
  CHECK(rows.size() == 4U);
}

TEST_CASE("Should reject changed inventory bytes when the selected identity is "
          "retained") {
  // Given: the original independently selected inventory identity.
  auto bytes = detail::canonicalize_protocol_json(common_declarations());
  const auto identity = inventory_identity(bytes);
  // When: content or byte count changes after selection.
  bytes.back() = std::byte{' '};
  // Then: the declarations never become roster authority.
  CHECK_THROWS_AS(
      static_cast<void>(detail::declared_common_selftest_rows(bytes, identity)),
      runner::RunnerError);
  bytes.pop_back();
  CHECK_THROWS_AS(
      static_cast<void>(detail::declared_common_selftest_rows(bytes, identity)),
      runner::RunnerError);
}

TEST_CASE("Should reject incomplete common declarations when their inventory "
          "is authenticated") {
  // Given: an authenticated producer document with a missing expected object.
  auto bytes = detail::canonicalize_protocol_json(common_declarations());
  std::string text;
  for (const auto byte : bytes) {
    text.push_back(static_cast<char>(std::to_integer<unsigned char>(byte)));
  }
  const auto expected = text.find("expected_sha256\":\"");
  REQUIRE(expected != std::string::npos);
  text[expected + std::string_view("expected_sha256\":\"").size()] = 'b';
  bytes = support::bytes(text);
  // When: the producer identity is valid but its declared answer is absent.
  const auto identity = inventory_identity(bytes);
  // Then: common-row admission fails rather than manufacturing an answer.
  CHECK_THROWS_AS(
      static_cast<void>(detail::declared_common_selftest_rows(bytes, identity)),
      runner::RunnerError);
}

TEST_CASE("Should declare complete routes when ordinary dispatch owns roster "
          "admission") {
  // Given: dispatch-owned declarations, including unavailable device routes.
  const auto routes = detail::declared_execution_routes();
  REQUIRE(routes.size() == 1U);
  std::set<std::string> identities;
  std::set<std::string> configurations;
  for (const auto &route : routes) {
    const auto canonical = detail::canonicalize_protocol_json(route);
    std::string execution;
    for (const auto byte : canonical) {
      execution.push_back(
          static_cast<char>(std::to_integer<unsigned char>(byte)));
    }
    // When: each declaration enters the same ordinary dispatch as a request.
    const auto request =
        // When: kamerton::contracts::protocol::parse_request exercises the
        // stated case inputs.
        ::kamerton::contracts::protocol::parse_request(support::bytes(
            support::request_json("selftest", false, false, "{}", execution)));
    const auto selected = runner::dispatch(request);
    // Then: complete identities are accepted without collapsing to dtype
    // aliases.
    CHECK(selected.route() == runner::ProtocolCommand::selftest);
    identities.insert(cryptography::sha256_hex(canonical));
    configurations.insert(
        request.requested_execution().target().configuration_id);
  }
  CHECK(identities.size() == routes.size());
  const std::set<std::string> expected{"cpp_hip_rocm_gfx1151_bf16"};
  CHECK(configurations == expected);
}

TEST_CASE(
    "Should bind every declared route when authenticated templates expand") {
  // Given: four common rows and the declared BF16 GPU route; no CPU or FP32 GPU
  // routes are declared.
  const auto document = route_declarations();
  const auto bytes = detail::canonicalize_protocol_json(document);
  const auto identity = inventory_identity(bytes);
  // When: full-roster bytes are built without fixture execution or generation.
  const auto roster_bytes = detail::declared_selftest_roster(bytes, identity);
  const auto roster = detail::parse_protocol_json(roster_bytes);
  const auto &rows = detail::require_array(roster, "test roster");
  REQUIRE(rows.size() == 6U);
  std::string previous;
  std::set<std::string> route_ids;
  std::size_t numerical_count = 0U;
  std::set<std::string> purposes;
  for (const auto &value : rows) {
    const auto &row = detail::require_object(value, "test row");
    const auto &fixture = detail::require_string(
        detail::required(row, "fixture_id", "test row"), "test id");
    // Then: UTF-8 order and full route identities cannot collapse or duplicate.
    CHECK(previous < fixture);
    previous = fixture;
    const auto &comparison = detail::require_object(
        detail::required(row, "comparison", "test row"), "test comparison");
    if (detail::require_string(detail::required(comparison, "kind", "test"),
                               "test") != "numerical") {
      continue;
    }
    ++numerical_count;
    const auto &route = detail::required(comparison, "admitted_route", "test");
    const auto route_bytes = detail::canonicalize_protocol_json(route);
    const auto route_digest = cryptography::sha256_hex(route_bytes);
    const auto &purpose = detail::require_string(
        detail::required(row, "purpose", "test"), "test");
    CHECK(fixture == purpose + "__" + route_digest);
    route_ids.insert(route_digest);
    const auto execution = detail::parse_requested_execution(route);
    CHECK(execution.target().configuration_id == "cpp_hip_rocm_gfx1151_bf16");
    purposes.insert(purpose);
    const auto member =
        purpose == "optimizer_apply_kat" ? "variants" : "comparisons";
    const auto &body = detail::require_array(
        detail::required(comparison, member, "test"), "test");
    REQUIRE(body.size() == 1U);
    CHECK(detail::require_string(
              detail::required(detail::require_object(body.front(), "test"),
                               "parser_body", "test"),
              "test") == execution.data_types().compute);
  }
  CHECK(numerical_count == 2U);
  CHECK(rows.size() - numerical_count == 4U);
  CHECK(purposes == std::set<std::string>{"graph_case1a_forward_backward",
                                          "optimizer_apply_kat"});
  CHECK(route_ids.size() == 1U);
  CHECK(roster_bytes == detail::declared_selftest_roster(bytes, identity));
}

TEST_CASE("Should refuse a partial roster when selected inventory lacks route "
          "templates") {
  // Given: valid common declarations without either route template family.
  const auto bytes = detail::canonicalize_protocol_json(common_declarations());
  const auto identity = inventory_identity(bytes);
  // When: a caller asks for the complete build roster.
  // Then: common-only inventory cannot silently become full roster authority.
  CHECK_THROWS_AS(
      static_cast<void>(detail::declared_selftest_roster(bytes, identity)),
      runner::RunnerError);
}

TEST_CASE("Should reject incomplete template families when their selected "
          "identity is valid") {
  // Given: an authenticated inventory missing one optimizer/numeric-mode row.
  auto document = route_declarations();
  auto &object = std::get<detail::JsonObject>(document.storage);
  auto &templates =
      std::get<detail::JsonValue::Array>(object.values.back().storage);
  templates.erase(templates.begin());
  const auto bytes = detail::canonicalize_protocol_json(document);
  const auto identity = inventory_identity(bytes);
  // When: the producer identity matches but route coverage is incomplete.
  // Then: no digest can be obtained for an incomplete declared route set.
  CHECK_THROWS_AS(
      static_cast<void>(detail::declared_selftest_roster(bytes, identity)),
      runner::RunnerError);
}
