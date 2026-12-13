#include "doctest/doctest.h"

#include <algorithm>
#include <array>
#include <span>
#include <stdexcept>
#include <string>

#include "../../../contracts/tests/protocol_json_test_support.hpp"
#include "../../source/runner/capability/private_capabilities.hpp"
#include "../../source/runner/strict_scalar_evidence.hpp"
#include "kamerton/artifacts/filesystem.hpp"
#include "kamerton/artifacts/selftest_catalog.hpp"
#include "kamerton/contracts/protocol/selftest_inventory.hpp"
#include "kamerton/kokkos/runner/runner_error.hpp"

namespace {
namespace detail = kamerton::kokkos::runner::detail;
namespace wire = kamerton::contracts::protocol::detail;
using kamerton::contracts::protocol::test_support::mutable_field;

std::string receipt_document(std::string_view token) {
  return "{\"generator_receipt\":{\"python_startup\":{\"hash_kat\":" +
         std::string(token) + "}}}";
}

wire::JsonValue fixture_document(std::string_view document) {
  return wire::parse_strict_math_fixture_json(
      std::as_bytes(std::span(document.data(), document.size())));
}

TEST_CASE("Should retain signed receipt tokens as text only when the protected "
          "strict fixture bridge reads its exact metadata path") {
  // Given: signed-int64 boundaries and the unchanged protected startup hash.
  for (const std::string_view token :
       {"-9223372036854775808", "9223372036854775807",
        "-7580784973652022442"}) {
    CAPTURE(token);
    const auto bytes = receipt_document(token);
    // When: artifact parsing reads the complete document without rewriting it.
    auto document = fixture_document(bytes);
    auto &receipt = mutable_field(document, "generator_receipt");
    auto &startup = mutable_field(receipt, "python_startup");
    // Then: no rounded numeric representation or protocol exception leaks out.
    CHECK(wire::require_string(mutable_field(startup, "hash_kat"), "hash") ==
          token);
    CHECK_THROWS_AS(static_cast<void>(wire::parse_protocol_json(
                        std::as_bytes(std::span(bytes.data(), bytes.size())))),
                    kamerton::contracts::protocol::ProtocolError);
  }
}

TEST_CASE("Should refuse unsafe integers outside the single receipt field "
          "when strict fixture parsing encounters another JSON path") {
  // Given: near-matching decoded object paths, arrays and a consumed field.
  constexpr std::array documents{
      R"({"hash_kat":9223372036854775807})",
      R"({"generator_receipt":{"hash_kat":9223372036854775807}})",
      R"({"python_startup":{"hash_kat":9223372036854775807}})",
      R"({"generator_receipt":{"python_startup":{"other":9223372036854775807}}})",
      R"({"extra":{"generator_receipt":{"python_startup":{"hash_kat":9223372036854775807}}}})",
      R"({"generator_receipt":[{"python_startup":{"hash_kat":9223372036854775807}}]})",
      R"({"generator_receipt":{"python_startup":[{"hash_kat":9223372036854775807}]}})",
      R"({"generator_receipt":{"python_startup":{"hash_kat":[9223372036854775807]}}})",
      R"({"operations":{"log32":9223372036854775807}})",
  };
  for (const std::string_view document : documents) {
    CAPTURE(document);
    // When: the fixture parser reads an unsafe integer at another JSON path.
    // Then: lookalikes, array elements and wrappers do not inherit the bridge.
    CHECK_THROWS_AS(static_cast<void>(fixture_document(document)),
                    kamerton::contracts::protocol::ProtocolError);
  }
}

TEST_CASE("Should preserve fixture grammar refusals when the receipt bridge "
          "encounters malformed documents or non-int64 tokens") {
  // Given: overflow, noninteger tokens and the existing strict grammar limits.
  for (const std::string_view token :
       {"9223372036854775808", "-9223372036854775809", "1.0", "1e0", "01", "-",
        "1e400"}) {
    CAPTURE(token);
    // When: the bridge reads a token outside its signed-int64 grammar.
    // Then: it refuses the token rather than truncating or rounding it.
    CHECK_THROWS_AS(
        static_cast<void>(fixture_document(receipt_document(token))),
        kamerton::contracts::protocol::ProtocolError);
  }
  const std::array malformed{
      receipt_document("1") + "x",
      std::string(
          R"({"generator_receipt":{"python_startup":{"hash_kat":1,"\u0068ash_kat":2}}})"),
      std::string("[\"\xff\"]"),
      std::string("[\"\\ud800\"]"),
      std::string(65U, '[') + std::string(65U, ']'),
  };
  for (const auto &document : malformed) {
    CAPTURE(document);
    CHECK_THROWS_AS(static_cast<void>(fixture_document(document)),
                    kamerton::contracts::protocol::ProtocolError);
  }
}

void mutate_fixture(wire::JsonValue &document, std::string_view defect) {
  auto &rows = std::get<wire::JsonValue::Array>(
      mutable_field(mutable_field(document, "operations"), "log32").storage);
  const auto selected = std::ranges::find_if(rows, [](const auto &value) {
    const auto &expected = wire::require_object(
        wire::required(wire::require_object(value, "row"), "expected", "row"),
        "expected");
    return std::ranges::find(expected.names, "bits") != expected.names.end();
  });
  REQUIRE(selected != rows.end());
  if (defect == "value") {
    mutable_field(mutable_field(*selected, "expected"), "bits").storage =
        std::string("00000001");
  } else if (defect == "missing") {
    rows.erase(selected);
  } else if (defect == "duplicate") {
    rows.push_back(*selected);
  } else {
    mutable_field(*selected, "input_bits").storage = std::string("0");
  }
}

TEST_CASE("Should refuse mismatched fixture words when the same independent "
          "scalar battery is retained") {
  // Given: the current authored source fixture and unchanged executed host
  // witnesses, not a GPU verdict.
  constexpr std::uint64_t maximum_control_bytes = 16ULL * 1024ULL * 1024ULL;
  const auto bytes = kamerton::artifacts::read_bounded_file(
      "canonical-reference/tests/fixtures/strict_math/strict-math-kats.json",
      maximum_control_bytes);
  const auto original = wire::parse_strict_math_fixture_json(bytes);
  const auto witnesses =
      kamerton::determinism::observe_strict_scalar_semantics();
  // When: current source words are joined, then each adjacent defect changes
  // only fixture metadata.
  CHECK_NOTHROW(detail::validate_strict_fixture_witnesses(
      wire::require_object(original, "strict fixture"), witnesses));
  for (const std::string_view defect :
       {"value", "missing", "duplicate", "width"}) {
    CAPTURE(defect);
    auto changed = original;
    mutate_fixture(changed, defect);
    // Then: no changed, absent, repeated or malformed KAT word can be
    // relabelled as the executed fixture.
    CHECK_THROWS_AS(
        detail::validate_strict_fixture_witnesses(
            wire::require_object(changed, "strict fixture"), witnesses),
        std::logic_error);
  }
}

TEST_CASE("Should refuse source-copy route substitution when capability "
          "metadata is current") {
  // Given: the current source configuration, authenticated as an ordinary
  // runtime artifact.
  const auto bytes = kamerton::artifacts::read_bounded_file(
      KAMERTON_KOKKOS_PROPOSAL_RESOURCE_PATH, 16ULL * 1024ULL * 1024ULL);
  const auto original = wire::parse_protocol_json(bytes);
  const kamerton::contracts::protocol::OutputDeclaration declaration{
      "capability_registration_proposal", "kamerton:engine_protocol:1.0",
      "application/json", "proposal.json"};
  const kamerton::artifacts::ArtifactPayload control{declaration, bytes};
  CHECK_NOTHROW(
      static_cast<void>(detail::private_capability_registrations(control)));
  // When: one semantic field or required route is changed without corrupting
  // payload authentication.
  for (const std::string_view defect :
       {"schema", "engine_id", "provider_id", "configuration_id",
        "missing-route", "registered"}) {
    CAPTURE(defect);
    auto changed = original;
    if (defect == "schema") {
      mutable_field(changed, "schema").storage =
          std::string("unknown_schema_v1");
    } else if (defect == "missing-route") {
      std::get<wire::JsonValue::Array>(
          mutable_field(changed, "additional_requested_execution_proposals")
              .storage)
          .clear();
    } else if (defect == "registered") {
      mutable_field(changed, "registered").storage = true;
    } else {
      mutable_field(mutable_field(changed, "requested_execution"), defect)
          .storage = std::string("foreign_route_value");
    }
    const kamerton::artifacts::ArtifactPayload candidate{
        declaration, wire::canonicalize_protocol_json(changed)};
    // Then: no other engine, provider, configuration or incomplete route set
    // replaces this compiled implementation.
    CHECK_THROWS_AS(
        static_cast<void>(detail::private_capability_registrations(candidate)),
        kamerton::kokkos::runner::RunnerError);
  }
}

TEST_CASE("Should preserve the complete Kokkos declaration when the retained "
          "selftest inventory expands both routes") {
  // Given: the retained selftest inventory and Kokkos registration proposal.
  constexpr std::uint64_t maximum_control_bytes = 16ULL * 1024ULL * 1024ULL;
  const auto inventory = kamerton::artifacts::read_bounded_file(
      "tests/conformance/selftest-fixtures/manifest.json",
      maximum_control_bytes);
  const auto declaration =
      wire::parse_protocol_json(kamerton::artifacts::read_bounded_file(
          KAMERTON_KOKKOS_PROPOSAL_RESOURCE_PATH, maximum_control_bytes));
  const auto &root = wire::require_object(declaration, "approved declaration");
  const auto &additional = wire::require_array(
      wire::required(root, "additional_requested_execution_proposals",
                     "declaration"),
      "additional routes");
  REQUIRE(additional.size() == 1U);
  const std::array routes{
      wire::parse_protocol_json(wire::canonicalize_protocol_json(
          wire::required(root, "requested_execution", "declaration"))),
      wire::parse_protocol_json(wire::canonicalize_protocol_json(
          wire::required(wire::require_object(additional.front(), "route"),
                         "requested_execution", "route"))),
  };
  const auto selected =
      kamerton::artifacts::selftest_inventory_reference(inventory);

  // When: the shared encoder expands the two Kokkos routes.
  const auto roster =
      wire::expand_selftest_inventory(inventory, selected, routes);

  // Then: all eight canonical declaration rows round-trip unchanged.
  CHECK_FALSE(roster.empty());
  const auto document = wire::parse_protocol_json(roster);
  CHECK(wire::require_array(document, "complete declaration").size() == 8U);
  CHECK(wire::canonicalize_protocol_json(document) == roster);
}
} // namespace
