#include "doctest/doctest.h"
#include "protocol_json_test_support.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <variant>

#include "kamerton/contracts/protocol/json.hpp"

namespace {
namespace protocol = kamerton::contracts::protocol;
namespace wire = protocol::detail;

std::span<const std::byte> bytes(std::string_view text) {
  return std::as_bytes(std::span(text));
}

constexpr std::string_view request_text =
    R"({"contract_id":"kamerton:engine_protocol:1.0","request_id":"binding-control","verb":"forward","output_directory":"outputs","requested_execution":{"engine_id":"none","backend_id":"none","provider_id":"none","configuration_id":"none","target_id":"none","device_id":"none","master_dtype":"fp32","compute_dtype":"fp32","accumulation_dtype":"fp32","storage_dtype":"fp32","materialization_permission":"forbid"},"allow_substitution":false,"configuration":{},"inputs":[],"expected_outputs":[{"name":"result","contract_id":"kamerton:test_result:1.0","media_type":"application/json","path":"outputs/result.json"}]})";

// Envelope-only fixture: null field values are not an authenticated outcome.
constexpr std::string_view report_text =
    R"({"capabilities":null,"contract_id":null,"error":null,"exit_code":null,"inputs":null,"outputs":null,"provenance":{"selftest":null,"snapshots":[],"source_state_configuration_sha256":null,"train_steps":[],"update_evidence":null},"refusal":null,"request_id":null,"request_sha256":null,"requested_execution":null,"resolved_execution":null,"status":null,"verb":null})";

TEST_CASE("Should borrow an exact declared output when the request owner "
          "matches its required identity") {
  // Given: a backend-free request with one explicit output declaration.
  const auto request = protocol::parse_request(bytes(request_text));
  // When: all three independently labelled fields match.
  const auto *found = request.find_output_declaration({
      .name = "result",
      .contract = "kamerton:test_result:1.0",
      .media = "application/json",
  });
  // Then: the original declaration is borrowed; each adjacent defect refuses.
  REQUIRE(found != nullptr);
  CHECK(found == &request.expected_outputs().front());
  struct RefusedOutput final {
    std::string_view case_id;
    protocol::RequiredOutput required;
  };
  const std::array cases{
      RefusedOutput{"missing-role",
                    {.name = "missing",
                     .contract = "kamerton:test_result:1.0",
                     .media = "application/json"}},
      RefusedOutput{"other-contract",
                    {.name = "result",
                     .contract = "kamerton:test_other:1.0",
                     .media = "application/json"}},
      RefusedOutput{"other-media",
                    {.name = "result",
                     .contract = "kamerton:test_result:1.0",
                     .media = "application/octet-stream"}},
  };
  for (const auto &row : cases) {
    CAPTURE(row.case_id);
    CHECK(request.find_output_declaration(row.required) == nullptr);
  }
}

TEST_CASE("Should retain the report envelope when shared parsing borrows "
          "closed provenance from canonical bytes") {
  // Given: a closed envelope, not execution or accuracy evidence.
  // When: the family contract owner parses it without engine policy.
  auto document =
      wire::parse_canonical_engine_report(bytes(report_text), "report");
  REQUIRE(document.has_value());
  const auto &report = wire::require_object(*document, "report");
  const auto &provenance =
      wire::require_engine_report_provenance(report, "report");
  // Then: canonical bytes survive and provenance borrows the owned document.
  CHECK(std::ranges::equal(wire::canonicalize_protocol_json(*document),
                           bytes(report_text)));
  CHECK(&provenance ==
        &wire::require_object(wire::required(report, "provenance", "report"),
                              "provenance"));
}

TEST_CASE("Should distinguish canonicality from schema errors when a report "
          "contains one adjacent defect") {
  // Given: the same envelope with independently named one-defect mutations.
  auto padded = std::string(report_text) + ' ';
  // When: canonicality fails without changing the parsed schema.
  // Then: absence remains distinct from malformed/unknown-member exceptions.
  CHECK_FALSE(
      wire::parse_canonical_engine_report(bytes(padded), "report").has_value());
  for (const bool nested : {false, true}) {
    CAPTURE(nested ? "unknown-provenance-member" : "unknown-report-member");
    auto document = wire::parse_protocol_json(bytes(report_text));
    auto &report = std::get<wire::JsonObject>(document.storage);
    auto &object =
        nested ? std::get<wire::JsonObject>(
                     protocol::test_support::mutable_field(report, "provenance")
                         .storage)
               : report;
    object.names.push_back("unknown");
    object.values.push_back({.storage = nullptr});
    if (nested) {
      CHECK_THROWS_AS(static_cast<void>(wire::require_engine_report_provenance(
                          report, "report")),
                      protocol::ProtocolError);
    } else {
      CHECK_THROWS_AS(
          static_cast<void>(wire::parse_canonical_engine_report(
              wire::canonicalize_protocol_json(document), "report")),
          protocol::ProtocolError);
    }
  }
}
} // namespace
