#include "kamerton/artifacts/selftest_result.hpp"

#include <algorithm>

#include "kamerton/artifacts/error.hpp"

namespace kamerton::artifacts {
namespace {
namespace protocol = contracts::protocol;
namespace wire = protocol::detail;

using configuration::json_fields::append;

[[noreturn]] void invalid() {
  throw ArtifactError(
      ArtifactErrorCode::invalid_artifact,
      "private selftest report lacks complete ordered evidence");
}

const std::string &text(const wire::JsonObject &row, std::string_view field) {
  return wire::require_string(wire::required(row, field, "selftest report"),
                              field);
}

wire::JsonValue
identity_field(std::span<const protocol::ContentIdentity> identities,
               bool exact) {
  if (exact) {
    if (identities.size() != 1U) {
      invalid();
    }
    return protocol::content_identity_json(identities.front());
  }
  wire::JsonValue::Array result;
  for (const auto &identity : identities) {
    result.push_back(protocol::content_identity_json(identity));
  }
  return {.storage = std::move(result)};
}

std::vector<std::string> site_ids(const wire::JsonValue::Array &sites) {
  std::vector<std::string> result;
  for (const auto &value : sites) {
    result.push_back(
        text(wire::require_object(value, "site"), "comparison_id"));
  }
  return result;
}

std::vector<std::vector<std::string>>
declared_groups(const wire::JsonObject &comparison, bool graph) {
  std::vector<std::vector<std::string>> groups;
  if (graph) {
    std::string previous;
    for (const auto &value : wire::require_array(
             wire::required(comparison, "comparisons", "graph comparison"),
             "sites")) {
      const auto &site = wire::require_object(value, "graph site");
      const auto &phase = text(site, "phase");
      if (phase != previous) {
        groups.emplace_back();
        previous = phase;
      }
      groups.back().push_back(text(site, "comparison_id"));
    }
  } else {
    for (const auto &variant : wire::require_array(
             wire::required(comparison, "variants", "optimizer comparison"),
             "variants")) {
      for (const auto &step : wire::require_array(
               wire::required(wire::require_object(variant, "variant"), "steps",
                              "variant"),
               "steps")) {
        std::vector<std::string> ids;
        for (const auto &group : wire::require_array(
                 wire::required(wire::require_object(step, "step"), "groups",
                                "step"),
                 "groups")) {
          auto selected = site_ids(wire::require_array(
              wire::required(wire::require_object(group, "group"),
                             "comparisons", "group"),
              "sites"));
          ids.insert(ids.end(), selected.begin(), selected.end());
        }
        groups.push_back(std::move(ids));
      }
    }
  }
  if (groups.size() != (graph ? 2U : 8U)) {
    invalid();
  }
  return groups;
}

wire::JsonValue numerical_evidence(const wire::JsonObject &row,
                                   const SelftestComparisonRow &evidence,
                                   bool &passed) {
  const auto &comparison = wire::required(row, "comparison", "row");
  const auto groups =
      declared_groups(wire::require_object(comparison, "comparison"),
                      text(row, "purpose") == "graph_case1a_forward_backward");
  if (evidence.results.size() != groups.size()) {
    invalid();
  }
  wire::JsonValue::Array results;
  for (std::size_t index = 0U; index < groups.size(); ++index) {
    const auto &result = evidence.results[index];
    if (const auto *verdict =
            std::get_if<protocol::ToleranceComparisonVerdict>(&result)) {
      std::vector<std::string> actual;
      actual.reserve(verdict->comparisons.size());
      for (const auto &diagnostic : verdict->comparisons) {
        actual.push_back(diagnostic.comparison_id);
      }
      if (actual != groups[index]) {
        invalid();
      }
    }
    passed = protocol::tolerance_result_passed(result) && passed;
    results.push_back(protocol::tolerance_result_json(result));
  }
  wire::JsonObject object;
  // The authenticated declaration is already canonical; this is a closed
  // representation clone, not an interpretation or tolerance calculation.
  append(
      object, "declared_comparison",
      wire::parse_protocol_json(wire::canonicalize_protocol_json(comparison)));
  append(object, "results", {.storage = std::move(results)});
  return {.storage = std::move(object)};
}

wire::JsonValue result_row(const wire::JsonObject &row,
                           const SelftestIdentities &identities,
                           const SelftestComparisonRow *numerical,
                           bool &passed) {
  const bool exact = numerical == nullptr;
  wire::JsonValue evidence{.storage = nullptr};
  if (exact) {
    passed = identities.expected.front().sha256 ==
                 identities.observed.front().sha256 &&
             passed;
    wire::JsonObject object;
    append(object, "expected_sha256",
           {.storage = identities.expected.front().sha256});
    append(object, "observed_sha256",
           {.storage = identities.observed.front().sha256});
    evidence.storage = std::move(object);
  } else {
    evidence = numerical_evidence(row, *numerical, passed);
  }
  wire::JsonObject result;
  append(result, "fixture_id", {.storage = identities.fixture_id});
  append(result, "comparison_kind",
         {.storage = std::string(exact ? "exact_bytes" : "numerical")});
  append(result, "expected_identity",
         identity_field(identities.expected, exact));
  append(result, "observed_identity",
         identity_field(identities.observed, exact));
  append(result, "comparison_evidence", std::move(evidence));
  append(result, "verdict",
         {.storage = std::string(passed ? "passed" : "failed")});
  return {.storage = std::move(result)};
}
} // namespace

SelftestReport
compose_selftest_report(std::span<const std::byte> roster,
                        std::string_view roster_sha256,
                        std::span<const SelftestResult> observations,
                        std::span<const SelftestIdentities> identities,
                        std::span<const SelftestComparisonRow> comparisons) {
  if (observations.size() != identities.size() || comparisons.size() != 2U) {
    invalid();
  }
  const auto document = wire::parse_protocol_json(roster);
  const auto &declared = wire::require_array(document, "roster");
  wire::JsonValue::Array rows;
  bool all_passed = true;
  std::size_t numerical_index = 0U;
  for (std::size_t index = 0U; index < identities.size(); ++index) {
    const auto &identity = identities[index];
    if (identity.fixture_id != observations[index].fixture_id ||
        identity.expected.empty() ||
        identity.expected.size() != identity.observed.size()) {
      invalid();
    }
    const auto found = std::ranges::find_if(declared, [&](const auto &value) {
      return text(wire::require_object(value, "row"), "fixture_id") ==
             identity.fixture_id;
    });
    if (found == declared.end()) {
      invalid();
    }
    const auto &row = wire::require_object(*found, "row");
    const auto &comparison = wire::require_object(
        wire::required(row, "comparison", "row"), "comparison");
    const SelftestComparisonRow *evidence = nullptr;
    if (text(comparison, "kind") == "numerical") {
      if (numerical_index >= comparisons.size() ||
          comparisons[numerical_index].fixture_id != identity.fixture_id) {
        invalid();
      }
      evidence = &comparisons[numerical_index++];
    }
    bool passed =
        observations[index].disposition == SelftestDisposition::passed;
    rows.push_back(result_row(row, identity, evidence, passed));
    all_passed = passed && all_passed;
  }
  if (numerical_index != comparisons.size()) {
    invalid();
  }
  wire::JsonObject selftest;
  append(selftest, "fixture_roster_sha256",
         {.storage = std::string(roster_sha256)});
  append(selftest, "results", {.storage = std::move(rows)});
  return {.provenance = {.storage = std::move(selftest)}, .passed = all_passed};
}

} // namespace kamerton::artifacts
