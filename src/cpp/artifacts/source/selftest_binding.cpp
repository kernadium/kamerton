#include "kamerton/artifacts/selftest_result.hpp"

#include <algorithm>
#include <set>

#include "kamerton/artifacts/error.hpp"
#include "kamerton/cryptography/sha256.hpp"

namespace kamerton::artifacts {
namespace {
namespace wire = contracts::protocol::detail;

const std::string &text(const wire::JsonObject &object, std::string_view name) {
  return wire::require_string(wire::required(object, name, "private selftest"),
                              name);
}

void require_exact_answer(const wire::JsonObject &row,
                          const SelftestFixture &fixture) {
  const auto &comparison = wire::require_object(
      wire::required(row, "comparison", "private selftest"), "comparison");
  if (text(comparison, "kind") == "exact_bytes") {
    if (fixture.exact_expected.empty() ||
        cryptography::sha256_hex(fixture.exact_expected) !=
            text(comparison, "expected_sha256")) {
      throw ArtifactError(
          ArtifactErrorCode::invalid_artifact,
          "private exact answer differs from selected identity");
    }
  } else if (!fixture.exact_expected.empty()) {
    throw ArtifactError(ArtifactErrorCode::invalid_artifact,
                        "numerical row cannot adopt an exact-byte answer");
  }
}

} // namespace

wire::JsonValue::Array
selected_selftest_rows(std::span<const std::byte> roster,
                       const wire::JsonValue &selected_execution) {
  const auto document = wire::parse_protocol_json(roster);
  wire::JsonValue::Array result;
  for (const auto &value : wire::require_array(document, "private roster")) {
    const auto &row = wire::require_object(value, "row");
    const auto &comparison = wire::require_object(
        wire::required(row, "comparison", "row"), "comparison");
    if (text(comparison, "kind") == "exact_bytes" ||
        wire::canonicalize_protocol_json(
            wire::required(comparison, "admitted_route", "comparison")) ==
            wire::canonicalize_protocol_json(selected_execution)) {
      result.push_back(
          wire::parse_protocol_json(wire::canonicalize_protocol_json(value)));
    }
  }
  return result;
}

std::vector<std::size_t>
bind_selftest_fixtures(const wire::JsonValue::Array &rows,
                       std::span<const SelftestFixture> fixtures) {
  if (rows.empty() || rows.size() != fixtures.size()) {
    throw ArtifactError(
        ArtifactErrorCode::invalid_artifact,
        "private fixture set differs from complete declaration");
  }
  std::set<std::size_t> consumed;
  std::vector<std::size_t> indices;
  for (const auto &value : rows) {
    const auto &row = wire::require_object(value, "private row");
    const auto found = std::ranges::find_if(fixtures, [&](const auto &fixture) {
      return fixture.input.reference().sha256() == text(row, "input_sha256");
    });
    if (found == fixtures.end()) {
      throw ArtifactError(ArtifactErrorCode::invalid_artifact,
                          "private selected fixture is absent");
    }
    const auto index = static_cast<std::size_t>(found - fixtures.begin());
    if (!consumed.insert(index).second) {
      throw ArtifactError(ArtifactErrorCode::invalid_artifact,
                          "private fixture is consumed more than once");
    }
    require_exact_answer(row, *found);
    indices.push_back(index);
  }
  return indices;
}

bool selftest_results_passed(const wire::JsonValue::Array &rows,
                             std::span<const SelftestResult> results) {
  if (rows.empty() || results.size() != rows.size()) {
    return false;
  }
  for (std::size_t index = 0U; index < rows.size(); ++index) {
    if (results[index].fixture_id !=
            text(wire::require_object(rows[index], "row"), "fixture_id") ||
        results[index].disposition != SelftestDisposition::passed) {
      return false;
    }
  }
  return true;
}

} // namespace kamerton::artifacts
