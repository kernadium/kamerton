#pragma once

#include "../../../../test/common_selftest_test_support.hpp"
#include "../../../source/runner/selftest/private_selftest.hpp"
#include "../../../source/runner/training/training_residency.hpp"
#include "kamerton/artifacts/filesystem.hpp"

namespace kamerton::kokkos::runner::test_support {

struct PrivateSelftestInputs final {
  std::vector<std::byte> inventory;
  std::vector<std::byte> roster;
  std::vector<artifacts::SelftestFixture> fixtures;
  contracts::protocol::detail::JsonValue execution;
};

inline PrivateSelftestInputs
private_selftest_inputs(std::string_view mode = "fp32") {
  PrivateSelftestInputs inputs{};
  kamerton::common_selftest_test_support::with_open_catalog(
      ".", [&](const auto &catalog, const auto &bytes, const auto &reference,
               const auto &) {
        inputs.inventory = bytes;
        inputs.roster =
            detail::private_declared_selftest_roster(bytes, reference);
        namespace wire = contracts::protocol::detail;
        const auto residency = detail::proposed_training_state_residency();
        for (const auto &value : wire::require_array(residency, "routes")) {
          const auto &route = wire::required(wire::require_object(value, "row"),
                                             "resolved_execution", "row");
          if (wire::parse_requested_execution(route).data_types().compute ==
              mode) {
            inputs.execution = wire::parse_protocol_json(
                wire::canonicalize_protocol_json(route));
          }
        }
        inputs.fixtures =
            detail::private_selftest_callbacks()
                .driver(inputs.inventory, inputs.roster, inputs.execution)
                .load(catalog);
      });
  return inputs;
}

struct ActiveRosterRow final {
  std::string fixture_id;
  bool exact_bytes;
  std::string purpose;
};

[[nodiscard]] inline std::vector<ActiveRosterRow>
active_roster_rows(const PrivateSelftestInputs &inputs) {
  namespace wire = contracts::protocol::detail;
  const auto document = wire::parse_protocol_json(inputs.roster);
  const auto expected_execution =
      wire::canonicalize_protocol_json(inputs.execution);
  std::vector<ActiveRosterRow> rows;
  for (const auto &value : wire::require_array(document, "roster")) {
    const auto &row = wire::require_object(value, "row");
    const auto &comparison = wire::require_object(
        wire::required(row, "comparison", "row"), "comparison");
    const bool exact =
        wire::require_string(wire::required(comparison, "kind", "comparison"),
                             "kind") == "exact_bytes";
    if (!exact && wire::canonicalize_protocol_json(wire::required(
                      comparison, "admitted_route", "comparison")) !=
                      expected_execution) {
      continue;
    }
    rows.push_back(
        {wire::require_string(wire::required(row, "fixture_id", "row"), "id"),
         exact,
         wire::require_string(wire::required(row, "purpose", "row"),
                              "purpose")});
  }
  return rows;
}

} // namespace kamerton::kokkos::runner::test_support
