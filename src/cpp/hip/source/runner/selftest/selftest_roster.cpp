#include "../../backend/hip_device/hip_execution_routes.hpp"
#include "../runner_internal.hpp"

#include <stdexcept>
#include <string>

#include "kamerton/artifacts/selftest_catalog.hpp"
#include "kamerton/contracts/protocol/training_state_residency.hpp"

namespace kamerton::hip::runner::detail {

JsonValue declared_training_state_residency() {
  namespace protocol = ::kamerton::contracts::protocol;
  const auto routes = declared_execution_routes();
  std::vector<protocol::TrainingStateResidencyRow> rows;
  for (const auto &route : routes) {
    const auto status = [&] {
#ifndef KAMERTON_HAS_HIP_DEVICE
      if (parse_requested_execution(route).target().backend_id ==
          backend::detail::hip_execution_routes.backend_id) {
        // The host-only image does not contain that implementation. Preserve
        // the declared route honestly; compilation is not runtime evidence.
        return protocol::TrainingStateResidencyStatus::not_started;
      }
#endif
      return protocol::TrainingStateResidencyStatus::implemented;
    }();
    // Retain main's closed-route canonical codec clone, through the shared
    // family representation rather than a duplicate HIP codec.
    rows.push_back({
        .resolved_execution =
            parse_protocol_json(canonicalize_protocol_json(route)),
        .status = status,
    });
  }
  return protocol::training_state_residency_json(rows, routes);
}

std::string authenticated_selftest_roster_sha256(
    const artifacts::SelftestRosterInputs &inputs) {
  return ::kamerton::artifacts::authenticated_selftest_roster_sha256(
      inputs, declared_selftest_roster,
      "build-owned selftest roster differs from its authenticated dispatch "
      "expansion");
}

std::string build_selftest_roster_sha256() {
  try {
    return ::kamerton::artifacts::build_selftest_roster_sha256(
        "cpp-selftest-inventory.json", declared_selftest_roster);
  } catch (const RunnerError &error) {
    throw std::runtime_error(error.what());
  }
}

} // namespace kamerton::hip::runner::detail
