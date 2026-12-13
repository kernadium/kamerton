#include "common_selftest_execution.hpp"

#include "private_selftest.hpp"

#include <algorithm>
#include <stdexcept>

#include "../training/training_residency.hpp"
#include "kamerton/artifacts/selftest_catalog.hpp"
#include "kamerton/contracts/protocol/selftest_inventory.hpp"
#include "kamerton/kokkos/engine/engine.hpp"
#include "kamerton/kokkos/engine/state.hpp"
#include "kamerton/kokkos/runner/runner_error.hpp"

namespace kamerton::kokkos::runner::detail {
namespace protocol = ::kamerton::contracts::protocol;
namespace wire = protocol::detail;

void require_private_selftest_execution(const wire::JsonValue &execution) {
  static_cast<void>(wire::parse_requested_execution(execution));
  const auto bytes = wire::canonicalize_protocol_json(execution);
  const auto source = proposed_training_state_residency();
  const auto &rows = wire::require_array(source, "private source routes");
  if (!std::ranges::any_of(rows, [&](const auto &row) {
        return wire::canonicalize_protocol_json(
                   wire::required(wire::require_object(row, "route row"),
                                  "resolved_execution", "route row")) == bytes;
      })) {
    throw RunnerError(
        RunnerErrorCode::invalid_execution,
        "private selftest execution is not this engine's proposal");
  }
}

std::vector<std::byte> private_declared_selftest_roster(
    std::span<const std::byte> inventory_bytes,
    const protocol::ArtifactReference &selected) try {
  // The engine owns its complete private route denominator. The once-owned
  // Contracts encoder receives values, never a dispatcher/capability provider.
  const auto source = proposed_training_state_residency();
  std::vector<wire::JsonValue> routes;
  for (const auto &row : wire::require_array(source, "private source routes")) {
    const auto &execution =
        wire::required(wire::require_object(row, "route row"),
                       "resolved_execution", "route row");
    require_private_selftest_execution(execution);
    routes.push_back(
        wire::parse_protocol_json(wire::canonicalize_protocol_json(execution)));
  }
  return wire::expand_selftest_inventory(inventory_bytes, selected, routes);
} catch (const wire::SelftestInventoryError &error) {
  throw RunnerError(RunnerErrorCode::invalid_artifact, error.what());
} catch (const protocol::ProtocolError &error) {
  // The runner error type, not the representation codec, classifies it.
  throw RunnerError(::kamerton::runner::protocol_error_code(error.code()),
                    error.what());
}

std::string private_build_selftest_roster_sha256() {
  try {
    return ::kamerton::artifacts::build_selftest_roster_sha256(
        "cpp-kokkos-private-selftest-inventory.json",
        private_declared_selftest_roster);
  } catch (const RunnerError &error) {
    throw std::runtime_error(error.what());
  }
}

std::string private_authenticated_selftest_roster_sha256(
    const artifacts::SelftestRosterInputs &inputs) {
  return ::kamerton::artifacts::authenticated_selftest_roster_sha256(
      inputs, private_declared_selftest_roster,
      "private build-owned roster differs from its exact source expansion");
}

std::vector<std::byte> execute_common_selftest(
    std::span<const std::byte> fixture_bytes,
    const protocol::ArtifactReference &selected,
    std::span<const artifacts::ArtifactPayload> dependencies,
    const wire::JsonValue &execution) {
  return ::kamerton::runner::execute_engine_common_selftest<
      engine::InitializedEngine, engine::EngineStateDump, engine::initialize,
      engine::dump_state>(fixture_bytes, selected, dependencies, execution,
                          private_selftest_admission());
}

} // namespace kamerton::kokkos::runner::detail
