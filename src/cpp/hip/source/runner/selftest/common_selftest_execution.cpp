#include "common_selftest_execution.hpp"

#include "private_selftest.hpp"

#include <algorithm>

#include "../runner_internal.hpp"
#include "kamerton/hip/engine/engine.hpp"
#include "kamerton/hip/engine/state.hpp"
#include "kamerton/hip/runner/runner_error.hpp"

namespace kamerton::hip::runner::detail {
namespace protocol = ::kamerton::contracts::protocol;
namespace wire = protocol::detail;

void require_private_selftest_execution(const wire::JsonValue &execution) {
  static_cast<void>(wire::parse_requested_execution(execution));
  const auto bytes = wire::canonicalize_protocol_json(execution);
  if (!std::ranges::any_of(declared_execution_routes(), [&](const auto &route) {
        return wire::canonicalize_protocol_json(route) == bytes;
      })) {
    throw RunnerError(RunnerErrorCode::invalid_execution,
                      "private selftest execution is not this engine's route");
  }
}

std::vector<std::byte> execute_common_selftest(
    std::span<const std::byte> fixture_bytes,
    const protocol::ArtifactReference &selected,
    std::span<const ::kamerton::artifacts::ArtifactPayload> dependencies,
    const wire::JsonValue &execution) {
  return ::kamerton::runner::execute_engine_common_selftest<
      engine::InitializedEngine, engine::EngineStateDump, engine::initialize,
      engine::dump_state>(fixture_bytes, selected, dependencies, execution,
                          private_selftest_admission());
}

} // namespace kamerton::hip::runner::detail
