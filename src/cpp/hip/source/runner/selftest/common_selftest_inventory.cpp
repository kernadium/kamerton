#include "../runner_internal.hpp"

#include "kamerton/contracts/protocol/selftest_inventory.hpp"

namespace kamerton::hip::runner::detail {
namespace representation = ::kamerton::contracts::protocol::detail;

JsonValue::Array declared_common_selftest_rows(
    std::span<const std::byte> bytes,
    const ::kamerton::contracts::protocol::ArtifactReference &inventory) try {
  return representation::declared_common_selftest_rows(bytes, inventory);
} catch (const representation::SelftestInventoryError &error) {
  // Selected build-resource failure remains native artifact classification.
  throw RunnerError(RunnerErrorCode::invalid_artifact, error.what());
}

std::vector<std::byte> declared_selftest_roster(
    std::span<const std::byte> bytes,
    const ::kamerton::contracts::protocol::ArtifactReference &inventory) try {
  return representation::expand_selftest_inventory(bytes, inventory,
                                                   declared_execution_routes());
} catch (const representation::SelftestInventoryError &error) {
  throw RunnerError(RunnerErrorCode::invalid_artifact, error.what());
} catch (const ::kamerton::contracts::protocol::ProtocolError &error) {
  throw RunnerError(protocol_error_code(error.code()), error.what());
}

} // namespace kamerton::hip::runner::detail
