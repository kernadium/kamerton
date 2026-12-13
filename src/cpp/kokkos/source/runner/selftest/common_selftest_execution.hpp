#pragma once

#include "kamerton/artifacts/selftest_catalog.hpp"
#include "kamerton/contracts/protocol/common_selftest_input.hpp"
#include "kamerton/kokkos/configuration/configuration.hpp"
#include "kamerton/runner/selftest_execution.hpp"

namespace kamerton::kokkos::runner::detail {

using ::kamerton::runner::admit_selftest_configuration;

void require_private_selftest_execution(
    const ::kamerton::contracts::protocol::detail::JsonValue &execution);

/** Full private declaration bytes over exactly this engine's inactive source
 * proposals. No route admission, capability publication or public verdict. */
[[nodiscard]] std::vector<std::byte> private_declared_selftest_roster(
    std::span<const std::byte> inventory_bytes,
    const ::kamerton::contracts::protocol::ArtifactReference &selected);

/** Private build-resource authentication only; never a public roster claim. */
[[nodiscard]] std::string private_authenticated_selftest_roster_sha256(
    const ::kamerton::artifacts::SelftestRosterInputs &inputs);
[[nodiscard]] std::string private_build_selftest_roster_sha256();

[[nodiscard]] ::kamerton::runner::CommonSelftestExecutor
    execute_common_selftest;

} // namespace kamerton::kokkos::runner::detail
