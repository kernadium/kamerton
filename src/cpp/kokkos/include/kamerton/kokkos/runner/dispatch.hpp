#pragma once

#include "kamerton/configuration/configuration.hpp"
#include "kamerton/contracts/protocol/request.hpp"
#include "kamerton/runner/protocol_command.hpp"

namespace kamerton::kokkos::runner {

// The C++ family runner owns the protocol-command table.
using ::kamerton::runner::ProtocolCommand;

/** Admits one proposal execution tuple and closed ordinary request shape.
 * This candidate dispatch does not register a shipping engine configuration.
 */
[[nodiscard]] ProtocolCommand
dispatch(const ::kamerton::contracts::protocol::RunnerRequest &request);

/** Joins the separately authenticated configuration to exact request routing.
 */
[[nodiscard]] ::kamerton::configuration::AdmittedConfiguration
admit_configuration(
    const ::kamerton::contracts::protocol::RunnerRequest &request);

} // namespace kamerton::kokkos::runner
