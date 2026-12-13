#pragma once

#include <string>

#include "kamerton/configuration/configuration.hpp"
#include "kamerton/contracts/protocol/request.hpp"
#include "kamerton/runner/protocol_command.hpp"

namespace kamerton::hip::runner {

// The C++ family runner owns the protocol-command table.
using ::kamerton::runner::ProtocolCommand;

class DispatchSelection final {
public:
  DispatchSelection(ProtocolCommand route,
                    configuration::ExecutionConfiguration execution);

  [[nodiscard]] ProtocolCommand route() const noexcept { return route_; }
  [[nodiscard]] const configuration::ExecutionConfiguration &
  execution() const noexcept {
    return execution_;
  }
  [[nodiscard]] std::string route_id() const;

private:
  ProtocolCommand route_;
  configuration::ExecutionConfiguration execution_;
};

/** Semantically admits one parsed request and selects its exact route. */
[[nodiscard]] DispatchSelection
dispatch(const ::kamerton::contracts::protocol::RunnerRequest &request);

} // namespace kamerton::hip::runner
