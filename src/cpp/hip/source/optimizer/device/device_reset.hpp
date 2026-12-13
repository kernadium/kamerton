#pragma once

#include "device_port.hpp"
#include "kamerton/hip/optimizer/reset.hpp"

namespace kamerton::hip::optimizer {

/** Internal resident reset implementation for stamped device units;
 * runner owns capability admission and atomic ordinary artifact publication. */
[[nodiscard]] OptimizerResetCandidate reset_state_on_device(
    const configuration::AdmittedConfiguration &configuration,
    const configuration::AuthenticatedInitializationRecord &initialization,
    const engine::ParameterRegistry &parameters,
    const OptimizerStateAndLedger &current,
    const OptimizerResetRequest &request,
    const OptimizerResetMaterialProvider &material_provider,
    device_port::OptimizerDevicePort &port);

} // namespace kamerton::hip::optimizer
