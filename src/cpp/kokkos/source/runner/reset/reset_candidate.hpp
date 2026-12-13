#pragma once

#include "kamerton/kokkos/runner/training.hpp"

namespace kamerton::kokkos::runner::detail {

[[nodiscard]] optimizer::OptimizerResetCandidate prepare_reset_candidate(
    const configuration::AdmittedConfiguration &configuration,
    const engine::InitializedEngine &owner,
    const optimizer::OptimizerState &state,
    const optimizer::NeuronResetLedgerState &ledger,
    const optimizer::OptimizerResetRequest &request);

} // namespace kamerton::kokkos::runner::detail
