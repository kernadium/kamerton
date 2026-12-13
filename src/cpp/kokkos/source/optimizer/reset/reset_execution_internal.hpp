#pragma once

#include "../optimizer_internal.hpp"
#include "kamerton/kokkos/optimizer/reset.hpp"

#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace kamerton::kokkos::optimizer::inline reset_execution_internal {

struct ProjectionIndices final {
  std::size_t up;
  std::size_t gate;
  std::size_t down;
};

struct AuthenticatedSlice final {
  OptimizerResetSelection selection;
  ProjectionIndices indices;
  std::string up_name;
  std::string gate_name;
  std::string down_name;
  std::vector<float> up;
  std::vector<float> gate;
  std::vector<float> down;
};

struct PreparedResetMaterial final {
  std::string source_generation;
  contracts::training::OptimizerStateIdentity source_state_identity;
  std::string source_ledger_sha256;
  NeuronResetLedgerState next_ledger;
  std::vector<AuthenticatedSlice> slices;
};

[[nodiscard]] std::vector<AuthenticatedSlice>
authenticate_material(const configuration::ModelConfiguration &model,
                      const engine::ParameterRegistry &parameters,
                      const OptimizerResetMaterialRequest &expected,
                      const OptimizerResetMaterialResult &result);
[[nodiscard]] reset_contract::LedgerAdvance
advance_ledger(const configuration::ModelConfiguration &model,
               const NeuronResetLedgerState &current,
               std::span<const OptimizerResetCoordinate> coordinates);
[[nodiscard]] OptimizerResetMaterialRequest material_request(
    const configuration::AdmittedConfiguration &configuration,
    const configuration::AuthenticatedInitializationInput &initialization,
    const engine::ParameterRegistry &parameters,
    const NeuronResetLedgerState &ledger,
    std::vector<OptimizerResetSelection> selections);
[[nodiscard]] std::string derive_generation(
    const configuration::AdmittedConfiguration &configuration,
    const engine::ParameterRegistry &parameters, const OptimizerState &state,
    std::string_view pre_ledger_sha256, std::string_view post_ledger_sha256,
    const OptimizerResetRequest &request,
    std::span<const AuthenticatedSlice> slices);
[[nodiscard]] reset_contract::Event build_event(
    const configuration::AuthenticatedInitializationInput &initialization,
    const OptimizerState &state, const NeuronResetLedgerState &prior,
    const NeuronResetLedgerState &next, const OptimizerResetRequest &request,
    std::string_view pre_generation, std::string_view post_generation,
    std::span<const AuthenticatedSlice> slices);
[[nodiscard]] OptimizerResetCandidate publish_reset_candidate(
    const configuration::AdmittedConfiguration &configuration,
    const configuration::AuthenticatedInitializationInput &initialization,
    const engine::ParameterRegistry &parameters, const OptimizerState &state,
    const NeuronResetLedgerState &ledger, const OptimizerResetRequest &request,
    PreparedResetMaterial material, detail::ResetProgramReceipt program);

} // namespace kamerton::kokkos::optimizer::inline reset_execution_internal
