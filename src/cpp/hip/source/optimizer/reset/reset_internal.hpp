#pragma once

#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "../device/device_port.hpp"
#include "kamerton/hip/optimizer/reset.hpp"

namespace kamerton::hip::optimizer::detail {

using AuthenticatedResetSlice =
    ::kamerton::contracts::optimizer_reset::AuthenticatedSlice;

struct ResetEventAuthorities final {
  std::string action_identity_sha256;
  std::string initialization_event_identity_sha256;
  std::optional<std::string> policy_identity_sha256;
  std::string parameter_seed;
  configuration::OptimizerVariant optimizer_variant;
  engine::ParameterGenerationIdentity pre_parameter_generation;
  engine::ParameterGenerationIdentity post_parameter_generation;
  std::string pre_generation_ledger_sha256;
  std::string post_generation_ledger_sha256;
};

struct BuiltResetEvent final {
  OptimizerResetEvent event;
  std::vector<std::byte> payload;
  std::string sha256;
};

struct CompletedResetTransition final {
  engine::ParameterRegistry parameter_registry;
  OptimizerState optimizer_state;
};

/** Authenticated replacement material and exact element/cohort selections,
 * shared by host and resident reset transitions. */
struct ResetMaterialPlan final {
  std::vector<std::vector<float>> replacement_values;
  std::vector<std::vector<std::uint8_t>> changed_elements;
  std::vector<std::uint8_t> selected_cohorts;
};

[[nodiscard]] ResetMaterialPlan
build_reset_material_plan(const configuration::ModelConfiguration &model,
                          const engine::ParameterRegistry &parameters,
                          std::span<const AuthenticatedResetSlice> slices);

class OptimizerResetAccess final {
public:
  [[nodiscard]] static OptimizerResetEventSlice
  event_slice(OptimizerResetSelection selection,
              std::string up_projection_row_sha256,
              std::string gate_projection_row_sha256,
              std::string down_projection_column_sha256);
  [[nodiscard]] static OptimizerResetEvent
  event(ResetEventAuthorities authorities,
        std::vector<OptimizerResetEventSlice> selected_slices);
  [[nodiscard]] static OptimizerResetCandidate
  candidate(engine::ParameterRegistry parameter_registry,
            OptimizerStateAndLedger state_and_ledger,
            std::vector<std::byte> generation_ledger_payload,
            std::string generation_ledger_sha256, OptimizerResetEvent event,
            std::vector<std::byte> event_payload, std::string event_sha256);
};

[[nodiscard]] std::vector<AuthenticatedResetSlice> authenticate_reset_material(
    const configuration::ModelConfiguration &model_configuration,
    const OptimizerResetMaterialRequest &request,
    const OptimizerResetMaterialResult &result);
void validate_reset_material_request(
    const configuration::ModelConfiguration &model_configuration,
    const OptimizerResetMaterialRequest &request);

[[nodiscard]] BuiltResetEvent
build_reset_event(ResetEventAuthorities authorities,
                  std::span<const AuthenticatedResetSlice> slices,
                  std::span<const std::string> up_projection_names,
                  std::span<const std::string> gate_projection_names,
                  std::span<const std::string> down_projection_names);

[[nodiscard]] CompletedResetTransition apply_reset_transition(
    const configuration::AdmittedConfiguration &configuration,
    const engine::ParameterRegistry &parameters, const OptimizerState &state,
    std::span<const AuthenticatedResetSlice> slices);

[[nodiscard]] CompletedResetTransition apply_reset_transition_on_device(
    const configuration::AdmittedConfiguration &configuration,
    const engine::ParameterRegistry &parameters, const OptimizerState &state,
    std::span<const AuthenticatedResetSlice> slices,
    device_port::OptimizerDevicePort &port);

[[nodiscard]] std::vector<std::byte>
encode_reset_event(const OptimizerResetEvent &event);

} // namespace kamerton::hip::optimizer::detail
