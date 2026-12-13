#include "../optimizer_internal.hpp"

#include <cmath>
#include <cstddef>
#include <span>
#include <string_view>
#include <variant>
#include <vector>

#include "kamerton/optimizer/representation/optimizer_layout.hpp"

namespace kamerton::hip::optimizer::detail {
namespace {

[[nodiscard]] std::vector<float>
validate_fp32_moment(OptimizerMomentKind kind,
                     const dtypes::OwnedTensor<float> &moment,
                     const configuration::TensorShape &shape) {
  if (moment.shape() != shape) {
    throw OptimizerError(OptimizerErrorCode::invalid_state,
                         "fp32 moment shape differs from its parameter");
  }
  std::vector<float> snapshot(moment.values().begin(), moment.values().end());
  for (const float value : snapshot) {
    require_finite(value, "fp32 optimizer moment");
    if (kind == OptimizerMomentKind::second && value < 0.0F) {
      throw OptimizerError(OptimizerErrorCode::invalid_state,
                           "second_moment contains a negative value");
    }
  }
  return snapshot;
}

[[nodiscard]] std::vector<float>
validate_moment(OptimizerMomentKind kind, const OptimizerMomentStorage &moment,
                const configuration::ParameterShapeDescriptor &descriptor,
                bool expected_q8) {
  if (expected_q8) {
    if (!std::holds_alternative<Q8MomentStorage>(moment)) {
      throw OptimizerError(OptimizerErrorCode::invalid_state,
                           "eligible hybrid moment is not q8");
    }
    const auto &q8 = std::get<Q8MomentStorage>(moment);
    if (q8.shape() != descriptor.shape()) {
      throw OptimizerError(OptimizerErrorCode::invalid_state,
                           "q8 moment shape differs from its parameter");
    }
    return decode_q8(kind, q8);
  }
  if (!std::holds_alternative<dtypes::OwnedTensor<float>>(moment)) {
    throw OptimizerError(OptimizerErrorCode::invalid_state,
                         "ineligible optimizer moment is not fp32");
  }
  return validate_fp32_moment(
      kind, std::get<dtypes::OwnedTensor<float>>(moment), descriptor.shape());
}

void validate_products(std::span<const float> products,
                       std::size_t expected_count, std::string_view role) {
  if (products.size() != expected_count) {
    throw OptimizerError(OptimizerErrorCode::invalid_state,
                         "cohort product count differs from OPT-AGE-001");
  }
  for (const float value : products) {
    require_finite(value, role);
    if (value < 0.0F || value > 1.0F ||
        (value == 0.0F && std::signbit(value))) {
      throw OptimizerError(OptimizerErrorCode::invalid_state,
                           "cohort product is outside canonical [0,1]");
    }
  }
}

} // namespace

void validate_registry(
    const configuration::ModelConfiguration &model_configuration,
    const engine::ParameterRegistry &parameter_registry) {
  configuration::require_parameter_registry_inventory<
      engine::ParameterRegistry, OptimizerError,
      OptimizerErrorCode::inventory_mismatch>(
      configuration::plan_parameter_shapes(model_configuration),
      parameter_registry,
      {
          .count_mismatch = "parameter count differs from GRAPH-001",
          .descriptor_mismatch = "parameter descriptor differs from GRAPH-001",
      });
  for (const auto &entry : parameter_registry.entries()) {
    for (const float value : entry.tensor().values()) {
      require_finite(value, "optimizer parameter");
    }
  }
}

std::vector<LogicalParameterMoments> validate_state(
    const configuration::ModelConfiguration &model_configuration,
    const configuration::OptimizerConfiguration &optimizer_configuration,
    const engine::ParameterRegistry &parameter_registry,
    const OptimizerState &optimizer_state) {
  validate_registry(model_configuration, parameter_registry);
  if (optimizer_state.optimizer_variant() !=
      optimizer_configuration.optimizer_variant()) {
    throw OptimizerError(OptimizerErrorCode::invalid_state,
                         "optimizer variant differs from configuration");
  }
  std::vector<LogicalParameterMoments> logical;
  logical.reserve(parameter_registry.entries().size());
  ::kamerton::optimizer::representation::for_each_aligned_parameter_slot<
      OptimizerError, OptimizerErrorCode::parameter_generation_mismatch,
      OptimizerErrorCode::inventory_mismatch>(
      parameter_registry, optimizer_state.parameter_generation_identity(),
      optimizer_state.parameter_states(),
      {
          .generation_mismatch =
              "optimizer state belongs to another parameter generation",
          .count_mismatch = "optimizer parameter-state count changed",
      },
      [&](const auto &parameter, const auto &state) {
        if (state.canonical_name() != parameter.canonical_name()) {
          throw OptimizerError(OptimizerErrorCode::inventory_mismatch,
                               "optimizer parameter-state order changed");
        }
        const bool expected_q8 = q8_eligible(
            optimizer_state.optimizer_variant(), parameter.descriptor());
        logical.push_back(LogicalParameterMoments{
            .first_moment = validate_moment(
                OptimizerMomentKind::first, state.first_moment(),
                parameter.descriptor(), expected_q8),
            .second_moment = validate_moment(
                OptimizerMomentKind::second, state.second_moment(),
                parameter.descriptor(), expected_q8),
        });
      });
  const std::size_t expected_cohorts = cohort_count(model_configuration);
  validate_products(optimizer_state.cohort_ages().first_beta_product(),
                    expected_cohorts, "first_beta_product");
  validate_products(optimizer_state.cohort_ages().second_beta_product(),
                    expected_cohorts, "second_beta_product");
  return logical;
}

const configuration::OptimizerConfiguration &
require_optimizer(const configuration::AdmittedConfiguration &configuration) {
  const auto &optimizer = configuration.optimizer_configuration();
  if (!optimizer.has_value()) {
    throw OptimizerError(
        OptimizerErrorCode::invalid_state,
        "optimizer operation requires optimizer_configuration");
  }
  return *optimizer;
}

void require_compatible_configuration(
    const configuration::AdmittedConfiguration &configuration,
    const configuration::OptimizerStateCompatibility &recorded) {
  const auto live = configuration::optimizer_state_compatibility(configuration);
  const auto difference = recorded.first_difference(live);
  if (difference.has_value()) {
    throw OptimizerError(OptimizerErrorCode::incompatible_configuration,
                         "optimizer_state_compatibility." +
                             std::string(*difference) + " differs");
  }
}

void validate_compatibility(
    const configuration::AdmittedConfiguration &configuration,
    const OptimizerState &state) {
  if (!lowercase_sha256(state.configuration_sha256()) ||
      state.compatibility().optimizer_variant() != state.optimizer_variant()) {
    throw OptimizerError(OptimizerErrorCode::invalid_state,
                         "optimizer state provenance or variant changed");
  }
  require_compatible_configuration(configuration, state.compatibility());
}

} // namespace kamerton::hip::optimizer::detail
