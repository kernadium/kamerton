#include "optimizer_internal.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include "kamerton/kokkos/configuration/parameter_shape_plan.hpp"
#include "kamerton/optimizer/representation/neuron_reset_artifact.hpp"
#include "kamerton/optimizer/representation/optimizer_layout.hpp"

namespace kamerton::kokkos::optimizer::detail {
namespace {

namespace shared_repr = ::kamerton::optimizer::representation;

template <typename Entry>
void require_matching_parameter_slot(
    const engine::ParameterRegistryEntry &parameter, const Entry &entry,
    std::string_view message) {
  if (entry.canonical_name() != parameter.canonical_name() ||
      entry.shape() != parameter.shape()) {
    throw OptimizerError(OptimizerErrorCode::inventory_mismatch, message);
  }
}

} // namespace

std::size_t native_extent(std::uint64_t extent, std::string_view role) {
  return ::kamerton::configuration::checked_native_extent(
      extent, role, [](const std::string &message) {
        return OptimizerError(OptimizerErrorCode::extent_unrepresentable,
                              message);
      });
}

std::uint64_t
cohort_count(const configuration::ModelConfiguration &model_configuration) {
  return ::kamerton::configuration::update_cohort_count(model_configuration);
}

auto cohort_layout(const configuration::ModelConfiguration &model,
                   const configuration::ParameterShapeDescriptor &descriptor)
    -> CohortLayout {
  try {
    return shared_repr::cohort_layout(model, descriptor);
  } catch (const shared_repr::ArtifactError &error) {
    throw OptimizerError(OptimizerErrorCode::inventory_mismatch, error.what());
  }
}

std::uint64_t
cohort_ordinal(const configuration::ModelConfiguration &model,
               const configuration::ParameterShapeDescriptor &descriptor,
               std::uint64_t flat_index) {
  return cohort_layout(model, descriptor).ordinal(flat_index);
}

void require_supported_variant(
    const configuration::OptimizerConfiguration &optimizer_configuration) {
  if (optimizer_configuration.optimizer_variant() !=
          configuration::OptimizerVariant::adamw32 &&
      optimizer_configuration.optimizer_variant() !=
          configuration::OptimizerVariant::hybrid_blockwise_adamw8bit) {
    throw OptimizerError(
        OptimizerErrorCode::unsupported_variant,
        "cpp_kokkos optimizer variant is outside the resident state roster");
  }
}

void validate_parameter_registry(
    const configuration::ModelConfiguration &model_configuration,
    const engine::ParameterRegistry &parameter_registry) {
  ::kamerton::configuration::require_parameter_registry_inventory<
      engine::ParameterRegistry, OptimizerError,
      OptimizerErrorCode::inventory_mismatch>(
      configuration::plan_parameter_shapes(model_configuration),
      parameter_registry,
      {
          .count_mismatch = "parameter count differs from GRAPH-001",
          .descriptor_mismatch = "parameter descriptor differs from GRAPH-001",
      });
}

void validate_state_structure(
    const configuration::ModelConfiguration &model_configuration,
    const configuration::OptimizerConfiguration &optimizer_configuration,
    const engine::ParameterRegistry &parameter_registry,
    const OptimizerState &optimizer_state) {
  require_supported_variant(optimizer_configuration);
  validate_parameter_registry(model_configuration, parameter_registry);
  if (optimizer_state.optimizer_variant() !=
      optimizer_configuration.optimizer_variant()) {
    throw OptimizerError(OptimizerErrorCode::invalid_state,
                         "optimizer state variant differs from configuration");
  }
  shared_repr::for_each_aligned_parameter_slot<
      OptimizerError, OptimizerErrorCode::parameter_generation_mismatch,
      OptimizerErrorCode::inventory_mismatch>(
      parameter_registry, optimizer_state.parameter_generation_identity(),
      optimizer_state.parameter_states(),
      {
          .generation_mismatch =
              "optimizer state generation differs from parameters",
          .count_mismatch = "optimizer state count differs from parameters",
      },
      [&](const engine::ParameterRegistryEntry &parameter,
          const OptimizerParameterState &state) {
        require_matching_parameter_slot(
            parameter, state, "optimizer state name or shape differs");
        const bool expected_q8 = q8_eligible(
            optimizer_state.optimizer_variant(), parameter.descriptor());
        if (state.uses_blockwise_q8() != expected_q8) {
          throw OptimizerError(
              OptimizerErrorCode::invalid_state,
              "optimizer moment representation differs from OPT-STATE-001");
        }
        if (expected_q8) {
          const auto &first =
              std::get<Q8MomentStorage>(state.first_moment_storage());
          const auto &second =
              std::get<Q8MomentStorage>(state.second_moment_storage());
          if (first.shape() != parameter.shape() ||
              second.shape() != parameter.shape() ||
              first.block_count() != q8_block_count(parameter.shape()) ||
              second.block_count() != q8_block_count(parameter.shape())) {
            throw OptimizerError(OptimizerErrorCode::invalid_state,
                                 "q8 moment layout differs from its parameter");
          }
        } else {
          static_cast<void>(state.first_moment());
          static_cast<void>(state.second_moment());
        }
      });
  if (optimizer_state.cohort_ages().cohort_count() !=
      cohort_count(model_configuration)) {
    throw OptimizerError(OptimizerErrorCode::invalid_state,
                         "optimizer cohort count differs from OPT-AGE-001");
  }
  static_cast<void>(optimizer_state.cohort_ages().first_beta_product());
  static_cast<void>(optimizer_state.cohort_ages().second_beta_product());
}

void validate_gradients(
    const configuration::ModelConfiguration &model_configuration,
    const engine::ParameterRegistry &parameter_registry,
    const engine::GradientRegistry &gradient_registry) {
  if (engine::detail::GradientRegistryAuthorityAccess::producer_model(
          gradient_registry) != model_configuration) {
    throw OptimizerError(
        OptimizerErrorCode::invalid_configuration,
        "gradient producer model differs from the optimizer request");
  }
  shared_repr::for_each_aligned_parameter_slot<
      OptimizerError, OptimizerErrorCode::parameter_generation_mismatch,
      OptimizerErrorCode::inventory_mismatch>(
      parameter_registry,
      gradient_registry.source_parameter_generation_identity(),
      gradient_registry.entries(),
      {
          .generation_mismatch = "gradient generation differs from parameters",
          .count_mismatch = "gradient count differs from parameters",
      },
      [](const engine::ParameterRegistryEntry &parameter,
         const engine::GradientRegistryEntry &gradient) {
        require_matching_parameter_slot(
            parameter, gradient, "gradient name, order, or shape differs");
        static_cast<void>(gradient.view());
      });
}

PublishedProgramState
publish_adamw32_program_receipt_parts(const ReceiptPublicationRequest &request,
                                      ProgramReceiptParts parts) {
  std::vector<OptimizerParameterState> candidate_states;
  candidate_states.reserve(parts.parameter_states.size());
  std::vector<engine::ParameterRegistryEntry> candidate_parameters;
  candidate_parameters.reserve(parts.parameter_states.size());
  for (std::size_t index = 0U; index < parts.parameter_states.size(); ++index) {
    Adamw32ParameterProgramReceipt &receipt = parts.parameter_states[index];
    const engine::ParameterRegistryEntry &parameter =
        request.parameters->entries()[index];
    if (receipt.parameter_index != index ||
        receipt.parameter_entry.descriptor() != parameter.descriptor()) {
      throw OptimizerError(OptimizerErrorCode::inventory_mismatch,
                           request.inventory_error_message);
    }
    static_cast<void>(receipt.parameter_entry.view());
    candidate_parameters.push_back(std::move(receipt.parameter_entry));
    candidate_states.push_back(OptimizerStateBuilder::parameter(
        parameter.canonical_name(), parameter.shape(),
        std::move(receipt.first_moment), std::move(receipt.second_moment)));
  }
  engine::ParameterRegistry candidate_registry =
      engine::detail::ParameterRegistryBuilder::registry(
          std::move(candidate_parameters),
          engine::ParameterGenerationIdentity(request.generation_id));
  OptimizerState candidate_state = OptimizerStateBuilder::state(
      request.optimizer->optimizer_variant(), std::move(candidate_states),
      OptimizerStateBuilder::ages(std::move(parts.first_beta_product),
                                  std::move(parts.second_beta_product),
                                  request.update_count),
      engine::ParameterGenerationIdentity(request.generation_id));
  validate_state_structure(*request.model, *request.optimizer,
                           candidate_registry, candidate_state);
  return {
      .registry = std::move(candidate_registry),
      .state = std::move(candidate_state),
  };
}

} // namespace kamerton::kokkos::optimizer::detail
