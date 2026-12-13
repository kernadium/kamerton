#include "kamerton/kokkos/optimizer/state.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "kamerton/contracts/element_data_type.hpp"
#include "kamerton/contracts/tensor_view_descriptor.hpp"
#include "kamerton/kokkos/configuration/parameter_shape_plan.hpp"
#include "optimizer_internal.hpp"

namespace kamerton::kokkos::optimizer {
namespace {

[[nodiscard]] std::vector<OptimizerParameterState> create_parameter_states(
    const configuration::OptimizerConfiguration &optimizer_configuration,
    const engine::ParameterRegistry &parameter_registry) {
  std::vector<OptimizerParameterState> parameter_states;
  parameter_states.reserve(parameter_registry.entries().size());
  for (const engine::ParameterRegistryEntry &parameter :
       parameter_registry.entries()) {
    if (detail::q8_eligible(optimizer_configuration.optimizer_variant(),
                            parameter.descriptor())) {
      const auto block_count = detail::q8_block_count(parameter.shape());
      const ::kamerton::configuration::TensorShape scale_shape(
          std::array<std::uint64_t, 1U>{block_count});
      const auto q8 = [&](OptimizerMomentKind kind) {
        const std::uint32_t zero_code =
            kind == OptimizerMomentKind::first ? 127U : 0U;
        OptimizerTensorView code = detail::materialize_fresh_uniform_view({
            .device_anchor = &parameter,
            .shape = parameter.shape(),
            .element_data_type = contracts::ElementDataType::unsigned8,
            .fill_storage_bits = zero_code,
            .allocation_label = kind == OptimizerMomentKind::first
                                    ? "hybrid_q8.first_moment.code"
                                    : "hybrid_q8.second_moment.code",
        });
        OptimizerTensorView scale = detail::materialize_fresh_uniform_view({
            .device_anchor = &parameter,
            .shape = scale_shape,
            .element_data_type = contracts::ElementDataType::binary32,
            .fill_storage_bits = 0U,
            .allocation_label = kind == OptimizerMomentKind::first
                                    ? "hybrid_q8.first_moment.scale"
                                    : "hybrid_q8.second_moment.scale",
        });
        return detail::OptimizerStateBuilder::q8(
            std::move(code), std::move(scale), parameter.shape());
      };
      parameter_states.push_back(detail::OptimizerStateBuilder::parameter(
          parameter.canonical_name(), parameter.shape(),
          q8(OptimizerMomentKind::first), q8(OptimizerMomentKind::second)));
    } else {
      OptimizerTensorView first = detail::materialize_fresh_uniform_view({
          .device_anchor = &parameter,
          .shape = parameter.shape(),
          .element_data_type = contracts::ElementDataType::binary32,
          .fill_storage_bits = 0U,
          .allocation_label = "adamw32.first_moment",
      });
      OptimizerTensorView second = detail::materialize_fresh_uniform_view({
          .device_anchor = &parameter,
          .shape = parameter.shape(),
          .element_data_type = contracts::ElementDataType::binary32,
          .fill_storage_bits = 0U,
          .allocation_label = "adamw32.second_moment",
      });
      parameter_states.push_back(detail::OptimizerStateBuilder::parameter(
          parameter.canonical_name(), parameter.shape(), std::move(first),
          std::move(second)));
    }
  }

  return parameter_states;
}

} // namespace

std::string_view identifier(OptimizerErrorCode code) {
  static constexpr std::array<std::string_view, 14U> names{
      "invalid_state",
      "inventory_mismatch",
      "parameter_generation_mismatch",
      "update_count_overflow",
      "nonfinite_value",
      "unsupported_variant",
      "invalid_freeze_selection",
      "allocation_failed",
      "extent_unrepresentable",
      "runtime_failure",
      "artifact_mismatch",
      "tensorpack_refused",
      "invalid_configuration",
      "invalid_reset_request",
  };
  static_assert(std::to_underlying(OptimizerErrorCode::allocation_failed) ==
                7U);
  static_assert(std::to_underlying(OptimizerErrorCode::artifact_mismatch) ==
                10U);
  return ::kamerton::configuration::enum_name<
      OptimizerErrorCode::invalid_reset_request>(
      code, names, "optimizer error code is outside the registry");
}

OptimizerError::OptimizerError(OptimizerErrorCode code,
                               std::string_view message)
    : std::runtime_error(std::string(message)), code_(code) {
  static_cast<void>(identifier(code));
}

OptimizerTensorView::OptimizerTensorView(
    std::shared_ptr<const detail::OptimizerDeviceStorage> storage,
    contracts::TensorViewDescriptor descriptor)
    : storage_(std::move(storage)), descriptor_(descriptor) {
  if (!storage_ ||
      (descriptor_.element_data_type() !=
           contracts::ElementDataType::binary32 &&
       descriptor_.element_data_type() !=
           contracts::ElementDataType::unsigned8) ||
      descriptor_.view_class() !=
          contracts::TensorViewClass::contiguous_zero_offset_row_major) {
    throw OptimizerError(
        OptimizerErrorCode::invalid_state,
        "optimizer state requires owned contiguous fp32 or uint8 storage");
  }
}

Q8MomentStorage::Q8MomentStorage(OptimizerTensorView moment_code,
                                 OptimizerTensorView moment_scale,
                                 ::kamerton::configuration::TensorShape shape)
    : moment_code_(std::move(moment_code)),
      moment_scale_(std::move(moment_scale)), shape_(shape) {
  const std::uint64_t expected_blocks = detail::q8_block_count(shape_);
  if (moment_code_.descriptor().element_data_type() !=
          contracts::ElementDataType::unsigned8 ||
      moment_code_.descriptor().shape() != shape_ ||
      moment_scale_.descriptor().element_data_type() !=
          contracts::ElementDataType::binary32 ||
      moment_scale_.descriptor().shape().rank() != 1U ||
      moment_scale_.descriptor().shape().dimension(0U) != expected_blocks) {
    throw OptimizerError(OptimizerErrorCode::invalid_state,
                         "q8 moment extent or dtype differs from its shape");
  }
}

OptimizerParameterState::OptimizerParameterState(
    std::string canonical_name, ::kamerton::configuration::TensorShape shape,
    OptimizerMomentStorage first_moment, OptimizerMomentStorage second_moment)
    : canonical_name_(std::move(canonical_name)), shape_(shape),
      first_moment_storage_(std::move(first_moment)),
      second_moment_storage_(std::move(second_moment)) {
  if (first_moment_storage_.index() != second_moment_storage_.index()) {
    throw OptimizerError(OptimizerErrorCode::invalid_state,
                         "optimizer moment representations differ");
  }
  if (const auto *first =
          std::get_if<OptimizerTensorView>(&first_moment_storage_)) {
    const auto &second = std::get<OptimizerTensorView>(second_moment_storage_);
    if (first->descriptor().element_data_type() !=
            contracts::ElementDataType::binary32 ||
        second.descriptor().element_data_type() !=
            contracts::ElementDataType::binary32 ||
        first->descriptor().shape() != shape_ ||
        second.descriptor().shape() != shape_) {
      throw OptimizerError(OptimizerErrorCode::invalid_state,
                           "fp32 optimizer moment differs from its shape");
    }
  } else {
    const auto &q8_first = std::get<Q8MomentStorage>(first_moment_storage_);
    const auto &q8_second = std::get<Q8MomentStorage>(second_moment_storage_);
    if (q8_first.shape() != shape_ || q8_second.shape() != shape_) {
      throw OptimizerError(OptimizerErrorCode::invalid_state,
                           "q8 optimizer moment differs from its shape");
    }
  }
}

const OptimizerTensorView &OptimizerParameterState::first_moment() const & {
  const auto *view = std::get_if<OptimizerTensorView>(&first_moment_storage_);
  if (view == nullptr) {
    throw OptimizerError(OptimizerErrorCode::invalid_state,
                         "first_moment uses blockwise q8 storage");
  }
  return *view;
}

const OptimizerTensorView &OptimizerParameterState::second_moment() const & {
  const auto *view = std::get_if<OptimizerTensorView>(&second_moment_storage_);
  if (view == nullptr) {
    throw OptimizerError(OptimizerErrorCode::invalid_state,
                         "second_moment uses blockwise q8 storage");
  }
  return *view;
}

UpdateCohortAgeState::UpdateCohortAgeState(
    OptimizerTensorView first_beta_product,
    OptimizerTensorView second_beta_product, std::uint64_t update_count)
    : first_beta_product_(std::move(first_beta_product)),
      second_beta_product_(std::move(second_beta_product)),
      update_count_(update_count) {
  if (first_beta_product_.descriptor().shape().rank() != 1U ||
      second_beta_product_.descriptor().shape() !=
          first_beta_product_.descriptor().shape()) {
    throw OptimizerError(OptimizerErrorCode::invalid_state,
                         "optimizer cohort product extents differ");
  }
}

OptimizerState::OptimizerState(
    configuration::OptimizerVariant optimizer_variant,
    std::vector<OptimizerParameterState> parameter_states,
    UpdateCohortAgeState cohort_ages,
    engine::ParameterGenerationIdentity parameter_generation_identity)
    : optimizer_variant_(optimizer_variant),
      parameter_states_(std::move(parameter_states)),
      cohort_ages_(std::move(cohort_ages)),
      parameter_generation_identity_(std::move(parameter_generation_identity)),
      state_identity_(contracts::training::OptimizerStateIdentity::fresh()) {}

OptimizerParameterState detail::OptimizerStateBuilder::parameter(
    std::string canonical_name, ::kamerton::configuration::TensorShape shape,
    OptimizerMomentStorage first_moment, OptimizerMomentStorage second_moment) {
  return OptimizerParameterState(std::move(canonical_name), shape,
                                 std::move(first_moment),
                                 std::move(second_moment));
}

Q8MomentStorage detail::OptimizerStateBuilder::q8(
    OptimizerTensorView moment_code, OptimizerTensorView moment_scale,
    ::kamerton::configuration::TensorShape shape) {
  return Q8MomentStorage(std::move(moment_code), std::move(moment_scale),
                         shape);
}

UpdateCohortAgeState
detail::OptimizerStateBuilder::ages(OptimizerTensorView first_beta_product,
                                    OptimizerTensorView second_beta_product,
                                    std::uint64_t update_count) {
  return UpdateCohortAgeState(std::move(first_beta_product),
                              std::move(second_beta_product), update_count);
}

OptimizerState detail::OptimizerStateBuilder::state(
    configuration::OptimizerVariant optimizer_variant,
    std::vector<OptimizerParameterState> parameter_states,
    UpdateCohortAgeState cohort_ages,
    engine::ParameterGenerationIdentity parameter_generation_identity) {
  return OptimizerState(optimizer_variant, std::move(parameter_states),
                        std::move(cohort_ages),
                        std::move(parameter_generation_identity));
}

OptimizerState
detail::OptimizerStateBuilder::retain_source(const OptimizerState &source) {
  std::vector<OptimizerParameterState> parameters;
  parameters.reserve(source.parameter_states().size());
  for (const auto &parameter : source.parameter_states()) {
    parameters.push_back(OptimizerStateBuilder::parameter(
        parameter.canonical_name(), parameter.shape(),
        parameter.first_moment_storage(), parameter.second_moment_storage()));
  }
  const auto &ages = source.cohort_ages();
  return state(source.optimizer_variant(), std::move(parameters),
               OptimizerStateBuilder::ages(ages.first_beta_product(),
                                           ages.second_beta_product(),
                                           ages.update_count()),
               engine::ParameterGenerationIdentity(
                   source.parameter_generation_identity().value()));
}

OptimizerState create_state(
    const configuration::ModelConfiguration &model_configuration,
    const configuration::OptimizerConfiguration &optimizer_configuration,
    const engine::ParameterRegistry &parameter_registry) {
  return detail::optimizer_runtime_boundary(
      {
          .allocation_failed = "AdamW32 state creation allocation failed",
          .extent_unrepresentable = "AdamW32 state extent is unrepresentable",
      },
      [&] {
        detail::require_supported_variant(optimizer_configuration);
        detail::validate_parameter_registry(model_configuration,
                                            parameter_registry);
        detail::validate_finite_parameter_views(parameter_registry.entries());

        auto parameter_states = create_parameter_states(optimizer_configuration,
                                                        parameter_registry);

        const std::uint64_t native_cohort_count =
            detail::cohort_count(model_configuration);
        const ::kamerton::configuration::TensorShape cohort_shape(
            std::array<std::uint64_t, 1U>{native_cohort_count});
        const engine::ParameterRegistryEntry &anchor =
            parameter_registry.entries().front();
        OptimizerTensorView first_products =
            detail::materialize_fresh_uniform_view({
                .device_anchor = &anchor,
                .shape = cohort_shape,
                .element_data_type = contracts::ElementDataType::binary32,
                .fill_storage_bits = 0x3f80'0000U,
                .allocation_label = "adamw32.first_beta_product",
            });
        OptimizerTensorView second_products =
            detail::materialize_fresh_uniform_view({
                .device_anchor = &anchor,
                .shape = cohort_shape,
                .element_data_type = contracts::ElementDataType::binary32,
                .fill_storage_bits = 0x3f80'0000U,
                .allocation_label = "adamw32.second_beta_product",
            });

        return detail::OptimizerStateBuilder::state(
            optimizer_configuration.optimizer_variant(),
            std::move(parameter_states),
            detail::OptimizerStateBuilder::ages(std::move(first_products),
                                                std::move(second_products), 0U),
            engine::ParameterGenerationIdentity(
                parameter_registry.generation_identity().value()));
      });
}

} // namespace kamerton::kokkos::optimizer
