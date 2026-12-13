#include "device_reset.hpp"

#include <utility>
#include <variant>

#include "../reset/reset_internal.hpp"
#include "device_step_internal.hpp"

namespace kamerton::hip::optimizer::detail {
namespace {

constexpr port::ProgramScalars reset_scalars{};

void require_reset_receipt(const port::ProgramReceipt &receipt) {
  if (receipt.status != 0U) {
    throw OptimizerError(OptimizerErrorCode::nonfinite_value,
                         "device reset material or moment is nonfinite");
  }
}

[[nodiscard]] port::ProgramReceipt
reset_products(const DeviceOptimizerState &state,
               const port::DeviceView &selected_cohorts,
               port::OptimizerDevicePort &port) {
  const auto shape = state.first_beta_product.shape();
  auto receipt = port.execute_optimizer_program({
      .program = port::ProgramIdentity::reset_cohort_products,
      .inputs =
          {
              state.first_beta_product,
              state.second_beta_product,
              selected_cohorts,
          },
      .scalars = reset_scalars,
      .outputs = {shape, shape},
  });
  require_reset_receipt(receipt);
  return receipt;
}

[[nodiscard]] port::ProgramReceipt reset_binary32(
    const port::DeviceView &parameter, const port::DeviceView &material,
    const DeviceBinary32Moments &moments, const port::DeviceView &selected,
    port::OptimizerDevicePort &port) {
  const auto shape = parameter.shape();
  auto receipt = port.execute_optimizer_program({
      .program = port::ProgramIdentity::reset_binary32_moment_parameter,
      .inputs =
          {
              parameter,
              material,
              moments.first_moment,
              moments.second_moment,
              selected,
          },
      .scalars = reset_scalars,
      .outputs = {shape, shape, shape},
  });
  require_reset_receipt(receipt);
  return receipt;
}

[[nodiscard]] port::ProgramReceipt
reset_q8(const port::DeviceView &parameter, const port::DeviceView &material,
         const DeviceQ8Moments &moments, const port::DeviceView &selected,
         const DeviceQ8Codebooks &codebooks, port::OptimizerDevicePort &port) {
  auto receipt = port.execute_optimizer_program({
      .program = port::ProgramIdentity::reset_hybrid_q8_parameter,
      .inputs =
          {
              parameter,
              material,
              moments.first_moment_code,
              moments.first_moment_scale,
              moments.second_moment_code,
              moments.second_moment_scale,
              selected,
              codebooks.signed_first_moment,
              codebooks.unsigned_second_moment,
          },
      .scalars = reset_scalars,
      .outputs =
          {
              parameter.shape(),
              moments.first_moment_code.shape(),
              moments.first_moment_scale.shape(),
              moments.second_moment_code.shape(),
              moments.second_moment_scale.shape(),
          },
  });
  require_reset_receipt(receipt);
  return receipt;
}

} // namespace

CompletedResetTransition apply_reset_transition_on_device(
    const configuration::AdmittedConfiguration &configuration,
    const engine::ParameterRegistry &parameters, const OptimizerState &state,
    std::span<const AuthenticatedResetSlice> slices,
    device_port::OptimizerDevicePort &port) {
  const auto resident =
      admit_state_on_device(configuration, parameters, state, port);
  const auto material = build_reset_material_plan(
      configuration.model_configuration(), parameters, slices);
  const auto products = reset_products(
      resident, upload_unsigned8(port, material.selected_cohorts), port);
  std::vector<port::DeviceView> next_parameters;
  std::vector<DeviceMomentViews> next_moments;
  for (std::size_t index = 0U; index < parameters.entries().size(); ++index) {
    const auto parameter =
        upload_binary32(port, parameters.entries()[index].tensor().values());
    const auto replacement =
        upload_binary32(port, material.replacement_values[index]);
    const auto selected =
        upload_unsigned8(port, material.changed_elements[index]);
    if (const auto *moments =
            std::get_if<DeviceBinary32Moments>(&resident.moments[index])) {
      auto receipt =
          reset_binary32(parameter, replacement, *moments, selected, port);
      append_parameter_receipt(next_parameters, next_moments,
                               std::move(receipt), StepMomentLayout::binary32);
    } else {
      if (!resident.codebooks.has_value()) {
        throw OptimizerError(OptimizerErrorCode::invalid_state,
                             "q8 reset requires authenticated codebooks");
      }
      auto receipt =
          reset_q8(parameter, replacement,
                   std::get<DeviceQ8Moments>(resident.moments[index]), selected,
                   *resident.codebooks, port);
      append_parameter_receipt(next_parameters, next_moments,
                               std::move(receipt), StepMomentLayout::q8);
    }
  }
  const DeviceOptimizerStepCandidate candidate{
      .parameters = std::move(next_parameters),
      .state =
          {
              .optimizer_variant = resident.optimizer_variant,
              .moments = std::move(next_moments),
              .first_beta_product = products.outputs[0U],
              .second_beta_product = products.outputs[1U],
              .codebooks = resident.codebooks,
              .update_count = resident.update_count,
          },
  };
  auto published = publish_transition(configuration, parameters, candidate,
                                      std::nullopt, port);
  return {
      .parameter_registry = std::move(published.parameter_registry),
      .optimizer_state = std::move(published.optimizer_state),
  };
}

} // namespace kamerton::hip::optimizer::detail
