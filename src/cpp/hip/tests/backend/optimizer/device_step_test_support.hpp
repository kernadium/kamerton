#pragma once

#include <cstddef>
#include <span>

#include "../../../source/backend/hip_device/hip_device_executor.hpp"
#include "../../../source/optimizer/device/device_step.hpp"
#include "kamerton/hip/engine/gradient_registry.hpp"
#include "kamerton/hip/engine/parameter_registry.hpp"

namespace kamerton::hip::optimizer::device_step_test_support {

/** Upload authenticated parameter and gradient registries, apply one device
 * optimizer step through the supplied port, and publish its candidate. */
[[nodiscard]] inline OptimizerStepCandidate apply_device_optimizer_step(
    const configuration::AdmittedConfiguration &configuration,
    const OptimizerStepContentIdentities &content,
    const engine::ParameterRegistry &parameters,
    const engine::GradientRegistry &gradients, const OptimizerState &state,
    const OptimizerFreezeSelection &selection,
    device_port::OptimizerDevicePort &port) {
  DeviceParameterGradientViews views;
  views.parameters.reserve(parameters.entries().size());
  views.gradients.reserve(gradients.entries().size());
  for (std::size_t index = 0U; index < parameters.entries().size(); ++index) {
    const auto p_values = parameters.entries()[index].tensor().values();
    const auto g_values = gradients.entries()[index].tensor().values();
    views.parameters.push_back(port.upload_authenticated_state_view(
        {.element = device_port::StorageElement::binary32,
         .element_count = p_values.size()},
        std::as_bytes(p_values)));
    views.gradients.push_back(port.upload_authenticated_state_view(
        {.element = device_port::StorageElement::binary32,
         .element_count = g_values.size()},
        std::as_bytes(g_values)));
  }
  const auto resident =
      admit_state_on_device(configuration, parameters, state, port);
  const auto frozen = admit_freeze_selection_on_device(
      configuration.model_configuration(), selection, port);
  const auto candidate =
      apply_step_on_device(configuration, views, resident, frozen, port);
  return publish_device_step(configuration, content, parameters, state,
                             selection, candidate, port);
}

[[nodiscard]] inline OptimizerStepCandidate apply_device_optimizer_step(
    const configuration::AdmittedConfiguration &configuration,
    const OptimizerStepContentIdentities &content,
    const engine::ParameterRegistry &parameters,
    const engine::GradientRegistry &gradients, const OptimizerState &state,
    const OptimizerFreezeSelection &selection) {
  backend::HipDeviceExecutor executor;
  return apply_device_optimizer_step(configuration, content, parameters,
                                     gradients, state, selection,
                                     executor.optimizer_device_port());
}

} // namespace kamerton::hip::optimizer::device_step_test_support
