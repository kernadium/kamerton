#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "../optimizer_internal.hpp"
#include "device_step.hpp"
#include "kamerton/tensorpack/serialization.hpp"

// Helpers shared by device_step.cpp and device_step_moments.cpp. The download
// template is defined here; every other helper is declared here and defined
// once. The inline namespace keeps unqualified lookup inside optim unchanged.

namespace kamerton::hip::optimizer::inline device_step_internal {

namespace port = device_port;
using port::StorageElement;

/** One parameter's device update plan, derived from its GRAPH-001 role. */
struct ParameterPlan final {
  std::uint64_t element_count;
  bool q8;
  bool decays;
  port::CohortLayout cohort_layout;
};

[[nodiscard]] inline port::ViewShape
binary32_shape(std::uint64_t count) noexcept {
  return {.element = StorageElement::binary32, .element_count = count};
}

[[nodiscard]] inline port::ViewShape
unsigned8_shape(std::uint64_t count) noexcept {
  return {.element = StorageElement::unsigned8, .element_count = count};
}
[[nodiscard]] port::DeviceView upload_binary32(port::OptimizerDevicePort &port,
                                               std::span<const float> values);
[[nodiscard]] port::DeviceView
upload_unsigned8(port::OptimizerDevicePort &port,
                 std::span<const std::uint8_t> values);
[[nodiscard]] DeviceMomentViews
upload_moments(port::OptimizerDevicePort &port,
               const OptimizerParameterState &state);
[[nodiscard]] DeviceMomentViews fresh_moments(port::OptimizerDevicePort &port,
                                              const ParameterPlan &plan);
void require_view(const port::DeviceView &view, const port::ViewShape &shape,
                  const char *role);
void require_moments(const DeviceMomentViews &moments,
                     const ParameterPlan &plan);
[[nodiscard]] OptimizerParameterState
published_moments(port::OptimizerDevicePort &port,
                  const engine::ParameterRegistryEntry &parameter,
                  const DeviceMomentViews &moments);

struct PublishedTransition final {
  engine::ParameterRegistry parameter_registry;
  OptimizerState optimizer_state;
};

[[nodiscard]] PublishedTransition publish_transition(
    const configuration::AdmittedConfiguration &configuration,
    const engine::ParameterRegistry &source_parameters,
    const DeviceOptimizerStepCandidate &candidate,
    const std::optional<engine::ParameterGenerationIdentity> &next_generation,
    port::OptimizerDevicePort &port);

enum class StepMomentLayout : std::uint8_t {
  binary32,
  q8,
};

inline void append_parameter_receipt(std::vector<port::DeviceView> &parameters,
                                     std::vector<DeviceMomentViews> &moments,
                                     port::ProgramReceipt receipt,
                                     StepMomentLayout layout) {
  parameters.push_back(std::move(receipt.outputs[0U]));
  if (layout == StepMomentLayout::binary32) {
    moments.emplace_back(DeviceBinary32Moments{
        .first_moment = std::move(receipt.outputs[1U]),
        .second_moment = std::move(receipt.outputs[2U]),
    });
    return;
  }
  moments.emplace_back(DeviceQ8Moments{
      .first_moment_code = std::move(receipt.outputs[1U]),
      .first_moment_scale = std::move(receipt.outputs[2U]),
      .second_moment_code = std::move(receipt.outputs[3U]),
      .second_moment_scale = std::move(receipt.outputs[4U]),
  });
}

template <typename Element>
[[nodiscard]] std::vector<Element>
download_elements(port::OptimizerDevicePort &port,
                  const port::DeviceView &view) {
  const auto bytes = port.download_explicit_state_view(
      view, port::TransferPurpose::checkpoint_publication);
  if (bytes.size() % sizeof(Element) != 0U) {
    throw OptimizerError(OptimizerErrorCode::invalid_state,
                         "device publication extent is inconsistent");
  }
  // The adapter returns the exact native little-endian storage bytes.
  return ::kamerton::tensorpack::serialization::decode_little_endian_elements<
      Element>(bytes);
}

} // namespace kamerton::hip::optimizer::inline device_step_internal
