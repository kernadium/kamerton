#include "device_step_internal.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <variant>

namespace kamerton::hip::optimizer {
namespace {

/** contract: OPT-STATE-001 fresh q8 codes (signed +0 and unsigned 0). */
constexpr std::uint32_t fresh_first_code = 127U;
constexpr std::uint32_t fresh_second_code = 0U;

} // namespace

inline namespace device_step_internal {

[[nodiscard]] port::DeviceView upload_binary32(port::OptimizerDevicePort &port,
                                               std::span<const float> values) {
  return port.upload_authenticated_state_view(binary32_shape(values.size()),
                                              std::as_bytes(values));
}

[[nodiscard]] port::DeviceView
upload_unsigned8(port::OptimizerDevicePort &port,
                 std::span<const std::uint8_t> values) {
  return port.upload_authenticated_state_view(unsigned8_shape(values.size()),
                                              std::as_bytes(values));
}

} // namespace device_step_internal

namespace {

[[nodiscard]] port::DeviceView
upload_moment_tensor(port::OptimizerDevicePort &port,
                     const OptimizerMomentStorage &moment) {
  return upload_binary32(port,
                         std::get<dtypes::OwnedTensor<float>>(moment).values());
}

} // namespace

inline namespace device_step_internal {

[[nodiscard]] DeviceMomentViews
upload_moments(port::OptimizerDevicePort &port,
               const OptimizerParameterState &state) {
  if (std::holds_alternative<Q8MomentStorage>(state.first_moment())) {
    const auto &first = std::get<Q8MomentStorage>(state.first_moment());
    const auto &second = std::get<Q8MomentStorage>(state.second_moment());
    return DeviceQ8Moments{
        .first_moment_code = upload_unsigned8(port, first.moment_code()),
        .first_moment_scale = upload_binary32(port, first.moment_scale()),
        .second_moment_code = upload_unsigned8(port, second.moment_code()),
        .second_moment_scale = upload_binary32(port, second.moment_scale()),
    };
  }
  return DeviceBinary32Moments{
      .first_moment = upload_moment_tensor(port, state.first_moment()),
      .second_moment = upload_moment_tensor(port, state.second_moment()),
  };
}

[[nodiscard]] DeviceMomentViews fresh_moments(port::OptimizerDevicePort &port,
                                              const ParameterPlan &plan) {
  if (plan.q8) {
    const std::uint64_t scales = detail::q8_block_count(plan.element_count);
    return DeviceQ8Moments{
        .first_moment_code = port.materialize_fresh_uniform_view(
            unsigned8_shape(plan.element_count), fresh_first_code),
        .first_moment_scale =
            port.materialize_fresh_uniform_view(binary32_shape(scales), 0U),
        .second_moment_code = port.materialize_fresh_uniform_view(
            unsigned8_shape(plan.element_count), fresh_second_code),
        .second_moment_scale =
            port.materialize_fresh_uniform_view(binary32_shape(scales), 0U),
    };
  }
  return DeviceBinary32Moments{
      .first_moment = port.materialize_fresh_uniform_view(
          binary32_shape(plan.element_count), 0U),
      .second_moment = port.materialize_fresh_uniform_view(
          binary32_shape(plan.element_count), 0U),
  };
}

void require_view(const port::DeviceView &view, const port::ViewShape &shape,
                  const char *role) {
  if (view.shape() != shape) {
    throw OptimizerError(OptimizerErrorCode::inventory_mismatch,
                         std::string(role) +
                             " device view differs from the update plan");
  }
}

void require_moments(const DeviceMomentViews &moments,
                     const ParameterPlan &plan) {
  if (plan.q8) {
    if (!std::holds_alternative<DeviceQ8Moments>(moments)) {
      throw OptimizerError(OptimizerErrorCode::invalid_state,
                           "eligible hybrid device moment is not q8");
    }
    const auto &q8 = std::get<DeviceQ8Moments>(moments);
    const auto scales =
        binary32_shape(detail::q8_block_count(plan.element_count));
    require_view(q8.first_moment_code, unsigned8_shape(plan.element_count),
                 "first_moment code");
    require_view(q8.first_moment_scale, scales, "first_moment scale");
    require_view(q8.second_moment_code, unsigned8_shape(plan.element_count),
                 "second_moment code");
    require_view(q8.second_moment_scale, scales, "second_moment scale");
    return;
  }
  if (!std::holds_alternative<DeviceBinary32Moments>(moments)) {
    throw OptimizerError(OptimizerErrorCode::invalid_state,
                         "ineligible device moment is not binary32");
  }
  const auto &binary32 = std::get<DeviceBinary32Moments>(moments);
  require_view(binary32.first_moment, binary32_shape(plan.element_count),
               "first_moment");
  require_view(binary32.second_moment, binary32_shape(plan.element_count),
               "second_moment");
}

[[nodiscard]] OptimizerParameterState
published_moments(port::OptimizerDevicePort &port,
                  const engine::ParameterRegistryEntry &parameter,
                  const DeviceMomentViews &moments) {
  if (std::holds_alternative<DeviceQ8Moments>(moments)) {
    const auto &q8 = std::get<DeviceQ8Moments>(moments);
    return detail::OptimizerStateAccess::parameter(
        parameter.canonical_name(),
        detail::OptimizerStateAccess::q8(
            download_elements<std::uint8_t>(port, q8.first_moment_code),
            download_elements<float>(port, q8.first_moment_scale),
            parameter.shape()),
        detail::OptimizerStateAccess::q8(
            download_elements<std::uint8_t>(port, q8.second_moment_code),
            download_elements<float>(port, q8.second_moment_scale),
            parameter.shape()));
  }
  const auto &binary32 = std::get<DeviceBinary32Moments>(moments);
  return detail::OptimizerStateAccess::parameter(
      parameter.canonical_name(),
      dtypes::OwnedTensor<float>(
          download_elements<float>(port, binary32.first_moment),
          parameter.shape()),
      dtypes::OwnedTensor<float>(
          download_elements<float>(port, binary32.second_moment),
          parameter.shape()));
}

} // namespace device_step_internal

} // namespace kamerton::hip::optimizer
