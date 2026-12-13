#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "kamerton/configuration/initialization.hpp"
#include "kamerton/determinism/strict_scalar_math.hpp"
#include "kamerton/kokkos/backend/device_compute_element.hpp"
#include "kamerton/kokkos/configuration/configuration.hpp"
#include "kamerton/kokkos/configuration/parameter_shape_plan.hpp"
#include "kamerton/kokkos/engine/error.hpp"

namespace kamerton::kokkos::engine::detail {

/** Translates standard allocation and container-extent failures consistently.
 */
template <typename Operation>
decltype(auto) engine_allocation_boundary(std::string_view context_prefix,
                                          Operation operation) {
  try {
    return operation();
  } catch (const std::bad_alloc &) {
    throw EngineError(EngineErrorCode::allocation_failed,
                      std::string(context_prefix) + " allocation failed");
  } catch (const std::length_error &) {
    throw EngineError(EngineErrorCode::extent_unrepresentable,
                      std::string(context_prefix) +
                          " extent is unrepresentable");
  }
}

template <typename Authority>
inline void
require_no_outstanding_authority(const std::shared_ptr<Authority> &authority) {
  if (authority) {
    throw EngineError(EngineErrorCode::outstanding_activation_cache,
                      "one graph activation cache is already outstanding");
  }
}

template <typename Authority, typename BuildState>
[[nodiscard]] std::shared_ptr<Authority>
install_forward_authority(std::shared_ptr<Authority> &target_authority,
                          configuration::NumericDataType compute_type,
                          BuildState build_state) {
  auto state = compute_type == configuration::NumericDataType::bf16
                   ? build_state(std::type_identity<backend::DeviceBFloat16>{})
                   : build_state(std::type_identity<float>{});
  auto authority = std::make_shared<Authority>(std::move(state));
  target_authority = authority;
  return authority;
}

[[nodiscard]] inline std::size_t checked_native_extent(std::uint64_t extent,
                                                       std::string_view role) {
  return ::kamerton::configuration::checked_native_extent(
      extent, role, [](const std::string &message) {
        return EngineError(EngineErrorCode::extent_unrepresentable, message);
      });
}

[[gnu::noinline]] inline float multiply_binary32(float left, float right) {
  return left * right;
}

[[nodiscard]] inline float parameter_scale_for(
    const configuration::ModelConfiguration &model_configuration,
    configuration::GraphParameterRole role) {
  return ::kamerton::configuration::matrix_parameter_scale<
      EngineError, EngineErrorCode::parameter_plan_mismatch>(
      model_configuration, role, determinism::inverse_square_root,
      determinism::multiply_positive_normal);
}

struct ScaledNormalSamplingSpec final {
  std::uint64_t extent = 0U;
  std::string_view extent_role;
  float scale = 0.0F;
  std::string_view nonfinite_message;
};

template <typename Sampler>
[[nodiscard]] std::vector<float>
sample_scaled_normal_values(const ScaledNormalSamplingSpec &spec,
                            Sampler sampler) {
  std::vector<float> values;
  values.reserve(checked_native_extent(spec.extent, spec.extent_role));
  for (std::uint64_t element_index = 0U; element_index < spec.extent;
       ++element_index) {
    const float value = multiply_binary32(sampler(element_index), spec.scale);
    if (!std::isfinite(value)) {
      throw EngineError(EngineErrorCode::nonfinite_parameter,
                        spec.nonfinite_message);
    }
    values.push_back(value);
  }
  return values;
}

} // namespace kamerton::kokkos::engine::detail
