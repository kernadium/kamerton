#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "../../../test/tensor_layout_test_support.hpp"
#include "../../source/backend/hip_device/hip_device_executor.hpp"
#include "doctest/doctest.h"
#include "hip_device_test_support.hpp"
#include "kamerton/configuration/tensor_shape.hpp"
#include "kamerton/contracts/tensor_view_descriptor.hpp"
#include "kamerton/dtypes/tensor.hpp"

namespace kamerton::hip::backend::test_support {

template <typename Element>
[[nodiscard]] dtypes::TensorView<Element>
strided_rank_eight(const std::array<Element, 4U> &storage) {
  return view(storage,
              std::array<std::uint64_t, 8U>{1U, 1U, 1U, 1U, 1U, 1U, 1U, 2U},
              std::array<std::uint64_t, 8U>{4U, 4U, 4U, 4U, 4U, 4U, 4U, 2U}, 1U,
              std::array<std::uint8_t, 8U>{0U, 1U, 2U, 3U, 4U, 5U, 6U, 7U},
              contracts::NormalizedLayoutTransform::identity(8U));
}

inline void require_finite_and_repeats(std::span<const float> first,
                                       std::span<const float> second,
                                       std::string_view role) {
  for (const float value : first) {
    if (!std::isfinite(value)) {
      throw std::runtime_error(std::string(role) +
                               " produced a nonfinite value");
    }
  }
  require_bitwise_repeat(first, second, role);
}

/** Materializes a zero-offset row-major contiguous copy of one logical tensor
 * view so strided-view device tests can check bitwise parity against the
 * equivalent contiguous-layout device execution. */
template <typename Element>
[[nodiscard]] inline dtypes::OwnedTensor<Element>
materialize_contiguous(const dtypes::TensorView<Element> &view) {
  const auto &shape = view.descriptor().shape();
  const auto count = static_cast<std::size_t>(shape.checked_element_count());
  std::vector<Element> values(count);
  dtypes::for_each_logical_index(
      shape, count,
      [&](std::size_t index, std::span<const std::uint64_t> coordinates) {
        values[index] = view.value_at(coordinates);
      });
  return {std::move(values), shape};
}

template <typename Operation>
[[nodiscard]] inline auto execute_twice(Operation &&operation) {
  return std::pair{operation(), operation()};
}

template <typename ForwardResult, typename BackwardResult>
struct RepeatedForwardBackward final {
  ForwardResult first_forward;
  ForwardResult second_forward;
  BackwardResult first_backward;
  BackwardResult second_backward;
};

template <typename Request, typename Gradient, typename ForwardMethod,
          typename BackwardMethod>
[[nodiscard]] inline auto execute_repeated_forward_backward(
    const Request &request, const Gradient &upstream_gradient,
    ForwardMethod forward_method, BackwardMethod backward_method) {
  const auto execution = bf16_device_execution();
  auto [first_forward, second_forward] = execute_twice([&] {
    return std::invoke(forward_method, device_executor(), request, execution);
  });
  auto first_backward =
      std::invoke(backward_method, device_executor(), first_forward,
                  upstream_gradient, execution);
  auto second_backward =
      std::invoke(backward_method, device_executor(), second_forward,
                  upstream_gradient, execution);
  using ForwardResult = std::decay_t<decltype(first_forward)>;
  using BackwardResult = std::decay_t<decltype(first_backward)>;
  return RepeatedForwardBackward<ForwardResult, BackwardResult>{
      std::move(first_forward),
      std::move(second_forward),
      std::move(first_backward),
      std::move(second_backward),
  };
}

template <typename ForwardStep, typename BackwardStep>
inline void require_overflow_consumes_cache(ForwardStep &&forward_step,
                                            BackwardStep &&backward_step) {
  const auto execution = bf16_device_execution();
  auto forward = forward_step(device_executor(), execution);
  require_nonfinite_error([&] {
    static_cast<void>(backward_step(device_executor(), forward, execution));
  });
  require_backend_error(
      [&] {
        static_cast<void>(backward_step(device_executor(), forward, execution));
      },
      DeviceBackendErrorCode::stale_or_missing_activation_cache);
}

} // namespace kamerton::hip::backend::test_support
