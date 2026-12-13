#pragma once

#include "doctest/doctest.h"

#include <Kokkos_Core.hpp>

#include <array>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <string_view>

#include "kokkos_device_core_test_support.hpp"

namespace kamerton::kokkos::backend::test_support {

template <typename BinaryOperation, typename FirstView, typename SecondView>
inline void require_binary_rank_and_dimension_refusals(
    BinaryOperation &&binary_operation,
    const std::array<FirstView, 2U> &first_views,
    const std::array<SecondView, 2U> &second_views,
    DeviceErrorCode dimension_error, std::string_view first_rank_message = {}) {
  const auto check_pair = [&](const FirstView &left, const SecondView &right,
                              DeviceErrorCode expected_error,
                              std::string_view expected_message = {}) {
    require_error([&] { static_cast<void>(binary_operation(left, right)); },
                  expected_error, expected_message);
  };
  check_pair(first_views[0U], second_views[0U], DeviceErrorCode::rank_mismatch,
             first_rank_message);
  check_pair(first_views[1U], second_views[0U], DeviceErrorCode::rank_mismatch);
  check_pair(first_views[1U], second_views[1U], dimension_error);
}

template <typename TernaryOperation>
inline void require_ternary_rank_and_dimension_refusals(
    TernaryOperation &&ternary_operation,
    const std::array<std::array<DeviceTensorView, 3U>, 4U> &cases,
    std::string_view first_rank_message) {
  const auto check = [&](std::string_view case_id,
                         const std::array<DeviceTensorView, 3U> &operands,
                         DeviceErrorCode expected_error,
                         std::string_view expected_message = {}) {
    INFO(case_id);
    require_error(
        [&] {
          static_cast<void>(
              ternary_operation(operands[0U], operands[1U], operands[2U]));
        },
        expected_error, expected_message);
  };
  check("first_rank", cases[1U], DeviceErrorCode::rank_mismatch,
        first_rank_message);
  check("second_rank", {cases[0U][0U], cases[1U][1U], cases[1U][2U]},
        DeviceErrorCode::rank_mismatch);
  check("third_rank", {cases[0U][0U], cases[0U][1U], cases[1U][2U]},
        DeviceErrorCode::rank_mismatch);
  check("first_dimension", cases[2U], DeviceErrorCode::dimension_mismatch);
  check("second_dimension", cases[3U], DeviceErrorCode::dimension_mismatch);
}

template <typename TensorViewType, typename StorageFactory>
inline void
require_forged_identity_refusal(StorageFactory &&storage_factory,
                                contracts::ElementDataType data_type =
                                    contracts::ElementDataType::binary32) {
  auto authenticated = storage_factory("authenticated_identity");
  auto foreign = storage_factory("foreign_identity");
  const auto descriptor = contracts::TensorViewDescriptor::contiguous(
      ::kamerton::configuration::TensorShape(std::array<std::uint64_t, 1U>{2U}),
      static_cast<std::uint64_t>(authenticated.extent(0)),
      contracts::StorageIdentity::for_owner(authenticated), data_type);
  REQUIRE(authenticated.data() != foreign.data());
  require_error([&] { static_cast<void>(TensorViewType(foreign, descriptor)); },
                DeviceErrorCode::storage_identity_mismatch);
}

template <typename ForwardState>
[[nodiscard]] inline bool
has_available_backward_cache(const ForwardState &forward) {
  return forward.backward_cache().available();
}

struct PreservedBackwardErrorCase final {
  DeviceTensorView result_gradient;
  DeviceErrorCode expected_error;
  std::string_view expected_message{};
};

template <typename ForwardState, typename BackwardOperation,
          typename GradientView>
inline void require_backward_error_preserves_cache(
    ForwardState &forward, BackwardOperation &&backward_operation,
    const GradientView &result_gradient, DeviceErrorCode expected_error,
    std::string_view expected_message = {}) {
  require_error(
      [&] { static_cast<void>(backward_operation(forward, result_gradient)); },
      expected_error, expected_message);
  CHECK(has_available_backward_cache(forward));
}

template <typename ForwardState, typename BackwardOperation>
[[nodiscard]] inline auto retry_backward_after_preservable_errors(
    ForwardState &forward, BackwardOperation &&backward_operation,
    std::initializer_list<PreservedBackwardErrorCase> refusal_cases,
    const DeviceFloatStorage &cache_storage, float restored_value,
    const DeviceTensorView &result_gradient) {
  std::size_t case_index = 0U;
  for (const auto &entry : refusal_cases) {
    CAPTURE(case_index);
    require_backward_error_preserves_cache(
        forward, backward_operation, entry.result_gradient,
        entry.expected_error, entry.expected_message);
    ++case_index;
  }
  Kokkos::deep_copy(cache_storage, std::numeric_limits<float>::infinity());
  require_backward_error_preserves_cache(forward, backward_operation,
                                         result_gradient,
                                         DeviceErrorCode::non_finite);
  Kokkos::deep_copy(cache_storage, restored_value);
  auto corrected = backward_operation(forward, result_gradient);
  CHECK_FALSE(has_available_backward_cache(forward));
  return corrected;
}

template <typename ForwardState, typename BackwardOperation,
          typename GradientView>
inline void require_overflow_consumes_cache(
    ForwardState &forward, BackwardOperation &&backward_operation,
    const GradientView &overflow_gradient, const GradientView &retry_gradient) {
  require_error(
      [&] {
        static_cast<void>(backward_operation(forward, overflow_gradient));
      },
      DeviceErrorCode::non_finite);
  CHECK_FALSE(has_available_backward_cache(forward));
  require_error(
      [&] { static_cast<void>(backward_operation(forward, retry_gradient)); },
      DeviceErrorCode::stale_or_missing_cache);
}

} // namespace kamerton::kokkos::backend::test_support
