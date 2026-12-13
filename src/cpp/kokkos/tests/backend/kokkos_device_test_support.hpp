#pragma once

#include "doctest/doctest.h"

#include <array>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include "../../../test/tensor_layout_test_support.hpp"
#include "kamerton/contracts/tensor_view_descriptor.hpp"
#include "kamerton/kokkos/backend/device_tensor.hpp"
#include "kokkos_device_core_test_support.hpp"

namespace kamerton::kokkos::backend::test_support {

inline void
require_unchanged_offset_sentinel(const DeviceFloatStorage &offset_storage,
                                  std::string_view role) {
  CAPTURE(role);
  CHECK(std::bit_cast<std::uint32_t>(download(offset_storage).front()) ==
        nonlogical_nan_bits);
}

inline void
require_unchanged_all_sentinels(const DeviceFloatStorage &offset_storage,
                                const DeviceFloatStorage &strided_storage,
                                std::string_view role) {
  require_unchanged_nonlogical_sentinels(offset_storage, strided_storage, role);
  const auto strided_values = download(strided_storage);
  for (std::size_t index = 1U; index < strided_values.size(); index += 2U) {
    CAPTURE(role);
    CAPTURE(index);
    CHECK(std::bit_cast<std::uint32_t>(strided_values[index]) ==
          nonlogical_nan_bits);
  }
}

namespace detail {

class DeviceLayoutBase {
public:
  DeviceLayoutBase(std::span<const float> logical_values,
                   std::string_view label_prefix)
      : contiguous_(
            upload(logical_values, std::string(label_prefix) + "_contiguous")),
        offset_(upload(kamerton::test::offset_storage_values(logical_values,
                                                             nonlogical_nan()),
                       std::string(label_prefix) + "_offset")),
        strided_(upload(kamerton::test::strided_storage_values(
                            logical_values, nonlogical_nan()),
                        std::string(label_prefix) + "_strided")) {}

  DeviceLayoutBase(const DeviceLayoutBase &) = delete;
  DeviceLayoutBase &operator=(const DeviceLayoutBase &) = delete;
  DeviceLayoutBase(DeviceLayoutBase &&) = delete;
  DeviceLayoutBase &operator=(DeviceLayoutBase &&) = delete;

  void require_unchanged_sentinels(std::string_view role) const {
    require_unchanged_all_sentinels(offset_, strided_, role);
  }

protected:
  DeviceFloatStorage contiguous_;
  DeviceFloatStorage offset_;
  DeviceFloatStorage strided_;
};

} // namespace detail

/** Four positive-stride matrix layouts populated from one logical grid. */
class DeviceMatrixLayouts final : public detail::DeviceLayoutBase {
public:
  DeviceMatrixLayouts(std::span<const float> logical_values, std::uint64_t rows,
                      std::uint64_t columns, std::string_view label_prefix)
      : detail::DeviceLayoutBase(logical_values, label_prefix), rows_(rows),
        columns_(columns),
        transposed_(upload(kamerton::test::transposed_matrix_values(
                               logical_values, rows, columns),
                           std::string(label_prefix) + "_transposed")) {}

  DeviceMatrixLayouts(std::initializer_list<float> logical_values,
                      std::uint64_t rows, std::uint64_t columns,
                      std::string_view label_prefix)
      : DeviceMatrixLayouts(std::span<const float>{logical_values}, rows,
                            columns, label_prefix) {}

  [[nodiscard]] const DeviceFloatStorage &
  storage(contracts::TensorViewClass layout_class) const {
    return kamerton::test::select_layout_storage(
        layout_class, contiguous_, &transposed_, offset_, strided_, false,
        "Unsupported matrix layout class");
  }

  [[nodiscard]] contracts::TensorViewDescriptor
  descriptor(contracts::TensorViewClass layout_class) const {
    return matrix_layout_descriptor(storage(layout_class), rows_, columns_,
                                    layout_class);
  }

  [[nodiscard]] DeviceTensorView
  view(contracts::TensorViewClass layout_class) const & {
    return DeviceTensorView(storage(layout_class), descriptor(layout_class));
  }
  DeviceTensorView view(contracts::TensorViewClass) const && = delete;

private:
  std::uint64_t rows_;
  std::uint64_t columns_;
  DeviceFloatStorage transposed_;
};

/** Three realizable positive-stride vector layouts from one logical span. */
class DeviceVectorLayouts final : public detail::DeviceLayoutBase {
public:
  DeviceVectorLayouts(std::span<const float> logical_values,
                      std::string_view label_prefix)
      : detail::DeviceLayoutBase(logical_values, label_prefix),
        length_(static_cast<std::uint64_t>(logical_values.size())) {}

  DeviceVectorLayouts(std::initializer_list<float> logical_values,
                      std::string_view label_prefix)
      : DeviceVectorLayouts(std::span<const float>{logical_values},
                            label_prefix) {}

  [[nodiscard]] const DeviceFloatStorage &
  storage(contracts::TensorViewClass layout_class) const {
    return kamerton::test::select_layout_storage(
        layout_class, contiguous_,
        static_cast<const DeviceFloatStorage *>(nullptr), offset_, strided_,
        false, "Unsupported vector layout class");
  }

  [[nodiscard]] contracts::TensorViewDescriptor
  descriptor(contracts::TensorViewClass layout_class) const {
    return vector_layout_descriptor(storage(layout_class), length_,
                                    layout_class);
  }

  [[nodiscard]] DeviceTensorView
  view(contracts::TensorViewClass layout_class) const & {
    return DeviceTensorView(storage(layout_class), descriptor(layout_class));
  }
  DeviceTensorView view(contracts::TensorViewClass) const && = delete;

private:
  std::uint64_t length_;
};

template <typename... Operations>
inline void require_each_error(DeviceErrorCode expected,
                               Operations &&...operations) {
  (require_error(std::forward<Operations>(operations), expected), ...);
}

template <std::size_t Rank, typename Operation>
inline void require_nonfinite_binary_cases(
    Operation &&operation, std::span<const std::array<float, 2U>> cases,
    const std::array<std::uint64_t, Rank> &shape, std::string_view first_label,
    std::string_view second_label) {
  for (const auto &values : cases) {
    auto first_storage =
        upload(std::span<const float>{values}.first(1), first_label);
    auto second_storage =
        upload(std::span<const float>{values}.subspan(1), second_label);
    const DeviceTensorView first_view(
        first_storage, contiguous_descriptor(first_storage, shape));
    const DeviceTensorView second_view(
        second_storage, contiguous_descriptor(second_storage, shape));
    require_error(
        [&] { static_cast<void>(operation(first_view, second_view)); },
        DeviceErrorCode::non_finite);
    require_exact_values(download(first_storage),
                         std::span<const float>{values}.first(1));
    require_exact_values(download(second_storage),
                         std::span<const float>{values}.subspan(1));
  }
}

template <typename Operation>
inline void require_nonfinite_binary_overflow_cases(
    Operation &&operation, float overflow_right_operand,
    std::string_view first_label, std::string_view second_label) {
  const std::array<std::array<float, 2U>, 7U> cases{{
      {std::numeric_limits<float>::infinity(), 1},
      {-std::numeric_limits<float>::infinity(), 1},
      {std::numeric_limits<float>::quiet_NaN(), 1},
      {1, std::numeric_limits<float>::infinity()},
      {1, -std::numeric_limits<float>::infinity()},
      {1, std::numeric_limits<float>::quiet_NaN()},
      {std::numeric_limits<float>::max(), overflow_right_operand},
  }};
  require_nonfinite_binary_cases(std::forward<Operation>(operation), cases,
                                 std::array<std::uint64_t, 2U>{1, 1},
                                 first_label, second_label);
}

[[nodiscard]] inline const void *
storage_data_ptr(const DeviceFloatStorage &storage) noexcept {
  return storage.data();
}

template <DeviceComputeElement Element>
[[nodiscard]] inline const void *
storage_data_ptr(const BasicDeviceTensorView<Element> &view) noexcept {
  return view.storage().data();
}

template <typename... Inputs>
inline void
require_outputs_disjoint(std::initializer_list<const void *> outputs,
                         const Inputs &...inputs) {
  const std::array<const void *, sizeof...(Inputs)> source_pointers{
      storage_data_ptr(inputs)...};
  for (const void *output_data : outputs) {
    for (const void *source_data : source_pointers) {
      CHECK(output_data != source_data);
    }
  }
  std::size_t first_index = 0U;
  for (const void *first_output : outputs) {
    std::size_t second_index = 0U;
    for (const void *second_output : outputs) {
      if (second_index > first_index) {
        CHECK(first_output != second_output);
      }
      ++second_index;
    }
    ++first_index;
  }
}

template <typename Operation>
[[nodiscard]] inline auto run_twice(Operation &&operation) {
  using Result = decltype(operation());
  return std::pair<Result, Result>{operation(), operation()};
}

template <typename FirstLayouts, typename Operation>
inline void run_one_role_layouts(const FirstLayouts &first,
                                 std::string_view first_role,
                                 Operation &&operation) {
  for (const auto layout_class : kamerton::test::tensor_layout_classes()) {
    operation(first.view(layout_class), layout_class);
  }
  first.require_unchanged_sentinels(first_role);
}

template <typename FirstLayouts, typename SecondLayouts, typename Operation>
inline void
run_two_role_layouts(const FirstLayouts &first, std::string_view first_role,
                     const SecondLayouts &second, std::string_view second_role,
                     std::size_t second_role_shift, Operation &&operation) {
  for (const auto &[first_class, second_class] :
       kamerton::test::two_role_layout_cases(second_role_shift)) {
    operation(first.view(first_class), second.view(second_class), first_class,
              second_class);
  }
  first.require_unchanged_sentinels(first_role);
  second.require_unchanged_sentinels(second_role);
}

template <typename FirstLayouts, typename SecondLayouts, typename ThirdLayouts,
          typename Operation>
inline void run_three_role_layouts(
    const FirstLayouts &first, std::string_view first_role,
    const SecondLayouts &second, std::string_view second_role,
    const ThirdLayouts &third, std::string_view third_role,
    contracts::TensorViewClass final_third_role, Operation &&operation) {
  for (const auto &[first_class, second_class, third_class] :
       kamerton::test::three_role_layout_cases(final_third_role)) {
    operation(first.view(first_class), second.view(second_class),
              third.view(third_class), first_class, second_class, third_class);
  }
  first.require_unchanged_sentinels(first_role);
  second.require_unchanged_sentinels(second_role);
  third.require_unchanged_sentinels(third_role);
}

template <typename Field, typename ActualShape, typename ExpectedShape>
inline void require_repeated_shaped(const Field &first_field,
                                    const Field &second_field,
                                    std::span<const float> expected,
                                    const ActualShape &actual_shape,
                                    const ExpectedShape &expected_shape) {
  require_repeated_values(first_field, second_field, expected);
  CHECK(actual_shape == expected_shape);
}

template <typename Result>
inline constexpr bool move_only_v =
    !std::copy_constructible<Result> && std::movable<Result>;

template <typename Result, auto... OutputMembers>
inline constexpr bool encapsulated_forward_result_v =
    move_only_v<Result> && std::is_move_constructible_v<Result> &&
    std::is_move_assignable_v<Result> &&
    !std::is_copy_constructible_v<Result> &&
    !std::is_copy_assignable_v<Result> &&
    !requires(Result &lhs, Result &rhs) {
      lhs.backward_cache = std::move(rhs.backward_cache);
    } &&
    !requires(Result &lhs, Result &rhs) {
      lhs.backward_cache() = std::move(rhs.backward_cache());
    } && !requires(Result &lhs, Result &rhs) { lhs.route = rhs.route; } &&
    !requires(Result &lhs, Result &rhs) { lhs.route() = rhs.route(); } &&
    !requires(Result &lhs, Result &rhs) { lhs.outputs() = rhs.outputs(); } &&
    !requires(Result &lhs, Result &rhs) {
      lhs.outputs() = std::move(rhs.outputs());
    } &&
    !requires(Result &lhs, Result &rhs) { lhs.silu_gate = rhs.silu_gate; } &&
    !requires(Result &lhs, Result &rhs) {
      lhs.gated_activation = rhs.gated_activation;
    } && !requires(Result &lhs, Result &rhs) { lhs.loss = rhs.loss; } &&
    !requires(Result &lhs, Result &rhs) {
      lhs.softmax_probability = rhs.softmax_probability;
    } && (!requires(Result &lhs, Result &rhs) {
      lhs.outputs().*OutputMembers = rhs.outputs().*OutputMembers;
    } && ...) &&
    !std::is_move_constructible_v<std::remove_cvref_t<
        decltype(std::declval<const Result &>().backward_cache())>> &&
    !std::is_move_assignable_v<std::remove_cvref_t<
        decltype(std::declval<const Result &>().backward_cache())>>;

template <typename Operation, typename Check>
inline void verify_move_only_repeated(Operation &&operation, Check &&check) {
  using Result = decltype(operation());
  static_assert(move_only_v<Result>);
  auto [first, second] = run_twice(std::forward<Operation>(operation));
  check(first, second);
}

[[nodiscard]] inline UploadedView<DeviceBFloat16>
uploaded_bf16_matrix(std::initializer_list<std::uint16_t> values,
                     std::uint64_t rows, std::uint64_t columns,
                     std::string_view label) {
  return uploaded_matrix(std::span<const std::uint16_t>{values}, rows, columns,
                         label);
}

inline void
require_tensor_bits(const DeviceFloatStorage &device_values,
                    std::initializer_list<std::uint32_t> expected_bits) {
  const auto observed = download(device_values);
  REQUIRE(observed.size() == expected_bits.size());
  std::size_t index = 0U;
  for (const std::uint32_t expected : expected_bits) {
    CHECK(std::bit_cast<std::uint32_t>(observed[index++]) == expected);
  }
}

inline void require_two_exact_caches(bool available,
                                     const DeviceTensorView &first_cache,
                                     const DeviceTensorView &first_expected,
                                     const DeviceTensorView &second_cache,
                                     const DeviceTensorView &second_expected) {
  CHECK(available);
  require_exact_cache(first_cache, first_expected);
  require_exact_cache(second_cache, second_expected);
}

template <typename ForwardState, typename RetryOperation>
inline void require_backward_cache_consumed(const ForwardState &first_forward,
                                            const ForwardState &second_forward,
                                            RetryOperation &&retry_operation) {
  CHECK_FALSE(first_forward.backward_cache().available());
  CHECK_FALSE(second_forward.backward_cache().available());
  require_error(std::forward<RetryOperation>(retry_operation),
                DeviceErrorCode::stale_or_missing_cache);
}

[[nodiscard]] constexpr std::array<std::array<contracts::TensorViewClass, 2U>,
                                   4U>
matrix_vector_layout_cases() noexcept {
  return {{
      {contracts::TensorViewClass::contiguous_zero_offset_row_major,
       contracts::TensorViewClass::offset_contiguous},
      {contracts::TensorViewClass::transposed_or_permuted_zero_offset,
       contracts::TensorViewClass::strided_noncontiguous},
      {contracts::TensorViewClass::offset_contiguous,
       contracts::TensorViewClass::contiguous_zero_offset_row_major},
      {contracts::TensorViewClass::strided_noncontiguous,
       contracts::TensorViewClass::contiguous_zero_offset_row_major},
  }};
}

struct DeviceLayoutRole final {
  const DeviceMatrixLayouts &layouts;
  std::string_view role;
};

struct TwoRoleLayoutExpectation final {
  std::span<const float> values;
  std::string_view numeric_route;
  std::string_view reduction_route;
};

struct TwoRoleLayoutOutcome final {
  DeviceFloatStorage first_output;
  DeviceFloatStorage second_output;
  ::kamerton::configuration::TensorShape output_shape;
  contracts::TensorViewClass first_class;
  contracts::TensorViewClass second_class;
};

template <typename ForwardOperation, typename Verify>
inline void run_repeated_two_role_layouts(
    const DeviceLayoutRole &first_role, const DeviceLayoutRole &second_role,
    ForwardOperation &&operation, const TwoRoleLayoutExpectation &expected,
    Verify &&verify) {
  run_two_role_layouts(
      first_role.layouts, first_role.role, second_role.layouts,
      second_role.role, 1U,
      [&](const auto &left, const auto &right,
          contracts::TensorViewClass expected_first_class,
          contracts::TensorViewClass expected_second_class) {
        verify_move_only_repeated(
            [&] { return operation(left, right); },
            [&](const auto &first, const auto &second) {
              const TwoRoleLayoutOutcome outcome =
                  verify(first, second, left, right);
              require_repeated_shaped(
                  outcome.first_output, outcome.second_output, expected.values,
                  outcome.output_shape, left.descriptor().shape());
              CHECK(outcome.first_class == expected_first_class);
              CHECK(outcome.second_class == expected_second_class);
              require_outputs_disjoint({outcome.first_output.data()}, left,
                                       right);
              require_route(first.route(), expected.numeric_route,
                            expected.reduction_route);
            });
      });
}

} // namespace kamerton::kokkos::backend::test_support
