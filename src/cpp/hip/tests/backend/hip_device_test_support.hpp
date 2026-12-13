#pragma once

#include "doctest/doctest.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <functional>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "../../../test/tensor_layout_test_support.hpp"
#include "../../../test/test_expect_support.hpp"
#include "../../source/backend/hip_device/hip_device_executor.hpp"
#include "../kernels/kernel_test_support.hpp"
#include "kamerton/dtypes/finite_validation.hpp"
#include "kamerton/hip/kernels/kernel_contract.hpp"

namespace kamerton::hip::backend::test_support {

[[nodiscard]] inline HipDeviceExecutor &device_executor() {
  static HipDeviceExecutor value;
  return value;
}

[[nodiscard]] inline configuration::ExecutionConfiguration
device_execution(std::string provider_id,
                 configuration::NumericDataType data_type =
                     configuration::NumericDataType::fp32,
                 std::string target_id = "gpu",
                 std::string device_id = "gfx1151",
                 std::string materialization_permission = "forbid") {
  const std::string dtype = std::string(configuration::identifier(data_type));
  const std::string configuration_id =
      "cpp_hip_rocm_" + device_id + "_" + dtype;
  return configuration::ExecutionConfiguration(
      configuration::ExecutionTarget{
          .engine_id = "cpp_hip",
          .backend_id = "rocm_hip",
          .provider_id = std::move(provider_id),
          .configuration_id = configuration_id,
          .target_id = std::move(target_id),
          .device_id = std::move(device_id),
      },
      configuration::ExecutionDataTypes{
          .master = configuration::NumericDataType::fp32,
          .compute = data_type,
          .accumulation = configuration::NumericDataType::fp32,
          .storage = data_type,
      },
      std::move(materialization_permission));
}

[[nodiscard]] inline configuration::ExecutionConfiguration
bf16_device_execution() {
  return device_execution("hipblaslt", configuration::NumericDataType::bf16);
}

using kamerton::test::nonlogical_nan;
using kamerton::test::nonlogical_nan_bits;
using kernel_tests::contiguous;
using kernel_tests::view;

struct NamedExecutionCase final {
  std::string_view label;
  configuration::ExecutionConfiguration execution;
};

[[nodiscard]] inline std::array<NamedExecutionCase, 4U>
unsupported_bf16_executions() {
  return {{
      {"fp32_route",
       device_execution("hipblaslt", configuration::NumericDataType::fp32)},
      {"provider", device_execution("unknown_provider_a",
                                    configuration::NumericDataType::bf16)},
      {"target",
       device_execution("hipblaslt", configuration::NumericDataType::bf16,
                        "cpu", "gfx1151")},
      {"materialization",
       device_execution("hipblaslt", configuration::NumericDataType::bf16,
                        "gpu", "gfx1151", "allow")},
  }};
}

[[nodiscard]] inline configuration::ExecutionConfiguration
wrong_gpu_device_execution() {
  return device_execution("hipblaslt", configuration::NumericDataType::bf16,
                          "gpu", "gfx9999");
}

template <typename Element>
[[nodiscard]] dtypes::TensorView<Element>
offset_scalar(const std::array<Element, 2U> &storage) {
  return view(storage, std::array<std::uint64_t, 0U>{},
              std::array<std::uint64_t, 0U>{}, 1U,
              std::array<std::uint8_t, 0U>{},
              contracts::NormalizedLayoutTransform::identity(0U));
}

namespace detail {

template <typename Element> [[nodiscard]] inline Element default_sentinel() {
  if constexpr (std::is_same_v<Element, float>) {
    return nonlogical_nan();
  } else {
    return static_cast<Element>(99U);
  }
}

template <typename Element>
inline void require_sentinel_at(std::span<const Element> storage,
                                std::size_t index, Element sentinel) {
  if constexpr (std::is_same_v<Element, float>) {
    CHECK(std::bit_cast<std::uint32_t>(storage[index]) == nonlogical_nan_bits);
  } else {
    CHECK(storage[index] == sentinel);
  }
}

template <typename Element>
inline void require_layout_sentinels(std::span<const Element> offset,
                                     std::span<const Element> strided,
                                     Element sentinel, std::string_view role) {
  CAPTURE(role);
  require_sentinel_at(offset, 0U, sentinel);
  for (std::size_t index = 1U; index < strided.size(); index += 2U) {
    CAPTURE(index);
    require_sentinel_at(strided, index, sentinel);
  }
}

template <typename Element> class HostLayoutBase {
public:
  HostLayoutBase(std::span<const Element> logical_values, Element sentinel)
      : sentinel_(sentinel),
        contiguous_(logical_values.begin(), logical_values.end()),
        offset_(
            kamerton::test::offset_storage_values(logical_values, sentinel)),
        strided_(
            kamerton::test::strided_storage_values(logical_values, sentinel)) {}

  HostLayoutBase(const HostLayoutBase &) = delete;
  HostLayoutBase &operator=(const HostLayoutBase &) = delete;

  void require_unchanged_sentinels(std::string_view role) const {
    require_layout_sentinels<Element>(offset_, strided_, sentinel_, role);
  }

protected:
  Element sentinel_;
  std::vector<Element> contiguous_;
  std::vector<Element> offset_;
  std::vector<Element> strided_;
};

} // namespace detail

/** Four positive-stride matrix layouts constructed from one logical span. */
template <typename Element = float>
class HostMatrixLayouts final : public detail::HostLayoutBase<Element> {
public:
  HostMatrixLayouts(std::span<const Element> logical_values, std::uint64_t rows,
                    std::uint64_t columns,
                    Element sentinel = detail::default_sentinel<Element>())
      : detail::HostLayoutBase<Element>(logical_values, sentinel), rows_(rows),
        columns_(columns), transposed_(kamerton::test::transposed_matrix_values(
                               logical_values, rows, columns)) {}

  HostMatrixLayouts(std::initializer_list<Element> logical_values,
                    std::uint64_t rows, std::uint64_t columns,
                    Element sentinel = detail::default_sentinel<Element>())
      : HostMatrixLayouts(std::span<const Element>{logical_values}, rows,
                          columns, sentinel) {}

  [[nodiscard]] dtypes::TensorView<Element>
  view(contracts::TensorViewClass layout_class) const & {
    const auto &storage = kamerton::test::select_layout_storage(
        layout_class, this->contiguous_, &transposed_, this->offset_,
        this->strided_, false, "Unsupported matrix layout class");
    return dtypes::TensorView<Element>::admit(
        storage,
        kamerton::test::matrix_layout_descriptor(
            rows_, columns_, static_cast<std::uint64_t>(storage.size()),
            contracts::StorageIdentity::for_owner(storage),
            dtypes::detail::tensor_element_data_type<Element>(), layout_class));
  }
  dtypes::TensorView<Element>
      view(contracts::TensorViewClass) const && = delete;

private:
  std::uint64_t rows_;
  std::uint64_t columns_;
  std::vector<Element> transposed_;
};

/** Three realizable positive-stride rank-1 layouts from one logical span. */
template <typename Element = float>
class HostVectorLayouts final : public detail::HostLayoutBase<Element> {
public:
  HostVectorLayouts(std::span<const Element> logical_values,
                    Element sentinel = detail::default_sentinel<Element>())
      : detail::HostLayoutBase<Element>(logical_values, sentinel),
        length_(static_cast<std::uint64_t>(logical_values.size())) {}

  [[nodiscard]] dtypes::TensorView<Element>
  view(contracts::TensorViewClass layout_class) const & {
    const auto &storage = kamerton::test::select_layout_storage(
        layout_class, this->contiguous_,
        static_cast<const std::vector<Element> *>(nullptr), this->offset_,
        this->strided_, true, "Unsupported vector layout class");
    return dtypes::TensorView<Element>::admit(
        storage,
        kamerton::test::vector_layout_descriptor(
            length_, static_cast<std::uint64_t>(storage.size()),
            contracts::StorageIdentity::for_owner(storage),
            dtypes::detail::tensor_element_data_type<Element>(), layout_class));
  }
  dtypes::TensorView<Element>
      view(contracts::TensorViewClass) const && = delete;

private:
  std::uint64_t length_;
};

inline void require_route_policy(const DeviceRouteEvidence &route,
                                 bool check_architecture = true) {
  CHECK(route.contraction_policy ==
        "provider_selected_matrix_contraction_project_"
        "elementwise_" KAMERTON_FP_CONTRACT);
  CHECK(route.nonfinite_status_route ==
        "device_uint32_atomic_or_persistent_nonfinite_status");
  if (check_architecture) {
    CHECK(route.runtime_architecture.starts_with("gfx1151"));
  }
  CHECK(route.layout_materialization_count == 0U);
}

inline void require_route_evidence(const DeviceRouteEvidence &route,
                                   std::string_view numeric_route,
                                   std::string_view reduction_route) {
  CHECK(route.numeric_route == numeric_route);
  CHECK(route.reduction_route == reduction_route);
  require_route_policy(route);
}

inline void require_route(const DeviceRouteEvidence &route,
                          std::string_view numeric_route,
                          std::string_view reduction_route) {
  CHECK(route.backend_id == "rocm_hip");
  CHECK(route.provider_id == "hipblaslt");
  require_route_evidence(route, numeric_route, reduction_route);
}

inline void require_bitwise_repeat(std::span<const float> first,
                                   std::span<const float> second,
                                   std::string_view role) {
  if (first.size() != second.size()) {
    throw std::runtime_error(std::string(role) + " repeat size differs");
  }
  for (std::size_t index = 0U; index < first.size(); ++index) {
    CAPTURE(role);
    CAPTURE(index);
    CHECK(std::bit_cast<std::uint32_t>(first[index]) ==
          std::bit_cast<std::uint32_t>(second[index]));
    if (std::bit_cast<std::uint32_t>(first[index]) !=
        std::bit_cast<std::uint32_t>(second[index])) {
      throw std::runtime_error(std::string(role) +
                               " is not bitwise self-repeatable");
    }
  }
}

template <typename Operation>
void require_backend_error(Operation &&operation,
                           DeviceBackendErrorCode expected) {
  constexpr std::string_view message =
      "device backend did not return the expected error";
  ::kamerton::test::expect_error_code<DeviceBackendError>(
      std::forward<Operation>(operation), expected, message, message);
}

template <typename Operation>
void require_kernel_error(Operation &&operation,
                          kernels::KernelErrorCode expected) {
  kernel_tests::expect_kernel_error(
      std::forward<Operation>(operation), expected,
      "device route did not return the expected error");
}

template <typename Operation>
void require_nonfinite_error(Operation &&operation) {
  kernel_tests::expect_nonfinite(std::forward<Operation>(operation),
                                 "device route admitted a nonfinite value");
}

template <typename... Operations>
inline void require_each_kernel_error(kernels::KernelErrorCode expected,
                                      Operations &&...operations) {
  (require_kernel_error(std::forward<Operations>(operations), expected), ...);
}

template <typename... Operations>
inline void require_each_nonfinite_error(Operations &&...operations) {
  (require_nonfinite_error(std::forward<Operations>(operations)), ...);
}

template <typename Execute>
inline void require_unsupported_bf16_refusals(Execute &&execute) {
  const auto cases = unsupported_bf16_executions();
  for (const auto &entry : cases) {
    CAPTURE(entry.label);
    require_backend_error(
        [&] { static_cast<void>(execute(entry.execution)); },
        DeviceBackendErrorCode::unsupported_execution_configuration);
  }
  CHECK(cases.size() == 4U);
}

template <typename RankOperation, typename... DimensionOperations>
inline void require_rank_then_dimension_refusals(
    RankOperation &&rank_operation,
    DimensionOperations &&...dimension_operations) {
  require_kernel_error(std::forward<RankOperation>(rank_operation),
                       kernels::KernelErrorCode::rank_mismatch);
  require_each_kernel_error(
      kernels::KernelErrorCode::dimension_mismatch,
      std::forward<DimensionOperations>(dimension_operations)...);
}

[[nodiscard]] inline DeviceResidualBlockParameters
uniform_residual_block(const dtypes::TensorView<float> &normalization_scale,
                       const dtypes::TensorView<float> &weight) {
  return {.normalization_scale = normalization_scale,
          .up_projection_weight = weight,
          .gate_projection_weight = weight,
          .down_projection_weight = weight};
}

template <typename Request, typename ForwardOperation,
          typename BackwardOperation>
inline auto require_backward_preflight_preserves_cache(
    const Request &request, const dtypes::TensorView<float> &valid_gradient,
    ForwardOperation &&forward_operation,
    BackwardOperation &&backward_operation,
    const dtypes::TensorView<float> &wrong_shape_gradient,
    kernels::KernelErrorCode shape_error,
    const dtypes::TensorView<float> &nonfinite_gradient,
    bool verify_consumed_after_retry = false) {
  const auto execution = bf16_device_execution();
  HipDeviceExecutor owner;
  HipDeviceExecutor foreign;
  auto forward = std::invoke(forward_operation, owner, request, execution);
  require_backend_error(
      [&] {
        static_cast<void>(std::invoke(backward_operation, owner, forward,
                                      valid_gradient,
                                      wrong_gpu_device_execution()));
      },
      DeviceBackendErrorCode::unsupported_execution_configuration);
  require_backend_error(
      [&] {
        static_cast<void>(std::invoke(backward_operation, foreign, forward,
                                      valid_gradient, execution));
      },
      DeviceBackendErrorCode::stale_or_missing_activation_cache);
  require_kernel_error(
      [&] {
        static_cast<void>(std::invoke(backward_operation, owner, forward,
                                      wrong_shape_gradient, execution));
      },
      shape_error);
  require_nonfinite_error([&] {
    static_cast<void>(std::invoke(backward_operation, owner, forward,
                                  nonfinite_gradient, execution));
  });
  auto result = std::invoke(backward_operation, owner, forward, valid_gradient,
                            execution);
  if (verify_consumed_after_retry) {
    require_backend_error(
        [&] {
          static_cast<void>(std::invoke(backward_operation, owner, forward,
                                        valid_gradient, execution));
        },
        DeviceBackendErrorCode::stale_or_missing_activation_cache);
  }
  return result;
}

class OverflowScalarBlockFixture final {
public:
  using View = dtypes::TensorView<float>;

  OverflowScalarBlockFixture() = default;
  OverflowScalarBlockFixture(const OverflowScalarBlockFixture &) = delete;
  OverflowScalarBlockFixture &
  operator=(const OverflowScalarBlockFixture &) = delete;
  OverflowScalarBlockFixture(OverflowScalarBlockFixture &&) = delete;
  OverflowScalarBlockFixture &operator=(OverflowScalarBlockFixture &&) = delete;

  template <std::size_t Rank>
  [[nodiscard]] static View
  unit_view(const std::array<float, 1U> &storage,
            const std::array<std::uint64_t, Rank> &dimensions) {
    return contiguous(storage, dimensions);
  }
  [[nodiscard]] View zero_matrix() const & {
    return unit_view(values_[0U], std::array<std::uint64_t, 2U>{1U, 1U});
  }
  View zero_matrix() const && = delete;
  [[nodiscard]] View zero_vector() const & {
    return unit_view(values_[0U], std::array<std::uint64_t, 1U>{1U});
  }
  View zero_vector() const && = delete;
  [[nodiscard]] View one_matrix() const & {
    return unit_view(values_[1U], std::array<std::uint64_t, 2U>{1U, 1U});
  }
  View one_matrix() const && = delete;
  [[nodiscard]] View one_scale() const & {
    return unit_view(values_[1U], std::array<std::uint64_t, 1U>{1U});
  }
  View one_scale() const && = delete;
  [[nodiscard]] View two_weight() const & {
    return unit_view(values_[2U], std::array<std::uint64_t, 2U>{1U, 1U});
  }
  View two_weight() const && = delete;
  [[nodiscard]] View maximum_gradient() const & {
    return unit_view(values_[3U], std::array<std::uint64_t, 2U>{1U, 1U});
  }
  View maximum_gradient() const && = delete;

private:
  // Largest finite BF16 value (0x7F7F0000): finite on upload, overflows on * 2.
  std::array<std::array<float, 1U>, 4U> values_{
      {{{0.0F}}, {{1.0F}}, {{2.0F}}, {{std::bit_cast<float>(0x7F7F'0000U)}}}};
};

} // namespace kamerton::hip::backend::test_support
