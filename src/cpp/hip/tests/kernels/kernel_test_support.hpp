#pragma once

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "../../../test/tensor_layout_test_support.hpp"
#include "../../../test/test_expect_support.hpp"
#include "doctest/doctest.h"
#include "kamerton/configuration/configuration.hpp"
#include "kamerton/contracts/tensor_view_descriptor.hpp"
#include "kamerton/dtypes/finite_validation.hpp"
#include "kamerton/dtypes/tensor.hpp"
#include "kamerton/hip/kernels/kernel_contract.hpp"

namespace kamerton::hip::kernel_tests {

using ::kamerton::test::expect;

/** Requires every output to own storage distinct from every other output and
 * from every listed input, as fresh results must; no outputs is a failure. */
inline void
expect_fresh_outputs(std::initializer_list<dtypes::TensorView<float>> outputs,
                     std::initializer_list<dtypes::TensorView<float>> inputs,
                     std::string_view message) {
  std::vector<contracts::StorageIdentity> identities;
  for (const auto &output : outputs) {
    identities.push_back(output.descriptor().storage_identity());
  }
  bool fresh = !identities.empty();
  for (std::size_t output = 0U; output < identities.size(); ++output) {
    for (std::size_t other = output + 1U; other < identities.size(); ++other) {
      fresh = fresh && identities[output] != identities[other];
    }
    for (const auto &input : inputs) {
      fresh =
          fresh && identities[output] != input.descriptor().storage_identity();
    }
  }
  expect(fresh, message);
}

template <typename Operation>
void expect_kernel_error(Operation &&operation, kernels::KernelErrorCode code,
                         std::string_view message) {
  ::kamerton::test::expect_error_code<kernels::KernelError>(
      std::forward<Operation>(operation), code, message, message);
}

template <typename Operation>
void expect_nonfinite(Operation &&operation, std::string_view message) {
  ::kamerton::test::expect_throws<dtypes::NonFiniteError>(
      std::forward<Operation>(operation), message);
}

template <typename Operation>
void expect_atomic_refusal(Operation &&operation,
                           std::optional<kernels::KernelErrorCode> code,
                           std::string_view message) {
  std::optional<std::decay_t<std::invoke_result_t<Operation &>>> result;
  auto invoke = [&] { result.emplace(operation()); };
  if (code.has_value()) {
    expect_kernel_error(invoke, *code, message);
  } else {
    expect_nonfinite(invoke, message);
  }
  expect(!result.has_value(), message);
}

template <typename FirstView, typename SecondView>
struct BinaryRefusalCase final {
  std::string_view case_id;
  FirstView first;
  SecondView second;
  configuration::ExecutionConfiguration execution_configuration;
  std::optional<kernels::KernelErrorCode> code;
  std::string_view message;
};

template <typename Cases, typename Operation>
void expect_atomic_refusals(const Cases &cases, Operation &&operation) {
  for (const auto &entry : cases) {
    INFO(entry.case_id);
    expect_atomic_refusal([&] { return operation(entry); }, entry.code,
                          entry.message);
  }
}

// Test-only mathematical reference profile; not an admitted executable route.
[[nodiscard]] inline configuration::ExecutionConfiguration
execution(configuration::NumericDataType compute_data_type) {
  return configuration::ExecutionConfiguration(
      configuration::ExecutionTarget{
          .engine_id = "cpp_hip",
          .backend_id = "cpu_scalar",
          .provider_id = "project_owned_scalar",
          .configuration_id =
              compute_data_type == configuration::NumericDataType::fp32
                  ? "cpp_hip_cpu_scalar_fp32"
                  : "cpp_hip_cpu_scalar_bf16",
          .target_id = "cpu",
          .device_id = "host_cpu",
      },
      configuration::ExecutionDataTypes{
          .master = configuration::NumericDataType::fp32,
          .compute = compute_data_type,
          .accumulation = configuration::NumericDataType::fp32,
          .storage = compute_data_type,
      },
      "forbid");
}

[[nodiscard]] inline configuration::ExecutionConfiguration fp32_execution() {
  return execution(configuration::NumericDataType::fp32);
}

[[nodiscard]] inline configuration::ExecutionConfiguration bf16_execution() {
  return execution(configuration::NumericDataType::bf16);
}

template <typename Element, std::size_t Extent, std::size_t Rank>
[[nodiscard]] dtypes::TensorView<Element>
contiguous(const std::array<Element, Extent> &storage,
           const std::array<std::uint64_t, Rank> &dimensions) {
  return dtypes::TensorView<Element>::contiguous(
      storage, ::kamerton::configuration::TensorShape(dimensions));
}

template <typename Element, std::size_t Extent>
[[nodiscard]] dtypes::TensorView<Element>
contiguous(const std::array<Element, Extent> &storage,
           std::initializer_list<std::uint64_t> dimensions) {
  return dtypes::TensorView<Element>::contiguous(
      storage, ::kamerton::configuration::TensorShape(
                   std::span<const std::uint64_t>(dimensions)));
}

template <typename Element, std::size_t Extent, std::size_t Rank>
[[nodiscard]] dtypes::TensorView<Element>
view(const std::array<Element, Extent> &storage,
     const std::array<std::uint64_t, Rank> &dimensions,
     const std::array<std::uint64_t, Rank> &strides, std::uint64_t offset,
     const std::array<std::uint8_t, Rank> &axis_order,
     const contracts::NormalizedLayoutTransform &transform) {
  const ::kamerton::configuration::TensorShape shape(dimensions);
  return dtypes::TensorView<Element>::admit(
      storage,
      contracts::TensorViewDescriptor(
          shape, strides, offset, storage.size(),
          contracts::StorageIdentity::for_owner(storage), axis_order, transform,
          dtypes::detail::tensor_element_data_type<Element>()));
}

template <typename Element, std::size_t Extent>
[[nodiscard]] dtypes::TensorView<Element>
transposed_matrix_view(const std::array<Element, Extent> &storage,
                       std::uint64_t rows, std::uint64_t columns) {
  return dtypes::TensorView<Element>::admit(
      storage, ::kamerton::test::transposed_matrix_descriptor(
                   rows, columns, storage.size(),
                   contracts::StorageIdentity::for_owner(storage),
                   dtypes::detail::tensor_element_data_type<Element>()));
}

template <typename Element, std::size_t Extent>
[[nodiscard]] dtypes::TensorView<Element>
offset_view(const std::array<Element, Extent> &storage,
            std::initializer_list<std::uint64_t> dimensions) {
  const std::span<const std::uint64_t> dimension_span(dimensions);
  const auto identity = contracts::StorageIdentity::for_owner(storage);
  const auto data_type = dtypes::detail::tensor_element_data_type<Element>();
  if (dimension_span.empty()) {
    return dtypes::TensorView<Element>::admit(
        storage,
        contracts::TensorViewDescriptor(
            ::kamerton::configuration::TensorShape(dimension_span), {}, 1U,
            storage.size(), identity, {},
            contracts::NormalizedLayoutTransform::identity(0U), data_type));
  }
  if (dimension_span.size() == 1U) {
    return dtypes::TensorView<Element>::admit(
        storage, ::kamerton::test::offset_vector_descriptor(
                     dimension_span[0U], storage.size(), identity, data_type));
  }
  if (dimension_span.size() == 2U) {
    return dtypes::TensorView<Element>::admit(
        storage, ::kamerton::test::offset_matrix_descriptor(
                     dimension_span[0U], dimension_span[1U], storage.size(),
                     identity, data_type));
  }
  throw std::invalid_argument("unsupported offset_view rank");
}

template <typename Element, std::size_t Extent>
[[nodiscard]] dtypes::TensorView<Element>
strided_view(const std::array<Element, Extent> &storage,
             std::initializer_list<std::uint64_t> dimensions,
             std::initializer_list<std::uint64_t> strides,
             std::initializer_list<std::uint64_t> steps) {
  const std::span<const std::uint64_t> dimension_span(dimensions);
  if (dimension_span.size() > 2U) {
    throw std::invalid_argument("unsupported strided_view rank");
  }
  const std::span<const std::uint64_t> stride_span(strides);
  const std::span<const std::uint64_t> step_span(steps);
  const std::array<std::uint8_t, 2U> canonical_axes{0U, 1U};
  const auto axes = std::span<const std::uint8_t>(canonical_axes)
                        .first(dimension_span.size());
  return dtypes::TensorView<Element>::admit(
      storage,
      contracts::TensorViewDescriptor(
          ::kamerton::configuration::TensorShape(dimension_span), stride_span,
          0U, storage.size(), contracts::StorageIdentity::for_owner(storage),
          axes, contracts::NormalizedLayoutTransform(axes, step_span),
          dtypes::detail::tensor_element_data_type<Element>()));
}

template <typename Element, std::size_t Extent>
[[nodiscard]] dtypes::TensorView<Element>
row_strided_matrix_view(const std::array<Element, Extent> &storage,
                        std::uint64_t rows, std::uint64_t columns) {
  return strided_view(storage, {rows, columns}, {columns + 1U, 1U}, {1U, 1U});
}

template <typename Element> struct MatrixViewTrio final {
  dtypes::TensorView<Element> transposed;
  dtypes::TensorView<Element> offset;
  dtypes::TensorView<Element> row_strided;
};

template <typename Element, std::size_t TransposedExtent,
          std::size_t OffsetExtent, std::size_t StridedExtent>
[[nodiscard]] MatrixViewTrio<Element> noncanonical_matrix_trio(
    const std::array<Element, TransposedExtent> &transposed_storage,
    const std::array<Element, OffsetExtent> &offset_storage,
    const std::array<Element, StridedExtent> &strided_storage,
    std::uint64_t rows, std::uint64_t columns) {
  return {
      transposed_matrix_view(transposed_storage, rows, columns),
      offset_view(offset_storage, {rows, columns}),
      row_strided_matrix_view(strided_storage, rows, columns),
  };
}

template <typename Element, std::size_t ContiguousExtent,
          std::size_t OffsetExtent, std::size_t StridedExtent,
          typename Callback>
void for_each_matrix_layout(
    const std::array<Element, ContiguousExtent> &contiguous_storage,
    const std::array<Element, ContiguousExtent> &transposed_storage,
    const std::array<Element, OffsetExtent> &offset_storage,
    const std::array<Element, StridedExtent> &strided_storage,
    std::uint64_t rows, std::uint64_t columns, Callback &&callback) {
  struct MatrixLayoutCase final {
    std::string_view case_id;
    dtypes::TensorView<Element> view;
  };
  const std::array<MatrixLayoutCase, 4U> views{{
      {"contiguous", contiguous(contiguous_storage, {rows, columns})},
      {"transposed", transposed_matrix_view(transposed_storage, rows, columns)},
      {"offset", offset_view(offset_storage, {rows, columns})},
      {"row_strided", row_strided_matrix_view(strided_storage, rows, columns)},
  }};
  for (const auto &entry : views) {
    INFO(entry.case_id);
    callback(entry.view);
  }
}

template <std::size_t Extent>
[[nodiscard]] std::array<dtypes::BFloat16, Extent>
bfloat16(std::array<std::uint16_t, Extent> bits) {
  std::array<dtypes::BFloat16, Extent> result{};
  std::transform(bits.begin(), bits.end(), result.begin(),
                 dtypes::BFloat16::from_bits);
  return result;
}

template <typename... Bits>
  requires(sizeof...(Bits) > 0U && (std::integral<Bits> && ...))
[[nodiscard]] std::array<dtypes::BFloat16, sizeof...(Bits)>
bfloat16(Bits... bits) {
  return bfloat16(std::array<std::uint16_t, sizeof...(Bits)>{
      static_cast<std::uint16_t>(bits)...});
}

template <typename Element, std::size_t Extent>
void expect_values(std::span<const Element> actual,
                   const std::array<Element, Extent> &expected,
                   std::string_view message) {
  expect(actual.size() == expected.size() &&
             std::equal(actual.begin(), actual.end(), expected.begin()),
         message);
}

template <std::size_t Extent>
void expect_bfloat16_bits(std::span<const dtypes::BFloat16> actual,
                          const std::array<std::uint16_t, Extent> &expected,
                          std::string_view message) {
  if (actual.size() != expected.size()) {
    throw std::runtime_error(std::string(message));
  }
  for (std::size_t index = 0U; index < expected.size(); ++index) {
    if (actual[index].bits() != expected[index]) {
      throw std::runtime_error(std::string(message));
    }
  }
}

struct BFloat16Scalar final {
  std::array<dtypes::BFloat16, 1U> storage;

  explicit BFloat16Scalar(std::uint16_t bits)
      : storage{dtypes::BFloat16::from_bits(bits)} {}

  [[nodiscard]] dtypes::TensorView<dtypes::BFloat16> matrix() const & {
    return contiguous(storage, {1U, 1U});
  }
  dtypes::TensorView<dtypes::BFloat16> matrix() const && = delete;

  [[nodiscard]] dtypes::TensorView<dtypes::BFloat16> vector() const & {
    return contiguous(storage, {1U});
  }
  dtypes::TensorView<dtypes::BFloat16> vector() const && = delete;
};

struct BFloat16ReductionFixture final {
  using View = dtypes::TensorView<dtypes::BFloat16>;

  std::array<dtypes::BFloat16, 3U> primary_storage{
      bfloat16(0x4014, 0xbfb7, 0xbf5c)};
  std::array<dtypes::BFloat16, 1U> weight_storage{bfloat16(0x3f80)};
  std::array<dtypes::BFloat16, 3U> gradient_storage{
      bfloat16(0xbdf7, 0xbe75, 0x3de4)};
  configuration::ExecutionConfiguration execution_configuration{
      bf16_execution()};

  [[nodiscard]] View primary() const & {
    return contiguous(primary_storage, {3, 1});
  }
  View primary() const && = delete;
  [[nodiscard]] View weight() const & {
    return contiguous(weight_storage, {1, 1});
  }
  View weight() const && = delete;
  [[nodiscard]] View scale() const & { return contiguous(weight_storage, {1}); }
  View scale() const && = delete;
  [[nodiscard]] View gradient() const & {
    return contiguous(gradient_storage, {3, 1});
  }
  View gradient() const && = delete;
};

} // namespace kamerton::hip::kernel_tests
