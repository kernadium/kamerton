#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "kamerton/configuration/tensor_shape.hpp"
#include "kamerton/contracts/element_data_type.hpp"
#include "kamerton/contracts/tensor_view_descriptor.hpp"

namespace kamerton::test {

/** Signaling-NaN binary32 filler used in nonlogical padding and offset slots.
 */
inline constexpr std::uint32_t nonlogical_nan_bits = 0x7fc0'0001U;

[[nodiscard]] inline float nonlogical_nan() noexcept {
  return std::bit_cast<float>(nonlogical_nan_bits);
}

/** Rearranges row-major matrix elements into column-major transposed storage.
 */
template <typename Element>
[[nodiscard]] std::vector<Element>
transposed_matrix_values(std::span<const Element> logical, std::uint64_t rows,
                         std::uint64_t columns) {
  const auto row_count = static_cast<std::size_t>(rows);
  const auto column_count = static_cast<std::size_t>(columns);
  std::vector<Element> result(row_count * column_count);
  for (std::size_t row = 0U; row < row_count; ++row) {
    for (std::size_t column = 0U; column < column_count; ++column) {
      result[(column * row_count) + row] =
          logical[(row * column_count) + column];
    }
  }
  return result;
}

/** Prepends one nonlogical sentinel before contiguous logical elements. */
template <typename Element>
[[nodiscard]] std::vector<Element>
offset_storage_values(std::span<const Element> logical, Element sentinel) {
  std::vector<Element> result;
  result.reserve(logical.size() + 1U);
  result.push_back(sentinel);
  result.insert(result.end(), logical.begin(), logical.end());
  return result;
}

/** Inserts one nonlogical sentinel between adjacent logical elements. */
template <typename Element>
[[nodiscard]] std::vector<Element>
strided_storage_values(std::span<const Element> logical, Element sentinel) {
  if (logical.empty()) {
    return {};
  }
  std::vector<Element> result;
  result.reserve((logical.size() * 2U) - 1U);
  for (std::size_t index = 0U; index < logical.size(); ++index) {
    if (index != 0U) {
      result.push_back(sentinel);
    }
    result.push_back(logical[index]);
  }
  return result;
}

/** Builds a contiguous zero-offset descriptor for arbitrary rank. */
[[nodiscard]] inline contracts::TensorViewDescriptor
contiguous_layout_descriptor(std::span<const std::uint64_t> dimensions,
                             std::uint64_t extent,
                             contracts::StorageIdentity identity,
                             contracts::ElementDataType data_type) {
  return contracts::TensorViewDescriptor::contiguous(
      ::kamerton::configuration::TensorShape(dimensions), extent, identity,
      data_type);
}

namespace detail {

template <std::size_t Rank>
[[nodiscard]] inline contracts::TensorViewDescriptor
make_layout_descriptor(const std::array<std::uint64_t, Rank> &dimensions,
                       const std::array<std::uint64_t, Rank> &strides,
                       std::uint64_t offset, std::uint64_t extent,
                       contracts::StorageIdentity identity,
                       const std::array<std::uint8_t, Rank> &axes,
                       const contracts::NormalizedLayoutTransform &transform,
                       contracts::ElementDataType data_type) {
  return contracts::TensorViewDescriptor(
      ::kamerton::configuration::TensorShape(dimensions), strides, offset,
      extent, identity, axes, transform, data_type);
}

} // namespace detail

/** Builds a transposed column-major zero-offset rank-2 descriptor. */
[[nodiscard]] inline contracts::TensorViewDescriptor
transposed_matrix_descriptor(std::uint64_t rows, std::uint64_t columns,
                             std::uint64_t extent,
                             contracts::StorageIdentity identity,
                             contracts::ElementDataType data_type) {
  const std::array<std::uint8_t, 2U> axes{1U, 0U};
  const std::array<std::uint64_t, 2U> steps{1U, 1U};
  return detail::make_layout_descriptor<2U>(
      {rows, columns}, {1U, rows}, 0U, extent, identity, axes,
      contracts::NormalizedLayoutTransform(axes, steps), data_type);
}

/** Builds an offset-1 contiguous rank-2 descriptor. */
[[nodiscard]] inline contracts::TensorViewDescriptor offset_matrix_descriptor(
    std::uint64_t rows, std::uint64_t columns, std::uint64_t extent,
    contracts::StorageIdentity identity, contracts::ElementDataType data_type) {
  return detail::make_layout_descriptor<2U>(
      {rows, columns}, {columns, 1U}, 1U, extent, identity, {0U, 1U},
      contracts::NormalizedLayoutTransform::identity(2U), data_type);
}

/** Builds a step-2 strided noncontiguous rank-2 descriptor. */
[[nodiscard]] inline contracts::TensorViewDescriptor strided_matrix_descriptor(
    std::uint64_t rows, std::uint64_t columns, std::uint64_t extent,
    contracts::StorageIdentity identity, contracts::ElementDataType data_type) {
  const std::array<std::uint8_t, 2U> axes{0U, 1U};
  const std::array<std::uint64_t, 2U> steps{2U, 2U};
  return detail::make_layout_descriptor<2U>(
      {rows, columns}, {columns * 2U, 2U}, 0U, extent, identity, axes,
      contracts::NormalizedLayoutTransform(axes, steps), data_type);
}

/** Builds an offset-1 contiguous rank-1 vector descriptor. */
[[nodiscard]] inline contracts::TensorViewDescriptor
offset_vector_descriptor(std::uint64_t length, std::uint64_t extent,
                         contracts::StorageIdentity identity,
                         contracts::ElementDataType data_type) {
  return detail::make_layout_descriptor<1U>(
      {length}, {1U}, 1U, extent, identity, {0U},
      contracts::NormalizedLayoutTransform::identity(1U), data_type);
}

/** Builds a step-2 strided noncontiguous rank-1 vector descriptor. */
[[nodiscard]] inline contracts::TensorViewDescriptor
strided_vector_descriptor(std::uint64_t length, std::uint64_t extent,
                          contracts::StorageIdentity identity,
                          contracts::ElementDataType data_type) {
  const std::array<std::uint8_t, 1U> axes{0U};
  const std::array<std::uint64_t, 1U> steps{2U};
  return detail::make_layout_descriptor<1U>(
      {length}, {2U}, 0U, extent, identity, axes,
      contracts::NormalizedLayoutTransform(axes, steps), data_type);
}

/** Builds a matrix descriptor matching any closed LAYOUT-001 view class. */
[[nodiscard]] inline contracts::TensorViewDescriptor matrix_layout_descriptor(
    std::uint64_t rows, std::uint64_t columns, std::uint64_t extent,
    contracts::StorageIdentity identity, contracts::ElementDataType data_type,
    contracts::TensorViewClass layout_class) {
  switch (layout_class) {
  case contracts::TensorViewClass::contiguous_zero_offset_row_major: {
    const std::array<std::uint64_t, 2U> dimensions{rows, columns};
    return contiguous_layout_descriptor(dimensions, extent, identity,
                                        data_type);
  }
  case contracts::TensorViewClass::transposed_or_permuted_zero_offset:
    return transposed_matrix_descriptor(rows, columns, extent, identity,
                                        data_type);
  case contracts::TensorViewClass::offset_contiguous:
    return offset_matrix_descriptor(rows, columns, extent, identity, data_type);
  case contracts::TensorViewClass::strided_noncontiguous:
    return strided_matrix_descriptor(rows, columns, extent, identity,
                                     data_type);
  }
  return contiguous_layout_descriptor(
      std::array<std::uint64_t, 2U>{rows, columns}, extent, identity,
      data_type);
}

/** Builds a rank-1 descriptor matching contiguous, offset, or strided classes.
 */
[[nodiscard]] inline contracts::TensorViewDescriptor
vector_layout_descriptor(std::uint64_t length, std::uint64_t extent,
                         contracts::StorageIdentity identity,
                         contracts::ElementDataType data_type,
                         contracts::TensorViewClass layout_class) {
  switch (layout_class) {
  case contracts::TensorViewClass::offset_contiguous:
    return offset_vector_descriptor(length, extent, identity, data_type);
  case contracts::TensorViewClass::strided_noncontiguous:
    return strided_vector_descriptor(length, extent, identity, data_type);
  case contracts::TensorViewClass::contiguous_zero_offset_row_major:
  case contracts::TensorViewClass::transposed_or_permuted_zero_offset:
    break;
  }
  return contiguous_layout_descriptor(std::array<std::uint64_t, 1U>{length},
                                      extent, identity, data_type);
}

/** Selects the backing storage matching one LAYOUT-001 view class. */
template <typename Storage>
[[nodiscard]] inline const Storage &select_layout_storage(
    contracts::TensorViewClass layout_class, const Storage &contiguous,
    const Storage *transposed, const Storage &offset, const Storage &strided,
    bool alias_transposed_to_contiguous, std::string_view unsupported_message) {
  switch (layout_class) {
  case contracts::TensorViewClass::contiguous_zero_offset_row_major:
    return contiguous;
  case contracts::TensorViewClass::transposed_or_permuted_zero_offset:
    if (transposed != nullptr) {
      return *transposed;
    }
    if (alias_transposed_to_contiguous) {
      return contiguous;
    }
    break;
  case contracts::TensorViewClass::offset_contiguous:
    return offset;
  case contracts::TensorViewClass::strided_noncontiguous:
    return strided;
  }
  throw std::invalid_argument(std::string(unsupported_message));
}

/** Standard four-row cross-layout test schedule across three tensor roles. */
[[nodiscard]] constexpr std::array<std::array<contracts::TensorViewClass, 3U>,
                                   4U>
three_role_layout_cases(contracts::TensorViewClass final_third_role) noexcept {
  return {{
      {contracts::TensorViewClass::contiguous_zero_offset_row_major,
       contracts::TensorViewClass::transposed_or_permuted_zero_offset,
       contracts::TensorViewClass::offset_contiguous},
      {contracts::TensorViewClass::transposed_or_permuted_zero_offset,
       contracts::TensorViewClass::offset_contiguous,
       contracts::TensorViewClass::strided_noncontiguous},
      {contracts::TensorViewClass::offset_contiguous,
       contracts::TensorViewClass::strided_noncontiguous,
       contracts::TensorViewClass::contiguous_zero_offset_row_major},
      {contracts::TensorViewClass::strided_noncontiguous,
       contracts::TensorViewClass::contiguous_zero_offset_row_major,
       final_third_role},
  }};
}

/** Standard four realizable positive-stride layout classes in canonical order.
 */
[[nodiscard]] constexpr std::array<contracts::TensorViewClass, 4U>
tensor_layout_classes() noexcept {
  return {{
      contracts::TensorViewClass::contiguous_zero_offset_row_major,
      contracts::TensorViewClass::transposed_or_permuted_zero_offset,
      contracts::TensorViewClass::offset_contiguous,
      contracts::TensorViewClass::strided_noncontiguous,
  }};
}

/** Standard four-row cross-layout test schedule across two tensor roles. */
[[nodiscard]] constexpr std::array<std::array<contracts::TensorViewClass, 2U>,
                                   4U>
two_role_layout_cases(std::size_t second_role_shift = 1U) noexcept {
  constexpr auto classes = tensor_layout_classes();
  return {{
      {classes[0U], classes[second_role_shift % 4U]},
      {classes[1U], classes[(1U + second_role_shift) % 4U]},
      {classes[2U], classes[(2U + second_role_shift) % 4U]},
      {classes[3U], classes[(3U + second_role_shift) % 4U]},
  }};
}

} // namespace kamerton::test
