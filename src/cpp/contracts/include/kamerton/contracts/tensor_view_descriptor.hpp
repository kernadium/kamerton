#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

#include "kamerton/configuration/tensor_shape.hpp"
#include "kamerton/contracts/element_data_type.hpp"

namespace kamerton::contracts {

/** Opaque process-local identity of one live storage allocation. */
class StorageIdentity final {
public:
  template <typename Owner>
  [[nodiscard]] static StorageIdentity for_owner(const Owner &owner) {
    return StorageIdentity(std::addressof(owner));
  }

  friend bool operator==(StorageIdentity, StorageIdentity) = default;

private:
  explicit StorageIdentity(const void *owner);
  const void *owner_;
};

/** Immutable normalized source-axis permutation and positive logical steps. */
class NormalizedLayoutTransform final {
public:
  NormalizedLayoutTransform(std::span<const std::uint8_t> source_axes,
                            std::span<const std::uint64_t> step_elements);

  [[nodiscard]] static NormalizedLayoutTransform identity(std::uint8_t rank);
  [[nodiscard]] std::span<const std::uint8_t> source_axes() const noexcept;
  [[nodiscard]] std::span<const std::uint64_t> step_elements() const noexcept;
  [[nodiscard]] bool is_identity() const noexcept;
  [[nodiscard]] bool has_nonidentity_permutation() const noexcept;

  friend bool operator==(const NormalizedLayoutTransform &,
                         const NormalizedLayoutTransform &) = default;

private:
  std::array<std::uint8_t, ::kamerton::configuration::TensorShape::maximum_rank>
      source_axes_{};
  std::array<std::uint64_t,
             ::kamerton::configuration::TensorShape::maximum_rank>
      step_elements_{};
  std::uint8_t rank_ = 0U;
};

enum class TensorViewClass : std::uint8_t {
  contiguous_zero_offset_row_major,
  transposed_or_permuted_zero_offset,
  offset_contiguous,
  strided_noncontiguous,
};

/** Complete validated backend-free LAYOUT-001 tensor-view descriptor. */
class TensorViewDescriptor final {
public:
  TensorViewDescriptor(const ::kamerton::configuration::TensorShape &shape,
                       std::span<const std::uint64_t> strides_elements,
                       std::uint64_t storage_offset_elements,
                       std::uint64_t storage_extent_elements,
                       StorageIdentity storage_identity,
                       std::span<const std::uint8_t> axis_order,
                       NormalizedLayoutTransform transform,
                       ElementDataType element_data_type);

  [[nodiscard]] static TensorViewDescriptor
  contiguous(const ::kamerton::configuration::TensorShape &shape,
             std::uint64_t storage_extent_elements,
             StorageIdentity storage_identity,
             ElementDataType element_data_type);

  [[nodiscard]] const ::kamerton::configuration::TensorShape &
  shape() const noexcept {
    return shape_;
  }
  [[nodiscard]] std::span<const std::uint64_t>
  strides_elements() const noexcept;
  [[nodiscard]] std::uint64_t storage_offset_elements() const noexcept {
    return storage_offset_elements_;
  }
  [[nodiscard]] std::uint64_t storage_extent_elements() const noexcept {
    return storage_extent_elements_;
  }
  [[nodiscard]] StorageIdentity storage_identity() const noexcept {
    return storage_identity_;
  }
  [[nodiscard]] std::span<const std::uint8_t> axis_order() const noexcept;
  [[nodiscard]] const NormalizedLayoutTransform &transform() const noexcept {
    return transform_;
  }
  [[nodiscard]] ElementDataType element_data_type() const noexcept {
    return element_data_type_;
  }
  [[nodiscard]] TensorViewClass view_class() const noexcept {
    return view_class_;
  }
  [[nodiscard]] std::size_t
  storage_index(std::span<const std::uint64_t> logical_indices) const;

private:
  ::kamerton::configuration::TensorShape shape_;
  std::array<std::uint64_t,
             ::kamerton::configuration::TensorShape::maximum_rank>
      strides_elements_{};
  std::uint64_t storage_offset_elements_;
  std::uint64_t storage_extent_elements_;
  StorageIdentity storage_identity_;
  std::array<std::uint8_t, ::kamerton::configuration::TensorShape::maximum_rank>
      axis_order_{};
  NormalizedLayoutTransform transform_;
  ElementDataType element_data_type_;
  TensorViewClass view_class_{TensorViewClass::strided_noncontiguous};
};

} // namespace kamerton::contracts
