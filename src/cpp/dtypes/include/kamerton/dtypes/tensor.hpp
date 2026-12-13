#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "kamerton/contracts/tensor_view_descriptor.hpp"

namespace kamerton::dtypes {

/** Exact bfloat16 storage value with no ambient floating conversion. */
class BFloat16 final {
public:
  constexpr BFloat16() noexcept = default;
  [[nodiscard]] static constexpr BFloat16 from_bits(std::uint16_t bits) {
    return BFloat16(bits);
  }
  [[nodiscard]] constexpr std::uint16_t bits() const noexcept { return bits_; }
  friend bool operator==(BFloat16, BFloat16) = default;

private:
  explicit constexpr BFloat16(std::uint16_t bits) : bits_(bits) {}
  std::uint16_t bits_ = 0U;
};

/** Row-major carry for a bounded logical index; callers own the traversal
 * extent and its initial all-zero index. */
inline void
advance_logical_indices(std::span<std::uint64_t> logical_indices,
                        const ::kamerton::configuration::TensorShape &shape) {
  for (std::size_t remaining = logical_indices.size(); remaining > 0U;
       --remaining) {
    const std::size_t axis = remaining - 1U;
    ++logical_indices[axis];
    if (logical_indices[axis] < shape.dimension(axis)) {
      return;
    }
    logical_indices[axis] = 0U;
  }
}

/** Visits `count` row-major logical indices of `shape` starting from all zeros.
 */
template <typename Operation>
inline void
for_each_logical_index(const ::kamerton::configuration::TensorShape &shape,
                       std::size_t count, const Operation &operation) {
  std::array<std::uint64_t,
             ::kamerton::configuration::TensorShape::maximum_rank>
      indices{};
  const auto logical_indices = std::span(indices).first(shape.rank());
  for (std::size_t destination_index = 0U; destination_index < count;
       ++destination_index) {
    operation(destination_index,
              std::span<const std::uint64_t>(logical_indices));
    advance_logical_indices(logical_indices, shape);
  }
}

namespace detail {

template <typename Element>
inline constexpr bool is_tensor_element =
    std::is_same_v<Element, double> || std::is_same_v<Element, float> ||
    std::is_same_v<Element, BFloat16> || std::is_same_v<Element, std::uint32_t>;

template <typename Element>
[[nodiscard]] constexpr kamerton::contracts::ElementDataType
tensor_element_data_type() {
  static_assert(is_tensor_element<Element>);
  if constexpr (std::is_same_v<Element, double>) {
    return kamerton::contracts::ElementDataType::binary64;
  } else if constexpr (std::is_same_v<Element, float>) {
    return kamerton::contracts::ElementDataType::binary32;
  } else if constexpr (std::is_same_v<Element, BFloat16>) {
    return kamerton::contracts::ElementDataType::bfloat16;
  } else {
    return kamerton::contracts::ElementDataType::unsigned32;
  }
}

} // namespace detail

/** Immutable typed storage borrow bound to one complete LAYOUT-001 descriptor.
 */
template <typename Element> class TensorView final {
  static_assert(detail::is_tensor_element<Element>);

public:
  template <std::size_t Extent>
  [[nodiscard]] static TensorView
  admit(const std::array<Element, Extent> &storage,
        kamerton::contracts::TensorViewDescriptor descriptor) {
    return admit_owner(storage, std::span(storage), std::move(descriptor));
  }

  template <std::size_t Extent>
  [[nodiscard]] static TensorView
  admit(std::array<Element, Extent> &&storage,
        kamerton::contracts::TensorViewDescriptor descriptor) = delete;

  template <std::size_t Extent>
  [[nodiscard]] static TensorView
  admit(const std::array<Element, Extent> &&storage,
        kamerton::contracts::TensorViewDescriptor descriptor) = delete;

  [[nodiscard]] static TensorView
  admit(const std::vector<Element> &storage,
        kamerton::contracts::TensorViewDescriptor descriptor) {
    return admit_owner(storage, std::span(storage), std::move(descriptor));
  }

  [[nodiscard]] static TensorView
  admit(std::vector<Element> &&storage,
        kamerton::contracts::TensorViewDescriptor descriptor) = delete;

  [[nodiscard]] static TensorView
  admit(const std::vector<Element> &&storage,
        kamerton::contracts::TensorViewDescriptor descriptor) = delete;

  template <std::size_t Extent>
  [[nodiscard]] static TensorView
  contiguous(const std::array<Element, Extent> &storage,
             const ::kamerton::configuration::TensorShape &shape) {
    return contiguous_owner(storage, std::span(storage), shape);
  }

  template <std::size_t Extent>
  [[nodiscard]] static TensorView
  contiguous(std::array<Element, Extent> &&storage,
             const ::kamerton::configuration::TensorShape &shape) = delete;

  template <std::size_t Extent>
  [[nodiscard]] static TensorView
  contiguous(const std::array<Element, Extent> &&storage,
             const ::kamerton::configuration::TensorShape &shape) = delete;

  [[nodiscard]] static TensorView
  contiguous(const std::vector<Element> &storage,
             const ::kamerton::configuration::TensorShape &shape) {
    return contiguous_owner(storage, std::span(storage), shape);
  }

  [[nodiscard]] static TensorView
  contiguous(std::vector<Element> &&storage,
             const ::kamerton::configuration::TensorShape &shape) = delete;

  [[nodiscard]] static TensorView
  contiguous(const std::vector<Element> &&storage,
             const ::kamerton::configuration::TensorShape &shape) = delete;

  [[nodiscard]] const kamerton::contracts::TensorViewDescriptor &
  descriptor() const noexcept {
    return descriptor_;
  }

  [[nodiscard]] const Element &
  value_at(std::span<const std::uint64_t> logical_indices) const {
    return storage_[descriptor_.storage_index(logical_indices)];
  }

  /** Returns a zero-copy transpose of one contiguous rank-two tensor. */
  [[nodiscard]] TensorView transpose_rank_two() const {
    if (descriptor_.shape().rank() != 2U ||
        descriptor_.view_class() != kamerton::contracts::TensorViewClass::
                                        contiguous_zero_offset_row_major) {
      throw std::invalid_argument(
          "rank-two transpose requires a contiguous zero-offset tensor");
    }
    const std::array<std::uint64_t, 2U> dimensions{
        descriptor_.shape().dimension(1U),
        descriptor_.shape().dimension(0U),
    };
    const std::array<std::uint64_t, 2U> strides{
        1U,
        descriptor_.shape().dimension(1U),
    };
    const std::array<std::uint8_t, 2U> axes =
        strides[1U] > strides[0U] ? std::array<std::uint8_t, 2U>{1U, 0U}
                                  : std::array<std::uint8_t, 2U>{0U, 1U};
    const std::array<std::uint8_t, 2U> source_axes{1U, 0U};
    const std::array<std::uint64_t, 2U> steps{1U, 1U};
    return TensorView(
        storage_,
        kamerton::contracts::TensorViewDescriptor(
            ::kamerton::configuration::TensorShape(dimensions), strides, 0U,
            descriptor_.storage_extent_elements(),
            descriptor_.storage_identity(), axes,
            kamerton::contracts::NormalizedLayoutTransform(source_axes, steps),
            descriptor_.element_data_type()));
  }

private:
  template <typename Owner>
  [[nodiscard]] static TensorView
  admit_owner(const Owner &owner, std::span<const Element> storage,
              kamerton::contracts::TensorViewDescriptor descriptor) {
    if (descriptor.storage_extent_elements() !=
        static_cast<std::uint64_t>(storage.size())) {
      throw std::invalid_argument(
          "tensor-view extent must equal the complete borrowed allocation");
    }
    if (descriptor.storage_identity() !=
        kamerton::contracts::StorageIdentity::for_owner(owner)) {
      throw std::invalid_argument(
          "tensor-view storage identity does not authenticate its allocation");
    }
    if (descriptor.element_data_type() !=
        detail::tensor_element_data_type<Element>()) {
      throw std::invalid_argument(
          "tensor-view dtype does not match its C++ storage element type");
    }
    return TensorView(storage, std::move(descriptor));
  }

  template <typename Owner>
  [[nodiscard]] static TensorView
  contiguous_owner(const Owner &owner, std::span<const Element> storage,
                   const ::kamerton::configuration::TensorShape &shape) {
    return admit_owner(
        owner, storage,
        kamerton::contracts::TensorViewDescriptor::contiguous(
            shape, storage.size(),
            kamerton::contracts::StorageIdentity::for_owner(owner),
            detail::tensor_element_data_type<Element>()));
  }
  TensorView(std::span<const Element> storage,
             kamerton::contracts::TensorViewDescriptor descriptor)
      : storage_(storage), descriptor_(descriptor) {}

  std::span<const Element> storage_;
  kamerton::contracts::TensorViewDescriptor descriptor_;
};

/** Fresh owned canonical row-major tensor. */
template <typename Element> class OwnedTensor final {
  static_assert(detail::is_tensor_element<Element>);

public:
  OwnedTensor(std::vector<Element> values,
              ::kamerton::configuration::TensorShape shape)
      : values_(std::move(values)), shape_(shape) {
    if (static_cast<std::uint64_t>(values_.size()) !=
        shape_.checked_element_count()) {
      throw std::invalid_argument(
          "owned tensor storage does not match its logical shape");
    }
  }

  [[nodiscard]] std::span<const Element> values() const & noexcept {
    return values_;
  }
  [[nodiscard]] std::span<const Element> values() const && = delete;
  [[nodiscard]] const ::kamerton::configuration::TensorShape &
  shape() const & noexcept {
    return shape_;
  }
  [[nodiscard]] const ::kamerton::configuration::TensorShape &
  shape() const && = delete;
  [[nodiscard]] TensorView<Element> view() const & {
    return TensorView<Element>::contiguous(values_, shape_);
  }
  [[nodiscard]] TensorView<Element> view() const && = delete;

private:
  std::vector<Element> values_;
  ::kamerton::configuration::TensorShape shape_;
};

} // namespace kamerton::dtypes
