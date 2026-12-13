#include "kamerton/contracts/tensor_view_descriptor.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string_view>

#include "kamerton/configuration/checked_arithmetic.hpp"

namespace kamerton::contracts {
namespace {

using ::kamerton::configuration::checked_add_u64;
using ::kamerton::configuration::checked_multiply_u64;

constexpr std::string_view add_overflow_message =
    "tensor-view addition overflows u64";
constexpr std::string_view multiply_overflow_message =
    "tensor-view multiplication overflows u64";

void require_permutation(std::span<const std::uint8_t> axes) {
  std::array<bool, ::kamerton::configuration::TensorShape::maximum_rank> seen{};
  for (const std::uint8_t axis : axes) {
    if (axis >= axes.size() || seen[axis]) {
      throw std::invalid_argument("tensor axes must be an exact permutation");
    }
    seen[axis] = true;
  }
}

[[nodiscard]] std::array<std::uint64_t,
                         ::kamerton::configuration::TensorShape::maximum_rank>
canonical_strides(const ::kamerton::configuration::TensorShape &shape) {
  std::array<std::uint64_t,
             ::kamerton::configuration::TensorShape::maximum_rank>
      result{};
  std::uint64_t next_stride = 1U;
  for (std::size_t axis = shape.rank(); axis > 0U; --axis) {
    result[axis - 1U] = next_stride;
    next_stride = checked_multiply_u64(next_stride, shape.dimension(axis - 1U),
                                       multiply_overflow_message);
  }
  return result;
}

[[nodiscard]] bool
has_identity_axis_order(std::span<const std::uint8_t> axes) noexcept {
  for (std::size_t axis = 0U; axis < axes.size(); ++axis) {
    if (axes[axis] != axis) {
      return false;
    }
  }
  return true;
}

template <typename Precedes>
void insertion_sort_axes(std::span<std::uint8_t> axes, Precedes precedes) {
  for (std::size_t index = 1U; index < axes.size(); ++index) {
    const std::uint8_t current = axes[index];
    std::size_t slot = index;
    while (slot > 0U && precedes(current, axes[slot - 1U])) {
      axes[slot] = axes[slot - 1U];
      --slot;
    }
    axes[slot] = current;
  }
}

void sort_slowest_to_fastest(std::span<std::uint8_t> axes,
                             std::span<const std::uint64_t> strides) {
  insertion_sort_axes(axes, [strides](std::uint8_t left, std::uint8_t right) {
    return strides[left] > strides[right] ||
           (strides[left] == strides[right] && left < right);
  });
}

void validate_nonoverlap(const ::kamerton::configuration::TensorShape &shape,
                         std::span<const std::uint64_t> strides,
                         std::uint64_t offset, std::uint64_t extent) {
  std::uint64_t maximum_address = offset;
  std::array<std::uint8_t, ::kamerton::configuration::TensorShape::maximum_rank>
      varying_axes{};
  std::size_t varying_count = 0U;
  for (std::size_t axis = 0U; axis < shape.rank(); ++axis) {
    const std::uint64_t dimension = shape.dimension(axis);
    maximum_address =
        checked_add_u64(maximum_address,
                        checked_multiply_u64(dimension - 1U, strides[axis],
                                             multiply_overflow_message),
                        add_overflow_message);
    if (dimension > 1U) {
      varying_axes[varying_count++] = static_cast<std::uint8_t>(axis);
    }
  }
  if (maximum_address >= extent) {
    throw std::invalid_argument("tensor-view maximum address exceeds storage");
  }

  const auto varying = std::span(varying_axes).first(varying_count);
  insertion_sort_axes(
      varying, [strides](std::uint8_t left, std::uint8_t right) {
        return strides[left] < strides[right] ||
               (strides[left] == strides[right] && left < right);
      });
  std::uint64_t covered_span = 1U;
  for (const std::uint8_t axis : varying) {
    if (strides[axis] < covered_span) {
      throw std::invalid_argument("tensor view fails the nonoverlap proof");
    }
    covered_span = checked_add_u64(
        covered_span,
        checked_multiply_u64(shape.dimension(axis) - 1U, strides[axis],
                             multiply_overflow_message),
        add_overflow_message);
  }
  if (checked_add_u64(offset, covered_span, add_overflow_message) > extent) {
    throw std::invalid_argument("tensor-view covered span exceeds storage");
  }
}

[[nodiscard]] TensorViewClass
classify_view(const ::kamerton::configuration::TensorShape &shape,
              std::span<const std::uint64_t> strides, std::uint64_t offset,
              std::span<const std::uint8_t> axis_order,
              const NormalizedLayoutTransform &transform) {
  const auto canonical = canonical_strides(shape);
  const bool canonical_layout =
      std::ranges::equal(std::span{canonical}.first(shape.rank()), strides);
  const bool identity_axes = has_identity_axis_order(axis_order);
  if (offset == 0U && canonical_layout && identity_axes &&
      transform.is_identity()) {
    return TensorViewClass::contiguous_zero_offset_row_major;
  }
  if (offset == 0U &&
      (!identity_axes || transform.has_nonidentity_permutation())) {
    return TensorViewClass::transposed_or_permuted_zero_offset;
  }
  if (offset != 0U && canonical_layout && transform.is_identity()) {
    return TensorViewClass::offset_contiguous;
  }
  return TensorViewClass::strided_noncontiguous;
}

} // namespace

StorageIdentity::StorageIdentity(const void *owner) : owner_(owner) {
  if (owner == nullptr) {
    throw std::invalid_argument("storage identity requires a live owner");
  }
}

NormalizedLayoutTransform::NormalizedLayoutTransform(
    std::span<const std::uint8_t> source_axes,
    std::span<const std::uint64_t> step_elements) {
  if (source_axes.size() != step_elements.size() ||
      source_axes.size() >
          ::kamerton::configuration::TensorShape::maximum_rank) {
    throw std::invalid_argument("transform arrays must have equal valid rank");
  }
  require_permutation(source_axes);
  for (std::size_t axis = 0U; axis < source_axes.size(); ++axis) {
    if (step_elements[axis] == 0U) {
      throw std::invalid_argument("transform steps must be positive");
    }
    source_axes_[axis] = source_axes[axis];
    step_elements_[axis] = step_elements[axis];
  }
  rank_ = static_cast<std::uint8_t>(source_axes.size());
}

NormalizedLayoutTransform
NormalizedLayoutTransform::identity(std::uint8_t rank) {
  if (rank > ::kamerton::configuration::TensorShape::maximum_rank) {
    throw std::invalid_argument("transform rank must be in [0,8]");
  }
  std::array<std::uint8_t, ::kamerton::configuration::TensorShape::maximum_rank>
      axes{};
  std::array<std::uint64_t,
             ::kamerton::configuration::TensorShape::maximum_rank>
      steps{};
  for (std::size_t axis = 0U; axis < rank; ++axis) {
    axes[axis] = static_cast<std::uint8_t>(axis);
    steps[axis] = 1U;
  }
  return NormalizedLayoutTransform(std::span(axes).first(rank),
                                   std::span(steps).first(rank));
}

std::span<const std::uint8_t>
NormalizedLayoutTransform::source_axes() const noexcept {
  return std::span(source_axes_).first(rank_);
}

std::span<const std::uint64_t>
NormalizedLayoutTransform::step_elements() const noexcept {
  return std::span(step_elements_).first(rank_);
}

bool NormalizedLayoutTransform::is_identity() const noexcept {
  for (std::size_t axis = 0U; axis < rank_; ++axis) {
    if (source_axes_[axis] != axis || step_elements_[axis] != 1U) {
      return false;
    }
  }
  return true;
}

bool NormalizedLayoutTransform::has_nonidentity_permutation() const noexcept {
  return !has_identity_axis_order(source_axes());
}

// Established view API orders storage offset before storage extent.
// Owner: CPP shared.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
TensorViewDescriptor::TensorViewDescriptor(
    const ::kamerton::configuration::TensorShape &shape,
    std::span<const std::uint64_t> strides_elements,
    std::uint64_t storage_offset_elements,
    std::uint64_t storage_extent_elements, StorageIdentity storage_identity,
    std::span<const std::uint8_t> axis_order,
    NormalizedLayoutTransform transform, ElementDataType element_data_type)
    // NOLINTEND(bugprone-easily-swappable-parameters)
    : shape_(shape), storage_offset_elements_(storage_offset_elements),
      storage_extent_elements_(storage_extent_elements),
      storage_identity_(storage_identity), transform_(transform),
      element_data_type_(element_data_type) {
  const std::size_t rank = shape.rank();
  if (rank > ::kamerton::configuration::TensorShape::maximum_rank ||
      strides_elements.size() != rank || axis_order.size() != rank ||
      transform_.source_axes().size() != rank) {
    throw std::invalid_argument("every tensor-view vector must match rank");
  }
  static_cast<void>(identifier(element_data_type));
  require_permutation(axis_order);
  for (std::size_t axis = 0U; axis < rank; ++axis) {
    if (strides_elements[axis] == 0U) {
      throw std::invalid_argument("tensor-view strides must be positive");
    }
    strides_elements_[axis] = strides_elements[axis];
    axis_order_[axis] = axis_order[axis];
  }
  if (storage_extent_elements == 0U) {
    throw std::invalid_argument("tensor-view storage extent must be positive");
  }

  auto expected_axis_order = axis_order_;
  const auto expected = std::span(expected_axis_order).first(rank);
  for (std::size_t axis = 0U; axis < rank; ++axis) {
    expected[axis] = static_cast<std::uint8_t>(axis);
  }
  sort_slowest_to_fastest(expected, this->strides_elements());
  if (!std::equal(expected.begin(), expected.end(), axis_order.begin())) {
    throw std::invalid_argument("axis order disagrees with element strides");
  }
  validate_nonoverlap(shape_, this->strides_elements(),
                      storage_offset_elements_, storage_extent_elements_);

  view_class_ = classify_view(shape_, this->strides_elements(),
                              storage_offset_elements_, axis_order, transform_);
}

TensorViewDescriptor TensorViewDescriptor::contiguous(
    const ::kamerton::configuration::TensorShape &shape,
    std::uint64_t storage_extent_elements, StorageIdentity storage_identity,
    ElementDataType element_data_type) {
  const auto strides = canonical_strides(shape);
  std::array<std::uint8_t, ::kamerton::configuration::TensorShape::maximum_rank>
      axes{};
  for (std::size_t axis = 0U; axis < shape.rank(); ++axis) {
    axes[axis] = static_cast<std::uint8_t>(axis);
  }
  return TensorViewDescriptor(shape, std::span(strides).first(shape.rank()), 0U,
                              storage_extent_elements, storage_identity,
                              std::span(axes).first(shape.rank()),
                              NormalizedLayoutTransform::identity(shape.rank()),
                              element_data_type);
}

std::span<const std::uint64_t>
TensorViewDescriptor::strides_elements() const noexcept {
  return std::span(strides_elements_).first(shape_.rank());
}

std::span<const std::uint8_t>
TensorViewDescriptor::axis_order() const noexcept {
  return std::span(axis_order_).first(shape_.rank());
}

std::size_t TensorViewDescriptor::storage_index(
    std::span<const std::uint64_t> logical_indices) const {
  if (logical_indices.size() != shape_.rank()) {
    throw std::invalid_argument("tensor logical index rank mismatch");
  }
  std::uint64_t address = storage_offset_elements_;
  for (std::size_t axis = 0U; axis < logical_indices.size(); ++axis) {
    if (logical_indices[axis] >= shape_.dimension(axis)) {
      throw std::out_of_range("tensor logical index is outside its dimension");
    }
    address = checked_add_u64(address,
                              checked_multiply_u64(logical_indices[axis],
                                                   strides_elements_[axis],
                                                   multiply_overflow_message),
                              add_overflow_message);
  }
  if (address >= storage_extent_elements_ ||
      address > std::numeric_limits<std::size_t>::max()) {
    throw std::overflow_error("tensor storage index exceeds native size");
  }
  return static_cast<std::size_t>(address);
}

} // namespace kamerton::contracts
