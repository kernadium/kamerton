#include "kamerton/configuration/tensor_shape.hpp"

#include <limits>
#include <stdexcept>

namespace kamerton::configuration {

TensorShape::TensorShape(std::span<const std::uint64_t> dimensions) {
  if (dimensions.size() > maximum_rank) {
    throw std::invalid_argument("TensorShape rank must be in [0,8]");
  }
  std::uint64_t element_count = 1U;
  for (std::size_t axis = 0U; axis < dimensions.size(); ++axis) {
    const std::uint64_t dimension = dimensions[axis];
    if (dimension == 0U) {
      throw std::invalid_argument("TensorShape dimensions must be positive");
    }
    if (element_count > std::numeric_limits<std::uint64_t>::max() / dimension) {
      throw std::overflow_error("TensorShape element count overflows u64");
    }
    dimensions_[axis] = dimension;
    element_count *= dimension;
  }
  rank_ = static_cast<std::uint8_t>(dimensions.size());
  checked_element_count_ = element_count;
}

std::uint64_t TensorShape::dimension(std::size_t axis) const {
  if (axis >= rank_) {
    throw std::out_of_range("TensorShape axis is outside its rank");
  }
  return dimensions_[axis];
}

} // namespace kamerton::configuration
