#include "kamerton/tensorpack/tensorpack.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

#include "kamerton/tensorpack/serialization.hpp"
#include "tensorpack_codec_internal.hpp"

namespace kamerton::tensorpack {
namespace {

[[nodiscard]] bool lowercase_letter(char value) noexcept {
  return value >= 'a' && value <= 'z';
}

[[nodiscard]] bool decimal_digit(char value) noexcept {
  return value >= '0' && value <= '9';
}

[[nodiscard]] bool identifier_character(char value) noexcept {
  return lowercase_letter(value) || decimal_digit(value) || value == '_';
}

[[nodiscard]] bool identifier_segment(std::string_view segment) noexcept {
  return lowercase_letter(segment.front()) &&
         std::ranges::all_of(segment.substr(1U), identifier_character);
}

[[nodiscard]] bool numeric_segment(std::string_view segment) noexcept {
  return decimal_digit(segment.front()) &&
         std::ranges::all_of(segment.substr(1U), decimal_digit);
}

[[nodiscard]] bool valid_segment(std::string_view segment,
                                 bool first_segment) noexcept {
  if (segment.empty()) {
    return false;
  }
  if (first_segment) {
    return identifier_segment(segment);
  }
  return identifier_segment(segment) || numeric_segment(segment);
}

[[nodiscard]] bool valid_name(std::string_view name) noexcept {
  if (name.empty() || name.size() > 512U) {
    return false;
  }
  std::size_t segment_start = 0U;
  bool first_segment = true;
  while (segment_start < name.size()) {
    const std::size_t dot = name.find('.', segment_start);
    const std::size_t segment_end =
        dot == std::string_view::npos ? name.size() : dot;
    const std::string_view segment =
        name.substr(segment_start, segment_end - segment_start);
    if (!valid_segment(segment, first_segment)) {
      return false;
    }
    if (dot == std::string_view::npos) {
      return true;
    }
    segment_start = dot + 1U;
    first_segment = false;
  }
  return false;
}

[[nodiscard]] std::uint64_t
checked_element_count(std::span<const std::uint64_t> shape) {
  if (shape.size() > 8U) {
    throw TensorPackFormatError("tensor rank must be in [0, 8]");
  }
  std::uint64_t count = 1U;
  for (const std::uint64_t dimension : shape) {
    if (dimension == 0U) {
      throw TensorPackFormatError(
          "non-scalar tensor dimensions must be positive");
    }
    if (count > std::numeric_limits<std::uint64_t>::max() / dimension) {
      throw TensorPackFormatError("tensor element count overflows unsigned-64");
    }
    count *= dimension;
  }
  return count;
}

} // namespace

namespace detail {

bool canonical_tensor_name(std::string_view name) noexcept {
  return valid_name(name);
}

} // namespace detail

TensorRecord::TensorRecord(std::string name, dtypes::ElementDataType data_type,
                           std::vector<std::uint64_t> shape,
                           std::vector<std::byte> payload)
    : name_(std::move(name)), data_type_(data_type), shape_(std::move(shape)),
      element_count_(checked_element_count(shape_)),
      payload_(std::move(payload)) {
  if (!detail::canonical_tensor_name(name_)) {
    throw TensorPackFormatError("tensor name is not canonical");
  }
  std::size_t width = 0U;
  try {
    width = dtypes::byte_count(data_type_);
  } catch (const std::invalid_argument &) {
    throw TensorPackFormatError("tensor element data type is not admitted");
  }
  if (element_count_ > std::numeric_limits<std::uint64_t>::max() / width) {
    throw TensorPackFormatError(
        "tensor payload byte count overflows unsigned-64");
  }
  const std::uint64_t expected_bytes = element_count_ * width;
  if (expected_bytes != static_cast<std::uint64_t>(payload_.size())) {
    throw TensorPackFormatError(
        "tensor payload size does not match dtype and shape");
  }
}

TensorPack::TensorPack(std::vector<TensorRecord> records)
    : records_(std::move(records)) {
  for (std::size_t index = 1U; index < records_.size(); ++index) {
    if (!::kamerton::tensorpack::serialization::unsigned_utf8_less(
            records_[index - 1U].name(), records_[index].name())) {
      throw TensorPackFormatError(
          "TensorPack records must have unique canonical order");
    }
  }
}

const TensorRecord *TensorPack::find(std::string_view name) const noexcept {
  const auto found = std::ranges::lower_bound(
      records_, name, serialization::unsigned_utf8_less, &TensorRecord::name);
  if (found == records_.end() || found->name() != name) {
    return nullptr;
  }
  return &*found;
}

} // namespace kamerton::tensorpack
