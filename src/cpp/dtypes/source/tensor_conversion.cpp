#include "kamerton/dtypes/tensor_conversion.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "kamerton/dtypes/finite_validation.hpp"

namespace kamerton::dtypes {
namespace {

[[nodiscard]] std::size_t
native_element_count(const ::kamerton::configuration::TensorShape &shape) {
  if (shape.checked_element_count() >
      static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    throw std::overflow_error("tensor conversion extent exceeds native size");
  }
  return static_cast<std::size_t>(shape.checked_element_count());
}

template <typename Element, typename Visitor>
void for_each_tensor_value(const TensorView<Element> &source, Visitor visitor) {
  const auto &shape = source.descriptor().shape();
  for_each_logical_index(
      shape, native_element_count(shape),
      // Callback signature is fixed by for_each_logical_index; visitor reads
      // logical_indices only.
      [&]([[maybe_unused]] std::size_t destination_index,
          std::span<const std::uint64_t> logical_indices) {
        visitor(source.value_at(logical_indices));
      });
}

} // namespace

std::string_view identifier(TensorConversionRoute route) {
  switch (route) {
  case TensorConversionRoute::binary64_to_binary32_direct_rne_v1:
    return "fp64_to_fp32_direct_rne_v1";
  case TensorConversionRoute::binary64_to_bfloat16_direct_rne_v1:
    return "fp64_to_bf16_direct_rne_v1";
  }
  throw std::invalid_argument(
      "tensor conversion route is outside the registry");
}

TensorConversionResult<float> convert_tensor(const TensorView<double> &source,
                                             Binary32Bits route) {
  const auto &shape = source.descriptor().shape();
  std::vector<float> destination(native_element_count(shape));
  auto output = destination.begin();
  for_each_tensor_value(source, [&](const double &value) {
    const auto source_bits = std::bit_cast<std::uint64_t>(value);
    *output++ = std::bit_cast<float>(convert_scalar(source_bits, route));
  });
  return TensorConversionResult<float>(
      OwnedTensor<float>(std::move(destination), shape),
      TensorConversionRoute::binary64_to_binary32_direct_rne_v1);
}

TensorConversionResult<BFloat16>
convert_tensor(const TensorView<double> &source, BFloat16Bits route) {
  const auto &shape = source.descriptor().shape();
  std::vector<BFloat16> destination;
  destination.reserve(native_element_count(shape));
  for_each_tensor_value(source, [&](const double &value) {
    const auto source_bits = std::bit_cast<std::uint64_t>(value);
    destination.push_back(
        BFloat16::from_bits(convert_scalar(source_bits, route)));
  });
  return TensorConversionResult<BFloat16>(
      OwnedTensor<BFloat16>(std::move(destination), shape),
      TensorConversionRoute::binary64_to_bfloat16_direct_rne_v1);
}

void validate_finite(const TensorView<float> &source) {
  for_each_tensor_value(source, [](float value) {
    validate_finite(std::bit_cast<std::uint32_t>(value), Binary32Bits{});
  });
}

} // namespace kamerton::dtypes
