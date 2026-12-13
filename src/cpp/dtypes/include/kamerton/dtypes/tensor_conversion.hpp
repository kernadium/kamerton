#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <utility>

#include "kamerton/dtypes/scalar_conversion.hpp"
#include "kamerton/dtypes/tensor.hpp"

namespace kamerton::dtypes {

/** Exact direct conversion route attested by a completed tensor result. */
enum class TensorConversionRoute : std::uint8_t {
  binary64_to_binary32_direct_rne_v1,
  binary64_to_bfloat16_direct_rne_v1,
};

[[nodiscard]] std::string_view identifier(TensorConversionRoute route);

/** Complete atomic conversion result with explicit route disclosure. */
template <typename Element> class TensorConversionResult final {
public:
  TensorConversionResult(OwnedTensor<Element> destination,
                         TensorConversionRoute executed_route)
      : destination_(std::move(destination)), executed_route_(executed_route) {}

  [[nodiscard]] const OwnedTensor<Element> &destination() const & noexcept {
    return destination_;
  }
  [[nodiscard]] const OwnedTensor<Element> &destination() const && = delete;
  [[nodiscard]] TensorConversionRoute executed_route() const noexcept {
    return executed_route_;
  }
  [[nodiscard]] static constexpr std::size_t materialization_count() noexcept {
    return 0U;
  }

private:
  OwnedTensor<Element> destination_;
  TensorConversionRoute executed_route_;
};

/** Direct logical traversal from binary64 to a fresh binary32 tensor. */
[[nodiscard]] TensorConversionResult<float>
convert_tensor(const TensorView<double> &source, Binary32Bits route);

/** Direct logical traversal from binary64 to a fresh bfloat16 tensor. */
[[nodiscard]] TensorConversionResult<BFloat16>
convert_tensor(const TensorView<double> &source, BFloat16Bits route);

/** Validates every logical binary32 element without materializing its view. */
void validate_finite(const TensorView<float> &source);

} // namespace kamerton::dtypes
