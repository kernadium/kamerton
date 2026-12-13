#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "kamerton/configuration/tensor_shape.hpp"
#include "kamerton/dtypes/finite_validation.hpp"
#include "kamerton/dtypes/tensor.hpp"
#include "nonfinite_device_status.hpp"

namespace kamerton::hip::backend::detail {

struct PredictionReadbackBuffers final {
  std::span<float> output;
  std::span<std::uint32_t> projection_status;
  std::span<std::uint32_t> block_status;
  std::span<std::uint32_t> final_status;
  std::span<std::uint32_t> output_status;
};

/** Single shipping prediction readback, synchronization, and nonfinite-status
 * validation sequence shared by HipDeviceExecutor::graph_output_resident and
 * host-side delayed-completion session controls. */
template <typename ReadbackPort>
[[nodiscard]] inline dtypes::OwnedTensor<float> complete_prediction_readback(
    const ::kamerton::configuration::TensorShape &shape,
    std::size_t block_count, ReadbackPort port) {
  const std::uint64_t element_count = shape.checked_element_count();
  if (element_count == 0U ||
      element_count >
          static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    throw std::length_error("resident prediction output extent exceeds size_t");
  }
  std::vector<float> output(static_cast<std::size_t>(element_count));
  std::array<std::uint32_t, 1U> projection_status{};
  std::array<std::uint32_t, 1U> final_status{};
  std::array<std::uint32_t, 1U> output_status{};
  std::vector<std::uint32_t> block_status(block_count);
  port.enqueue_download(PredictionReadbackBuffers{
      .output = output,
      .projection_status = projection_status,
      .block_status = block_status,
      .final_status = final_status,
      .output_status = output_status,
  });
  port.synchronize();
  require_clean_nonfinite_device_status(projection_status.front());
  require_clean_nonfinite_device_status(final_status.front());
  require_clean_nonfinite_device_status(output_status.front());
  for (const std::uint32_t status : block_status) {
    require_clean_nonfinite_device_status(status);
  }
  for (const float value : output) {
    dtypes::validate_finite(std::bit_cast<std::uint32_t>(value),
                            dtypes::Binary32Bits{});
  }
  return dtypes::OwnedTensor<float>(std::move(output), shape);
}

} // namespace kamerton::hip::backend::detail
