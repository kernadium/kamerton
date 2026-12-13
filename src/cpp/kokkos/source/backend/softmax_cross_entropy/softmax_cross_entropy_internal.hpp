#pragma once

#include <cstdint>
#include <string_view>

#include "../backend_execution_internal.hpp"

namespace kamerton::kokkos::backend::detail {

// derived: the bit above DeviceStatusBit's input (1) and arithmetic (2)
// non-finite bits, so one status word separates a class-index refusal from a
// non-finite value; it must stay disjoint from both.
inline constexpr std::uint32_t class_index_out_of_range_status = 4U;

KOKKOS_INLINE_FUNCTION
void record_class_index_status(std::uint32_t selected_class,
                               std::uint64_t output_width,
                               const DeviceStatusStorage &status) {
  if (static_cast<std::uint64_t>(selected_class) >= output_width) {
    Kokkos::atomic_fetch_or(&status(), class_index_out_of_range_status);
  }
}

inline void require_softmax_status(std::uint32_t status,
                                   std::string_view operation) {
  if ((status & class_index_out_of_range_status) != 0U) {
    throw DeviceError(DeviceErrorCode::class_index_out_of_range,
                      "softmax-cross-entropy class index is out of range");
  }
  require_clean_status(status, operation);
}

} // namespace kamerton::kokkos::backend::detail
