#pragma once

#include <Kokkos_Half.hpp>
#include <Kokkos_Macros.hpp>

#include <type_traits>

#include "kamerton/kokkos/backend/device_compute_element.hpp"

namespace kamerton::kokkos::backend::detail {

/** BF16 payloads occupy 16-bit Kokkos::Experimental::bhalf_t storage;
 * arithmetic operands are exact FP32. */
template <DeviceComputeElement Element>
KOKKOS_INLINE_FUNCTION float compute_value(Element value) noexcept {
  if constexpr (std::is_same_v<Element, float>) {
    return value;
  } else {
    return Kokkos::Experimental::cast_from_bhalf<float>(value);
  }
}

/** One round-to-nearest-even conversion at the named output store
 * (NUMERICS-001 mode_table.bf16.round_out) through Kokkos bhalf_t. */
template <DeviceComputeElement Element>
KOKKOS_INLINE_FUNCTION Element stored_value(float value) noexcept {
  if constexpr (std::is_same_v<Element, float>) {
    return value;
  } else {
    return Kokkos::Experimental::cast_to_bhalf(value);
  }
}

} // namespace kamerton::kokkos::backend::detail
