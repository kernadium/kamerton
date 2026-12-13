#pragma once

#include <Kokkos_Half.hpp>

#include <type_traits>

namespace kamerton::kokkos::backend {

/** Real 16-bit Kokkos BF16 storage/compute type (never float-backed). */
using DeviceBFloat16 = Kokkos::Experimental::bhalf_t;

static_assert(!KOKKOS_BHALF_T_IS_FLOAT,
              "Kokkos bhalf_t must not fall back to binary32 float");
static_assert(!std::is_same_v<DeviceBFloat16, float>,
              "Kokkos bhalf_t must remain distinct from float");
static_assert(sizeof(DeviceBFloat16) == 2U,
              "Kokkos bhalf_t storage width must be 16 bits");
static_assert(alignof(DeviceBFloat16) == 2U,
              "Kokkos bhalf_t alignment must be 2 bytes");
static_assert(std::is_trivially_copyable_v<DeviceBFloat16>,
              "Kokkos bhalf_t must be trivially copyable for wire bit-casting");

template <typename Element>
concept DeviceComputeElement =
    std::is_same_v<Element, float> || std::is_same_v<Element, DeviceBFloat16>;

} // namespace kamerton::kokkos::backend
