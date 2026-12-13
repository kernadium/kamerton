#pragma once

#include <Kokkos_Core.hpp>

#include <cstdint>

namespace kamerton::kokkos::optimizer::device_program {

/** Closed device formula that reports non-finite resident parameters. */
template <typename Values, typename Status> struct ValidateFinite final {
  Values values;
  Status status;

  KOKKOS_INLINE_FUNCTION
  void operator()(std::uint64_t index) const {
    if (!Kokkos::isfinite(values(index))) {
      Kokkos::atomic_fetch_or(&status(), 1U);
    }
  }
};

} // namespace kamerton::kokkos::optimizer::device_program
