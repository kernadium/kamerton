#pragma once

#include "kamerton/contracts/capability_snapshot.hpp"

namespace kamerton::kokkos::engine {

using contracts::CapabilitySnapshot;
using contracts::DataTypeCapability;

/** Reports only predicates proved for the selected live Kokkos/HIP context. */
[[nodiscard]] CapabilitySnapshot query_capabilities();

} // namespace kamerton::kokkos::engine
