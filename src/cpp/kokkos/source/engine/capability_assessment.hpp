#pragma once

#include "kamerton/determinism/strict_scalar_math.hpp"
#include "kamerton/kokkos/engine/capabilities.hpp"
#include "runtime_capability.hpp"

namespace kamerton::kokkos::engine::detail {

/** Engine-owned observations retained for truthful evidence composition. This
 * is not a registered protocol result and owns no synthetic evidence identity.
 */
struct CapabilityAssessment final {
  RuntimeCapabilityObservation runtime;
  determinism::StrictScalarWitnessResults scalar_witnesses{};
  CapabilitySnapshot snapshot;
};

[[nodiscard]] CapabilityAssessment observe_capability_assessment();
/** Project a successful query, including an absent target identity, without
 * changing its refusal into a runtime failure. Query exceptions propagate. */
[[nodiscard]] CapabilityAssessment
assess_runtime_capability(const RuntimeCapabilityObservation &runtime);

} // namespace kamerton::kokkos::engine::detail
