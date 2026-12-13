#include "kamerton/kokkos/engine/capabilities.hpp"

#include <algorithm>
#include <array>
#include <string_view>
#include <utility>

#include "kamerton/contracts/element_data_type.hpp"
#include "kamerton/determinism/strict_scalar_math.hpp"

#include "capability_assessment.hpp"

namespace kamerton::kokkos::engine {

namespace detail {

CapabilityAssessment observe_capability_assessment() {
  return assess_runtime_capability(query_runtime_capability());
}

CapabilityAssessment
assess_runtime_capability(const RuntimeCapabilityObservation &runtime) {
  const auto witnesses = determinism::observe_strict_scalar_semantics();
  const bool scalar_semantics_supported = std::ranges::all_of(
      witnesses, &determinism::StrictScalarWitnessResult::passed);
  CapabilitySnapshot snapshot(
      scalar_semantics_supported,
      scalar_semantics_supported ? determinism::strict_scalar_provider_identity
                                 : std::string_view{},
      std::array<DataTypeCapability, 2U>{
          DataTypeCapability(contracts::ElementDataType::bfloat16,
                             {
                                 .type_present = runtime.bfloat16_type_answer(),
                             }),
          DataTypeCapability(contracts::ElementDataType::binary32,
                             {
                                 .type_present = runtime.binary32_type_answer(),
                             }),
      },
      true, false, false);
  return {
      .runtime = runtime,
      .scalar_witnesses = witnesses,
      .snapshot = std::move(snapshot),
  };
}

} // namespace detail

CapabilitySnapshot query_capabilities() {
  return detail::observe_capability_assessment().snapshot;
}

} // namespace kamerton::kokkos::engine
