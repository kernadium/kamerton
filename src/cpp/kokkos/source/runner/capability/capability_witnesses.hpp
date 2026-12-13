#pragma once

#include "../../engine/capability_assessment.hpp"
#include "../application/application_internal.hpp"

namespace kamerton::kokkos::runner::detail {

/** Engine-owned value serialization only. The caller must compose actual
 * registered device/producer/fixture/predicate bindings before publication;
 * this value is not an outer capabilities, inspect or selftest result. */
[[nodiscard]] JsonValue capability_witness_results(
    const engine::detail::CapabilityAssessment &assessment);

[[nodiscard]] JsonValue device_store_add_witness_results(
    const engine::detail::CapabilityAssessment &assessment);

} // namespace kamerton::kokkos::runner::detail
