#pragma once

#include <string>
#include <string_view>

#include "capability/capability_witnesses.hpp"

namespace kamerton::kokkos::runner::detail {

/** Supplied installed registration, never synthesized from a device name. */
struct StrictScalarPredicateBinding final {
  std::string_view kind;
  std::string_view predicate_id;
  std::string_view evaluation_classification;
  std::string_view provider_route_id;
  std::string_view unsupported_reason_code;
};

struct StrictScalarEvidence final {
  std::string assessment_identity;
  JsonValue fields;
};

/** Join consumed fixture words to the independently executed host battery. */
void validate_strict_fixture_witnesses(
    const JsonObject &root,
    const determinism::StrictScalarWitnessResults &witnesses);

/** Composes the selected eight execution-scalar fields from owned observations,
 * actual producer/runtime identity and separately bound retained fixture.
 * Ordinary publication still requires an installed registration and full
 * capability roster/evidence/report joins. This does not activate a route. */
[[nodiscard]] StrictScalarEvidence compose_strict_scalar_evidence(
    const engine::detail::CapabilityAssessment &assessment,
    StrictScalarPredicateBinding registration, JsonValue device_key);

} // namespace kamerton::kokkos::runner::detail
