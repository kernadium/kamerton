#pragma once

#include <span>
#include <vector>

#include "kamerton/kokkos/configuration/parameter_shape_plan.hpp"
#include "kamerton/kokkos/engine/parameter_registry.hpp"

namespace kamerton::kokkos::engine::detail {

struct HostParameter final {
  configuration::ParameterShapeDescriptor descriptor;
  std::vector<float> values;
};

/** Derives the canonical generation identity from graph-ordered host values. */
[[nodiscard]] ParameterGenerationIdentity
fingerprint_host_parameters(std::span<const HostParameter> parameters);

/** Uploads one complete preauthenticated generation to fresh HIPSpace. */
[[nodiscard]] ParameterRegistry
materialize_parameter_registry(std::vector<HostParameter> parameters,
                               ParameterGenerationIdentity generation_identity);

} // namespace kamerton::kokkos::engine::detail
