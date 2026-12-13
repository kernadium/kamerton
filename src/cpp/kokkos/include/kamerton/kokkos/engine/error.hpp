#pragma once

#include <cstdint>
#include <string_view>

#include "kamerton/kokkos/configuration/parameter_shape_plan.hpp"

namespace kamerton::kokkos::engine {

enum class EngineErrorCode : std::uint8_t {
  invalid_parameter_generation_identity,
  parameter_plan_mismatch,
  extent_unrepresentable,
  strict_scalar_semantics_unsupported,
  normal_sampler_window_exhausted,
  nonfinite_parameter,
  allocation_failed,
  invalid_batch_identity,
  outstanding_activation_cache,
  stale_or_missing_activation_cache,
  graph_operation_refused,
  gradient_inventory_mismatch,
  invalid_state_sha256,
  artifact_byte_count_mismatch,
  state_configuration_mismatch,
  resource_budget_overflow,
  parameter_inventory_mismatch,
  parameter_generation_mismatch,
  tensorpack_refused,
  unsupported_execution_profile,
  runtime_failure,
  parameter_fingerprint_mismatch,
};

[[nodiscard]] std::string_view identifier(EngineErrorCode code);

using EngineError =
    ::kamerton::configuration::BasicCodedError<EngineErrorCode, identifier>;

} // namespace kamerton::kokkos::engine
