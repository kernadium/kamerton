#include "kamerton/kokkos/engine/error.hpp"

namespace kamerton::kokkos::engine {

std::string_view identifier(EngineErrorCode code) {
  static constexpr auto names = std::to_array<std::string_view>({
      "invalid_parameter_generation_identity",
      "parameter_plan_mismatch",
      "extent_unrepresentable",
      "strict_scalar_semantics_unsupported",
      "normal_sampler_window_exhausted",
      "nonfinite_parameter",
      "allocation_failed",
      "invalid_batch_identity",
      "outstanding_activation_cache",
      "stale_or_missing_activation_cache",
      "graph_operation_refused",
      "gradient_inventory_mismatch",
      "invalid_state_sha256",
      "artifact_byte_count_mismatch",
      "state_configuration_mismatch",
      "resource_budget_overflow",
      "parameter_inventory_mismatch",
      "parameter_generation_mismatch",
      "tensorpack_refused",
      "unsupported_execution_profile",
      "runtime_failure",
      "parameter_fingerprint_mismatch",
  });
  return ::kamerton::configuration::enum_name<
      EngineErrorCode::parameter_fingerprint_mismatch>(code, names);
}

} // namespace kamerton::kokkos::engine
