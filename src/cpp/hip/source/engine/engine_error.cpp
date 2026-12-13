#include "kamerton/hip/engine/engine_error.hpp"

namespace kamerton::hip::engine {

std::string_view identifier(EngineErrorCode code) {
  static constexpr auto names = std::to_array<std::string_view>({
      "strict_scalar_semantics_unsupported",
      "extent_unrepresentable",
      "allocation_failed",
      "normal_sampler_window_exhausted",
      "nonfinite_parameter",
      "parameter_plan_mismatch",
      "invalid_parameter_generation_identity",
      "invalid_state_sha256",
      "artifact_byte_count_mismatch",
      "resource_budget_overflow",
      "parameter_inventory_mismatch",
      "parameter_generation_mismatch",
      "tensorpack_refused",
      "invalid_batch_identity",
      "outstanding_activation_cache",
      "stale_or_missing_activation_cache",
      "target_mismatch",
      "graph_operation_refused",
      "gradient_inventory_mismatch",
  });
  return configuration::enum_name<EngineErrorCode::gradient_inventory_mismatch>(
      code, names);
}

} // namespace kamerton::hip::engine
