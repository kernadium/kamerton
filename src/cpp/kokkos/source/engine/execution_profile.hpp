#pragma once

#include "kamerton/kokkos/configuration/configuration.hpp"
#include "kamerton/kokkos/engine/error.hpp"

namespace kamerton::kokkos::engine::detail {

inline void require_graph_execution(
    const configuration::ExecutionConfiguration &execution) {
  ::kamerton::configuration::require_fp32_master_graph_profile(
      execution, std::optional<configuration::NumericDataType>{}, [] {
        return EngineError(EngineErrorCode::graph_operation_refused,
                           "Kokkos graph requires FP32 or BF16 compute and "
                           "storage with FP32 masters and accumulation");
      });
}

} // namespace kamerton::kokkos::engine::detail
