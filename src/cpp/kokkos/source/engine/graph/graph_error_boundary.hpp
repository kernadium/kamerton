#pragma once

#include <exception>
#include <utility>

#include "../engine_internal.hpp"
#include "kamerton/kokkos/backend/device_tensor.hpp"
#include "kamerton/kokkos/engine/error.hpp"

namespace kamerton::kokkos::engine::detail {

/** Ordinary and resident graph entry points retain the same error identities.
 */
template <typename Operation>
decltype(auto) graph_error_boundary(Operation operation) {
  try {
    return engine_allocation_boundary("Kokkos graph", std::move(operation));
  } catch (const EngineError &) {
    throw;
  } catch (const backend::DeviceError &) {
    throw;
  } catch (const std::exception &error) {
    throw EngineError(EngineErrorCode::graph_operation_refused, error.what());
  }
}

} // namespace kamerton::kokkos::engine::detail
