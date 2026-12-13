#pragma once

#include "kamerton/contracts/protocol/json.hpp"

namespace kamerton::kokkos::runner::detail {

/** Source-property projection over the two exact Kokkos execution routes.
 * Ordinary train keeps its per-step state resident. This implementation status
 * is not numerical, benchmark or publication qualification. */
[[nodiscard]] contracts::protocol::detail::JsonValue
proposed_training_state_residency();

} // namespace kamerton::kokkos::runner::detail
