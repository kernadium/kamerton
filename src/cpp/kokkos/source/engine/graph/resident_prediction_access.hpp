#pragma once

#include "kamerton/kokkos/engine/resident_prediction.hpp"

namespace kamerton::kokkos::engine::detail {

/** Internal negative controls and direct ownership assertions; no wire knobs.
 */
class ResidentPredictionAccess final {
public:
  static void inject_cached_return_once(ResidentPredictionOwner &owner,
                                        const PredictionResult &cached);
  [[nodiscard]] static contracts::StorageIdentity
  owned_output_identity(const PredictionResult &result);
  [[nodiscard]] static const void *
  compute_weight_data(const ResidentPredictionOwner &owner,
                      std::string_view name);
};

} // namespace kamerton::kokkos::engine::detail
