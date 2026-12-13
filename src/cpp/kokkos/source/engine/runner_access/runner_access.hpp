#pragma once

#include "kamerton/kokkos/engine/engine.hpp"

namespace kamerton::kokkos::engine::detail {

/** Narrow engine-owned commit seam used only by the runner coordinator. */
class RunnerEngineAccess final {
public:
  /** A private registry/token over immutable device allocations. Candidate
   * updates replace allocations, so retaining handles never mutates or retires
   * the source owner's parameter/cache authority. No checkpoint I/O occurs. */
  [[nodiscard]] static InitializedEngine
  retain_source(const configuration::AdmittedConfiguration &configuration,
                const InitializedEngine &source);
  /** Internal training-owner prediction; ordinary weights-only admission stays
   * with the public ResidentPredictionOwner constructor. */
  [[nodiscard]] static ResidentPredictionOwner
  prepare_training_prediction(const InitializedEngine &source,
                              const backend::DeviceTensorView &input);
  static void adopt(InitializedEngine &engine,
                    ParameterRegistry parameter_registry) noexcept;
  static void discard_forward(InitializedEngine &engine) noexcept;
};

} // namespace kamerton::kokkos::engine::detail
