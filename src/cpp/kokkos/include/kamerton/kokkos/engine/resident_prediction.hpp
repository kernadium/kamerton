#pragma once

#include <cstdint>
#include <memory>

#include "kamerton/kokkos/engine/engine.hpp"

namespace kamerton::kokkos::engine {
namespace detail {
class ResidentPredictionAccess;
}

/** One fresh prediction allocation with a stable live storage identity.
 * The result must outlive its borrowed output views. Moving the result
 * preserves that identity; later predictions neither overwrite nor own this
 * allocation. */
class PredictionResult final {
public:
  ~PredictionResult();
  PredictionResult(const PredictionResult &) = delete;
  PredictionResult &operator=(const PredictionResult &) = delete;
  PredictionResult(PredictionResult &&) noexcept;
  PredictionResult &operator=(PredictionResult &&) noexcept;

  [[nodiscard]] GraphOutputView output() const &;
  [[nodiscard]] GraphOutputView output() const && = delete;

private:
  friend class ResidentPredictionOwner;
  friend class detail::ResidentPredictionAccess;
  class Implementation;
  explicit PredictionResult(std::unique_ptr<Implementation> implementation);
  std::unique_ptr<Implementation> implementation_;
};

/** Generation-bound weights-only owner, independent of the training loop.
 * FP32 allocations are retained immutably; BF16 weights are rounded once.
 * Updates/load/adoption retire the source generation. Predict then refuses
 * until adopt_weights atomically prepares an authenticated current generation.
 * Calls on one owner and its source must be serialized by the caller.
 * Predictions execute the ordinary
 * public Kokkos graph operations, retain no reverse authority, and return fresh
 * owning results; an earlier prediction survives later calls.
 * The loaded Kokkos context must outlive the owner and returned device views;
 * model, workload, compute format or context changes require a new owner.
 * Source destruction is safe: only owning handles/tokens are retained. */
class ResidentPredictionOwner final {
public:
  ResidentPredictionOwner(const InitializedEngine &weights,
                          const backend::DeviceTensorView &example);
  ~ResidentPredictionOwner();
  ResidentPredictionOwner(const ResidentPredictionOwner &) = delete;
  ResidentPredictionOwner &operator=(const ResidentPredictionOwner &) = delete;
  ResidentPredictionOwner(ResidentPredictionOwner &&) noexcept;
  ResidentPredictionOwner &operator=(ResidentPredictionOwner &&) noexcept;

  [[nodiscard]] PredictionResult
  predict(const backend::DeviceTensorView &input);
  void adopt_weights(const InitializedEngine &weights,
                     const backend::DeviceTensorView &example);
  /** Two distinct-identity input cycles, checked by real projection witnesses.
   */
  void observe_resident_forward_sequence(
      std::span<const backend::DeviceTensorView> inputs);
  [[nodiscard]] std::uint64_t completed_forward_count() const noexcept;

private:
  friend class detail::ResidentPredictionAccess;
  friend class detail::RunnerEngineAccess;
  ResidentPredictionOwner(const InitializedEngine &weights,
                          const backend::DeviceTensorView &example,
                          bool training_owner);
  class Implementation;
  std::unique_ptr<Implementation> implementation_;
};

} // namespace kamerton::kokkos::engine
