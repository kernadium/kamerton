#pragma once

#include <cstdint>
#include <memory>
#include <span>

#include "kamerton/hip/engine/graph.hpp"

namespace kamerton::hip::engine {

class InitializedEngine;

/** Immutable device-weight snapshot, linked from the HIP device library.
 * Construction uploads weights once. Predict executes every call freshly,
 * observes final GPU completion and returns its actual output. No optimizer,
 * gradients or backward activation cache are owned. Forward device scratch is
 * prepared once. Per-call input transfer and output readback remain. Calls
 * on one owner and its source must be serialized by its caller. External
 * train/load/adopt transitions invalidate this snapshot; predict then refuses
 * until adopt_weights atomically prepares the new generation. This owner has
 * no managed training loop. A future managed loop must refresh automatically.
 * Source destruction is safe; no constructor-engine pointer is retained. */
class ResidentPredictionOwner final {
public:
  ResidentPredictionOwner(const InitializedEngine &weights,
                          const dtypes::TensorView<float> &input_shape);
  ~ResidentPredictionOwner();
  ResidentPredictionOwner(const ResidentPredictionOwner &) = delete;
  ResidentPredictionOwner &operator=(const ResidentPredictionOwner &) = delete;
  ResidentPredictionOwner(ResidentPredictionOwner &&) noexcept;
  ResidentPredictionOwner &operator=(ResidentPredictionOwner &&) noexcept;

  [[nodiscard]] GraphOutput predict(const dtypes::TensorView<float> &input);
  /** Execute two distinct-input cycles through predict's actual launch witness.
   * This is capability observation only, never conformance or performance. */
  void observe_resident_forward_sequence(
      std::span<const dtypes::TensorView<float>> inputs);
  /** Reprepare an explicitly supplied authenticated external generation. */
  void adopt_weights(const InitializedEngine &weights,
                     const dtypes::TensorView<float> &input_shape);
  [[nodiscard]] std::uint64_t completed_forward_count() const noexcept;

private:
  class State;
  std::unique_ptr<State> state_;
};

} // namespace kamerton::hip::engine
