#include "kamerton/hip/engine/resident_prediction.hpp"

#include <utility>

#include "device_graph_request.hpp"
#include "residual_graph_inference.hpp"

namespace kamerton::hip::engine {

class ResidentPredictionOwner::State final {
public:
  configuration::ExecutionConfiguration execution;
  backend::DeviceResidentInferenceOwner owner;
  std::shared_ptr<const InitializedEngine::ParameterRevision> source_revision;
  std::uint64_t prepared_revision;

  State(const InitializedEngine &weights,
        const dtypes::TensorView<float> &input,
        std::span<const backend::DeviceResidualBlockParameters> blocks,
        std::shared_ptr<const InitializedEngine::ParameterRevision> revision)
      : execution(weights.execution_configuration()),
        owner(backend::detail::device_graph(weights, input, blocks), execution),
        source_revision(std::move(revision)),
        prepared_revision(source_revision->value) {}
};

ResidentPredictionOwner::ResidentPredictionOwner(
    const InitializedEngine &weights,
    const dtypes::TensorView<float> &input_shape) {
  if (!weights.parameter_revision_) {
    throw EngineError(EngineErrorCode::parameter_generation_mismatch,
                      "resident prediction refuses a moved-from engine");
  }
  const auto blocks = backend::detail::device_blocks(weights);
  state_ = std::make_unique<State>(weights, input_shape, blocks,
                                   weights.parameter_revision_);
}

void ResidentPredictionOwner::adopt_weights(
    const InitializedEngine &weights,
    const dtypes::TensorView<float> &input_shape) {
  ResidentPredictionOwner candidate(weights, input_shape);
  state_.swap(candidate.state_);
}

ResidentPredictionOwner::~ResidentPredictionOwner() = default;
ResidentPredictionOwner::ResidentPredictionOwner(
    ResidentPredictionOwner &&) noexcept = default;
ResidentPredictionOwner &ResidentPredictionOwner::operator=(
    ResidentPredictionOwner &&) noexcept = default;

GraphOutput
ResidentPredictionOwner::predict(const dtypes::TensorView<float> &input) {
  if (!state_) {
    throw EngineError(EngineErrorCode::graph_operation_refused,
                      "resident prediction owner was moved from");
  }
  if (state_->source_revision->retired ||
      state_->source_revision->value != state_->prepared_revision) {
    throw EngineError(
        EngineErrorCode::parameter_generation_mismatch,
        "resident prediction generation is stale; adopt_weights is required");
  }
  auto result = state_->owner.predict(input);
  return backend::detail::publish_device_compute(std::move(result.output),
                                                 state_->execution);
}

std::uint64_t
ResidentPredictionOwner::completed_forward_count() const noexcept {
  return state_ ? state_->owner.completed_forward_count() : 0U;
}

void ResidentPredictionOwner::observe_resident_forward_sequence(
    std::span<const dtypes::TensorView<float>> inputs) {
  if (inputs.size() != 2U || inputs[0].descriptor().storage_identity() ==
                                 inputs[1].descriptor().storage_identity()) {
    throw EngineError(EngineErrorCode::graph_operation_refused,
                      "resident capability probe requires two distinct inputs");
  }
  for (std::size_t cycle = 0U; cycle < 2U; ++cycle) {
    for (const auto &input : inputs) {
      static_cast<void>(predict(input));
    }
  }
}

} // namespace kamerton::hip::engine
