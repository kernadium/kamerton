#include "resident_prediction_public_consumer.hpp"

#include <optional>
#include <stdexcept>
#include <utility>

namespace kamerton::hip::engine::public_consumer {

GraphOutput
predict_sequence(const InitializedEngine &weights,
                 std::span<const dtypes::TensorView<float>> inputs) {
  if (inputs.empty()) {
    throw std::invalid_argument("public prediction consumer needs an input");
  }
  ResidentPredictionOwner owner(weights, inputs.front());
  std::optional<GraphOutput> output;
  std::uint64_t completed = 0U;
  for (const auto &input : inputs) {
    output.emplace(owner.predict(input));
    ++completed;
    if (owner.completed_forward_count() != completed) {
      throw std::runtime_error("public prediction completion count differs");
    }
  }
  if (!output.has_value()) {
    throw std::runtime_error("public prediction produced no output");
  }
  return std::move(*output);
}

} // namespace kamerton::hip::engine::public_consumer
