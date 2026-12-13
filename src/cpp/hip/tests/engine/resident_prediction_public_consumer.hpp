#pragma once

#include <span>

#include "kamerton/hip/engine/engine.hpp"
#include "kamerton/hip/engine/resident_prediction.hpp"

namespace kamerton::hip::engine::public_consumer {

[[nodiscard]] GraphOutput
predict_sequence(const InitializedEngine &weights,
                 std::span<const dtypes::TensorView<float>> inputs);

} // namespace kamerton::hip::engine::public_consumer
