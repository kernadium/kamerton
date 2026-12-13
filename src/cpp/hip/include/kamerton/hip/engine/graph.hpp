#pragma once

#include <cstdint>
#include <variant>

#include "kamerton/dtypes/tensor.hpp"

namespace kamerton::hip::engine {

/** Immutable target storage selected by the configured loss. */
using GraphTarget =
    std::variant<dtypes::TensorView<float>, dtypes::TensorView<std::uint32_t>>;

/** Output-only ownership: no cache, parameter copies or backward authority. */
using GraphOutput = std::variant<dtypes::OwnedTensor<float>,
                                 dtypes::OwnedTensor<dtypes::BFloat16>>;

} // namespace kamerton::hip::engine
