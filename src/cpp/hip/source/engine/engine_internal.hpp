#pragma once

#include <cstddef>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

#include "kamerton/configuration/configuration.hpp"
#include "kamerton/dtypes/tensor.hpp"
#include "kamerton/hip/engine/gradient_registry.hpp"
#include "kamerton/hip/engine/materialization_capacity.hpp"
#include "kamerton/hip/engine/parameter_registry.hpp"

namespace kamerton::hip::engine {
class InitializedEngine;
}

namespace kamerton::hip::engine::detail {

[[nodiscard]] ParameterRegistry initialize_parameter_registry(
    const configuration::ModelConfiguration &model_configuration,
    const configuration::AuthenticatedInitializationInput &initialization,
    const std::optional<capacity::MaterializationLimit> &limit);

class GradientRegistryBuilder final {
public:
  [[nodiscard]] static GradientRegistry
  build(const ParameterRegistry &parameters,
        std::vector<GradientRegistryEntry> entries);
  [[nodiscard]] static GradientRegistryEntry
  entry(std::string canonical_name, dtypes::OwnedTensor<float> tensor);
};

[[nodiscard]] std::vector<float>
decode_finite_record_values(std::span<const std::byte> payload,
                            std::size_t expected_elements,
                            std::type_identity<float> /*element_tag*/);

[[nodiscard]] std::vector<dtypes::BFloat16> decode_finite_record_values(
    std::span<const std::byte> payload, std::size_t expected_elements,
    std::type_identity<dtypes::BFloat16> /*element_tag*/);

} // namespace kamerton::hip::engine::detail
