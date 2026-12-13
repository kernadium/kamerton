#pragma once

#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../../source/engine/graph/graph_internal.hpp"
#include "../backend/kokkos_device_test_support.hpp"

namespace kamerton::kokkos::optimizer::test_support {

/** Builds a GradientRegistry populated per parameter from `fill_parameter`. */
template <typename FillParameter>
[[nodiscard]] inline engine::GradientRegistry make_gradient_registry(
    const configuration::ModelConfiguration &model,
    const engine::ParameterRegistry &parameters, std::string_view label_suffix,
    std::string batch_identity, FillParameter &&fill_parameter) {
  std::vector<engine::GradientRegistryEntry> entries;
  entries.reserve(parameters.entries().size());
  for (const engine::ParameterRegistryEntry &entry : parameters.entries()) {
    const std::size_t extent =
        static_cast<std::size_t>(entry.shape().checked_element_count());
    const std::vector<float> values = fill_parameter(entry, extent);
    entries.push_back(engine::detail::GradientRegistryBuilder::entry(
        entry.canonical_name(),
        backend::test_support::upload(std::span<const float>(values),
                                      entry.canonical_name() +
                                          std::string(label_suffix)),
        entry.shape()));
  }
  return engine::detail::GradientRegistryBuilder::registry(
      std::move(entries),
      engine::ParameterGenerationIdentity(
          parameters.generation_identity().value()),
      std::move(batch_identity), model);
}

} // namespace kamerton::kokkos::optimizer::test_support
