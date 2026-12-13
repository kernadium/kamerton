#include "neuron_reset_material.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../engine_internal.hpp"
#include "kamerton/cryptography/sha256.hpp"
#include "kamerton/determinism/normal_sampling.hpp"
#include "kamerton/determinism/stream_constants.hpp"
#include "kamerton/kokkos/configuration/parameter_shape_plan.hpp"
#include "kamerton/kokkos/engine/error.hpp"
#include "kamerton/random_number_generation/random_number_generation.hpp"
#include "kamerton/tensorpack/serialization.hpp"

namespace kamerton::kokkos::engine::detail {
namespace {

namespace reset_contract = ::kamerton::contracts::optimizer_reset;
namespace random = ::kamerton::random_number_generation;

constexpr std::uint64_t streams_per_matrix = 128U;
constexpr std::uint64_t neuron_reset_matrix_radix = 300'000'002U;
constexpr std::uint64_t maximum_matrix_ordinal = 300'000'000U;
constexpr std::uint64_t maximum_element_index = 4'611'686'014'132'420'608U;
constexpr std::uint32_t maximum_normal_attempts = 256U;

[[nodiscard]] std::uint64_t matrix_ordinal(std::uint64_t block,
                                           std::uint64_t offset) {
  if (block > (maximum_matrix_ordinal - offset) / 3U) {
    throw EngineError(EngineErrorCode::parameter_plan_mismatch,
                      "reset matrix ordinal is outside PRNG-001");
  }
  return 1U + (3U * block) + offset;
}

// Rule: bugprone-easily-swappable-parameters
// Reason: Reset addressing fixes seed, generation, matrix and element roles
// separately.
// Owner: CPP Kokkos
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
[[nodiscard]] float indexed_normal(std::uint64_t seed, std::uint32_t generation,
                                   std::uint64_t ordinal,
                                   std::uint64_t element_index) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  if (generation == 0U ||
      generation > reset_contract::maximum_neuron_reset_generation ||
      ordinal == 0U || ordinal > maximum_matrix_ordinal ||
      element_index > maximum_element_index) {
    throw EngineError(EngineErrorCode::parameter_plan_mismatch,
                      "reset normal address is outside PRNG-001");
  }
  const std::uint64_t generation_ordinal =
      (static_cast<std::uint64_t>(generation - 1U) *
       neuron_reset_matrix_radix) +
      ordinal;
  for (std::uint32_t attempt = 0U; attempt < maximum_normal_attempts;
       ++attempt) {
    const std::uint64_t stream_identity =
        determinism::stream_constants::neuron_reset_base +
        (generation_ordinal * streams_per_matrix) +
        static_cast<std::uint64_t>(attempt / 2U);
    if (stream_identity > determinism::stream_constants::neuron_reset_maximum) {
      throw EngineError(EngineErrorCode::parameter_plan_mismatch,
                        "reset normal stream is outside PRNG-001");
    }
    const std::uint8_t first_lane =
        (attempt % 2U) == 0U ? std::uint8_t{0U} : std::uint8_t{2U};
    const std::vector<std::uint32_t> words = random::generate_words(
        random::construct_stream(stream_identity, seed),
        random::WordOffset(element_index, first_lane), 2U);
    const auto candidate =
        determinism::polar_normal_candidate(words[0U], words[1U]);
    if (candidate.has_value()) {
      return *candidate;
    }
  }
  throw EngineError(EngineErrorCode::normal_sampler_window_exhausted,
                    "reset normal sampler exhausted its finite window");
}

template <typename Index>
// Rule: bugprone-easily-swappable-parameters
// Reason: Reset addressing distinguishes matrix ordinal from slice extent in
// the KATs.
// Owner: CPP Kokkos
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
[[nodiscard]] std::vector<float> materialize_values(
    const configuration::AuthenticatedInitializationInput &initialization,
    const reset_contract::Selection &selection, std::uint64_t ordinal,
    std::uint64_t extent, float scale, const Index &element_index) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  return detail::sample_scaled_normal_values(
      {
          .extent = extent,
          .extent_role = "reset slice extent",
          .scale = scale,
          .nonfinite_message = "reset material contains a nonfinite value",
      },
      [&](std::uint64_t index) {
        return indexed_normal(initialization.parameter_seed(),
                              selection.neuron_reset_generation, ordinal,
                              element_index(index));
      });
}

[[nodiscard]] reset_contract::TensorMaterial
tensor_material(std::string parameter_name, reset_contract::TensorAxis axis,
                std::uint64_t fixed_index, std::vector<float> values) {
  std::vector<std::byte> payload =
      ::kamerton::tensorpack::serialization::encode_little_endian_binary32(
          values);
  cryptography::Sha256 digest;
  digest.update(payload);
  return {
      .parameter_name = std::move(parameter_name),
      .axis = axis,
      .fixed_index = fixed_index,
      .extent = static_cast<std::uint64_t>(values.size()),
      .payload = std::move(payload),
      .payload_sha256 = digest.finalize_hex(),
  };
}

struct BlockWeightNames final {
  std::string up;
  std::string gate;
  std::string down;
};

[[nodiscard]] BlockWeightNames
names_for_block(const configuration::ModelConfiguration &model_configuration,
                std::uint64_t block) {
  BlockWeightNames names;
  for (const configuration::ParameterShapeDescriptor descriptor :
       configuration::plan_parameter_shapes(model_configuration)) {
    if (!descriptor.block_ordinal().has_value() ||
        *descriptor.block_ordinal() != block) {
      continue;
    }
    using enum configuration::GraphParameterRole;
    switch (descriptor.graph_role()) {
    case block_up_projection_weight:
      names.up = descriptor.name().canonical_name();
      break;
    case block_gate_projection_weight:
      names.gate = descriptor.name().canonical_name();
      break;
    case block_down_projection_weight:
      names.down = descriptor.name().canonical_name();
      break;
    default:
      break;
    }
  }
  if (names.up.empty() || names.gate.empty() || names.down.empty()) {
    throw EngineError(EngineErrorCode::parameter_plan_mismatch,
                      "reset block lacks its projection triple");
  }
  return names;
}

[[nodiscard]] reset_contract::SliceMaterial materialize_slice(
    const configuration::ModelConfiguration &model_configuration,
    const configuration::AuthenticatedInitializationInput &initialization,
    const reset_contract::Selection &selection) {
  const std::uint64_t block = selection.coordinate.block_number;
  const std::uint64_t intermediate = selection.coordinate.intermediate_index;
  const std::uint64_t width =
      static_cast<std::uint64_t>(model_configuration.model_width());
  const std::uint64_t intermediate_width =
      static_cast<std::uint64_t>(model_configuration.intermediate_width());
  const BlockWeightNames names = names_for_block(model_configuration, block);
  const auto row_index = [=](std::uint64_t model_index) {
    return (intermediate * width) + model_index;
  };
  const auto column_index = [=](std::uint64_t model_index) {
    return (model_index * intermediate_width) + intermediate;
  };
  const float up_gate_factor = detail::parameter_scale_for(
      model_configuration,
      configuration::GraphParameterRole::block_up_projection_weight);
  const float down_factor = detail::parameter_scale_for(
      model_configuration,
      configuration::GraphParameterRole::block_down_projection_weight);
  return {
      .selection = selection,
      .up_projection_row = tensor_material(
          names.up, reset_contract::TensorAxis::row, intermediate,
          materialize_values(initialization, selection,
                             matrix_ordinal(block, 0U), width, up_gate_factor,
                             row_index)),
      .gate_projection_row = tensor_material(
          names.gate, reset_contract::TensorAxis::row, intermediate,
          materialize_values(initialization, selection,
                             matrix_ordinal(block, 1U), width, up_gate_factor,
                             row_index)),
      .down_projection_column = tensor_material(
          names.down, reset_contract::TensorAxis::column, intermediate,
          materialize_values(initialization, selection,
                             matrix_ordinal(block, 2U), width, down_factor,
                             column_index)),
  };
}

} // namespace

std::vector<reset_contract::SliceMaterial> materialize_neuron_reset_slices(
    const configuration::ModelConfiguration &model_configuration,
    const configuration::AuthenticatedInitializationInput &initialization,
    std::span<const reset_contract::Selection> selections) {
  std::vector<reset_contract::SliceMaterial> materialized;
  materialized.reserve(selections.size());
  for (const reset_contract::Selection &selection : selections) {
    materialized.push_back(
        materialize_slice(model_configuration, initialization, selection));
  }
  return materialized;
}

} // namespace kamerton::kokkos::engine::detail
