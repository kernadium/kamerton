#include "kamerton/optimizer/representation/neuron_reset_artifact.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "kamerton/configuration/parameter_shape_plan.hpp"
#include "kamerton/configuration/semantic_versions.hpp"
#include "kamerton/tensorpack/serialization.hpp"

namespace kamerton::optimizer::representation {
namespace {

namespace reset_contract = ::kamerton::contracts::optimizer_reset;
namespace wire = ::kamerton::tensorpack::serialization;

[[nodiscard]] std::uint64_t
expected_cohort_ordinal(const configuration::ModelConfiguration &model,
                        const reset_contract::Coordinate &coordinate) noexcept {
  const auto model_width = static_cast<std::uint64_t>(model.model_width());
  const auto intermediate_width =
      static_cast<std::uint64_t>(model.intermediate_width());
  const auto group_width = model_width + intermediate_width;
  return model_width + (coordinate.block_number * group_width) + model_width +
         coordinate.intermediate_index;
}

[[nodiscard]] std::vector<float>
decode_tensor(const reset_contract::TensorMaterial &material,
              const reset_contract::TensorMaterialExpectation &expected) {
  return authenticate_tensor_material(
      {
          .parameter_name = material.parameter_name,
          .axis = material.axis,
          .fixed_index = material.fixed_index,
          .extent = material.extent,
          .payload = material.payload,
          .payload_sha256 = material.payload_sha256,
      },
      expected);
}

[[nodiscard]] reset_contract::AuthenticatedSlice
decode_slice(const configuration::ModelConfiguration &model,
             const reset_contract::Selection &expected,
             const reset_contract::SliceMaterial &material) {
  if (material.selection != expected) {
    throw ArtifactError(ArtifactErrorCode::invalid_artifact,
                        "reset provider selection echo changed");
  }
  const auto &coordinate = expected.coordinate;
  const std::string prefix =
      configuration::format_graph_block_prefix(coordinate.block_number, [] {
        return ArtifactError(ArtifactErrorCode::invalid_artifact,
                             "block number cannot be rendered");
      });
  const auto width = static_cast<std::uint64_t>(model.model_width());
  return {
      .selection = expected,
      .up_projection_row =
          decode_tensor(material.up_projection_row,
                        {
                            .parameter_name = prefix + "up_projection.weight",
                            .axis = reset_contract::TensorAxis::row,
                            .fixed_index = coordinate.intermediate_index,
                            .extent = width,
                        }),
      .gate_projection_row =
          decode_tensor(material.gate_projection_row,
                        {
                            .parameter_name = prefix + "gate_projection.weight",
                            .axis = reset_contract::TensorAxis::row,
                            .fixed_index = coordinate.intermediate_index,
                            .extent = width,
                        }),
      .down_projection_column =
          decode_tensor(material.down_projection_column,
                        {
                            .parameter_name = prefix + "down_projection.weight",
                            .axis = reset_contract::TensorAxis::column,
                            .fixed_index = coordinate.intermediate_index,
                            .extent = width,
                        }),
  };
}

} // namespace

void validate_reset_material_request(
    const configuration::ModelConfiguration &model,
    const reset_contract::MaterialRequest &request) {
  if (request.configuration_identity !=
          reset_contract::configuration_identity ||
      !wire::is_lowercase_sha256(request.configuration_sha256) ||
      !wire::is_lowercase_sha256(request.current_parameter_generation_id) ||
      !wire::is_lowercase_sha256(
          request.initialization_lineage_identity_sha256) ||
      request.prng_semantics_id !=
          configuration::optimizer_reset_prng_semantics_id() ||
      request.selections.empty()) {
    throw ArtifactError(ArtifactErrorCode::invalid_artifact,
                        "reset material request authority changed");
  }
  const auto block_count = static_cast<std::uint64_t>(model.block_count());
  const auto intermediate_width =
      static_cast<std::uint64_t>(model.intermediate_width());
  for (std::size_t index = 0U; index < request.selections.size(); ++index) {
    const auto &selection = request.selections[index];
    const auto &coordinate = selection.coordinate;
    if (coordinate.block_number >= block_count ||
        coordinate.intermediate_index >= intermediate_width ||
        selection.update_cohort_ordinal !=
            expected_cohort_ordinal(model, coordinate) ||
        selection.neuron_reset_generation == 0U ||
        selection.neuron_reset_generation >
            reset_contract::maximum_neuron_reset_generation ||
        (index != 0U &&
         !(request.selections[index - 1U].coordinate < coordinate))) {
      throw ArtifactError(ArtifactErrorCode::invalid_artifact,
                          "reset material selection changed");
    }
  }
}

std::vector<reset_contract::AuthenticatedSlice>
authenticate_reset_material(const configuration::ModelConfiguration &model,
                            const reset_contract::MaterialRequest &expected,
                            const reset_contract::MaterialResult &result) {
  validate_reset_material_request(model, expected);
  if (result.request != expected ||
      result.provider_identity != reset_contract::material_provider_identity ||
      result.seed_identity != expected.parameter_seed_identity ||
      result.route_identity != reset_contract::material_route_identity ||
      !wire::sha256_equal(result.initialization_lineage_identity_sha256,
                          expected.initialization_lineage_identity_sha256) ||
      result.slices.size() != expected.selections.size()) {
    throw ArtifactError(ArtifactErrorCode::invalid_artifact,
                        "reset material provider binding changed");
  }
  std::vector<reset_contract::AuthenticatedSlice> decoded;
  decoded.reserve(result.slices.size());
  for (std::size_t index = 0U; index < result.slices.size(); ++index) {
    decoded.push_back(
        decode_slice(model, expected.selections[index], result.slices[index]));
  }
  return decoded;
}

} // namespace kamerton::optimizer::representation
