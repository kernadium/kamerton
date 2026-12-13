#include "kamerton/optimizer/representation/neuron_reset_artifact.hpp"
#include "reset_internal.hpp"

#include <vector>

#include "../optimizer_internal.hpp"

namespace kamerton::hip::optimizer::detail {
namespace {

namespace artifact = ::kamerton::optimizer::representation;

[[noreturn]] void rethrow_artifact_error(const artifact::ArtifactError &error) {
  throw OptimizerError(
      error.code() == artifact::ArtifactErrorCode::extent_unrepresentable
          ? OptimizerErrorCode::extent_unrepresentable
          : OptimizerErrorCode::invalid_reset_request,
      error.what());
}

} // namespace

std::vector<AuthenticatedResetSlice>
authenticate_reset_material(const configuration::ModelConfiguration &model,
                            const OptimizerResetMaterialRequest &request,
                            const OptimizerResetMaterialResult &result) {
  try {
    return artifact::authenticate_reset_material(model, request, result);
  } catch (const artifact::ArtifactError &error) {
    rethrow_artifact_error(error);
  }
}

void validate_reset_material_request(
    const configuration::ModelConfiguration &model,
    const OptimizerResetMaterialRequest &request) {
  try {
    artifact::validate_reset_material_request(model, request);
  } catch (const artifact::ArtifactError &error) {
    rethrow_artifact_error(error);
  }
}

} // namespace kamerton::hip::optimizer::detail
