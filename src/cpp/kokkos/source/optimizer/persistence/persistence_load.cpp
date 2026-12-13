#include "kamerton/kokkos/optimizer/persistence.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <new>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../optimizer_internal.hpp"
#include "kamerton/configuration/optimizer_state_compatibility.hpp"
#include "kamerton/kokkos/tensorpack/tensorpack.hpp"
#include "kamerton/tensorpack/serialization.hpp"
#include "persistence_internal.hpp"

namespace kamerton::kokkos::optimizer::inline checkpoint_internal {
namespace {
[[nodiscard]] OptimizerTensorView
upload_record(const engine::ParameterRegistryEntry &anchor,
              const shared_tensorpack::TensorRecord &record,
              const ::kamerton::configuration::TensorShape &shape,
              std::string_view label, Binary32StateRole role) {
  require_valid_binary32(record.payload(), role);
  return detail::upload_authenticated_state_view(
      anchor, shape, contracts::ElementDataType::binary32, record.payload(),
      detail::StateTransferPurpose::checkpoint, label);
}

[[nodiscard]] Q8MomentStorage
upload_q8_moment(const engine::ParameterRegistryEntry &anchor,
                 const shared_tensorpack::TensorPack &pack,
                 OptimizerMomentKind kind) {
  const std::string code_name =
      q8_moment_name(anchor.canonical_name(), kind, Q8MomentComponent::code);
  const std::string scale_name =
      q8_moment_name(anchor.canonical_name(), kind, Q8MomentComponent::scale);
  const std::uint64_t block_count = detail::q8_block_count(anchor.shape());
  const ::kamerton::configuration::TensorShape scale_shape(
      std::array<std::uint64_t, 1U>{block_count});
  const shared_tensorpack::TensorRecord *code = pack.find(code_name);
  const shared_tensorpack::TensorRecord *scale = pack.find(scale_name);
  require_record(code, dtypes::ElementDataType::unsigned8,
                 anchor.shape().dimensions());
  require_record(scale, dtypes::ElementDataType::binary32,
                 scale_shape.dimensions());
  require_valid_q8(code->payload(), scale->payload(), kind,
                   anchor.shape().checked_element_count());
  return detail::OptimizerStateBuilder::q8(
      detail::upload_authenticated_state_view(
          anchor, anchor.shape(), contracts::ElementDataType::unsigned8,
          code->payload(), detail::StateTransferPurpose::checkpoint, code_name),
      upload_record(anchor, *scale, scale_shape, scale_name,
                    Binary32StateRole::q8_scale),
      anchor.shape());
}
std::vector<OptimizerParameterState>
load_parameter_states(const configuration::OptimizerConfiguration &optimizer,
                      const engine::ParameterRegistry &parameters,
                      const shared_tensorpack::TensorPack &pack) {
  std::vector<OptimizerParameterState> parameter_states;
  parameter_states.reserve(parameters.entries().size());
  for (const engine::ParameterRegistryEntry &parameter : parameters.entries()) {
    if (detail::q8_eligible(optimizer.optimizer_variant(),
                            parameter.descriptor())) {
      parameter_states.push_back(detail::OptimizerStateBuilder::parameter(
          parameter.canonical_name(), parameter.shape(),
          upload_q8_moment(parameter, pack, OptimizerMomentKind::first),
          upload_q8_moment(parameter, pack, OptimizerMomentKind::second)));
      continue;
    }
    const std::string first_name =
        moment_name(parameter.canonical_name(), OptimizerMomentKind::first);
    const std::string second_name =
        moment_name(parameter.canonical_name(), OptimizerMomentKind::second);
    const shared_tensorpack::TensorRecord *first = pack.find(first_name);
    const shared_tensorpack::TensorRecord *second = pack.find(second_name);
    require_record(first, dtypes::ElementDataType::binary32,
                   parameter.shape().dimensions());
    require_record(second, dtypes::ElementDataType::binary32,
                   parameter.shape().dimensions());
    parameter_states.push_back(detail::OptimizerStateBuilder::parameter(
        parameter.canonical_name(), parameter.shape(),
        upload_record(parameter, *first, parameter.shape(), first_name,
                      Binary32StateRole::first_moment),
        upload_record(parameter, *second, parameter.shape(), second_name,
                      Binary32StateRole::second_moment)));
  }
  return parameter_states;
}
} // namespace
[[nodiscard]] OptimizerState
execute_load(const configuration::AdmittedConfiguration &configuration,
             const engine::ParameterRegistry &parameters,
             std::span<const std::byte> bytes,
             const OptimizerStateArtifact &artifact) {
  const configuration::OptimizerConfiguration &optimizer =
      require_optimizer(configuration);
  const configuration::ModelConfiguration &model =
      configuration.model_configuration();
  detail::validate_parameter_registry(model, parameters);
  if (bytes.size() != artifact.byte_count() ||
      !wire::sha256_equal(
          ::kamerton::configuration::optimizer_state_compatibility(
              configuration)
              .sha256(),
          artifact.compatibility_sha256()) ||
      parameters.generation_identity() !=
          artifact.parameter_generation_identity() ||
      optimizer.optimizer_variant() != artifact.optimizer_variant()) {
    throw OptimizerError(OptimizerErrorCode::artifact_mismatch,
                         "optimizer-state artifact authority changed");
  }

  const shared_tensorpack::ResourceBudget budget =
      resource_budget(model, optimizer);
  const shared_tensorpack::TensorPack pack =
      shared_tensorpack::read_tensor_pack(bytes, artifact.sha256(), budget);
  if (pack.records().size() != budget.maximum_tensor_count) {
    throw OptimizerError(OptimizerErrorCode::inventory_mismatch,
                         "optimizer-state TensorPack inventory changed");
  }
  const std::uint64_t update_count = read_update_count(pack);
  if (update_count != artifact.update_count()) {
    throw OptimizerError(OptimizerErrorCode::artifact_mismatch,
                         "optimizer-state update count authority changed");
  }

  auto parameter_states = load_parameter_states(optimizer, parameters, pack);

  const std::uint64_t cohort_count = detail::cohort_count(model);
  const ::kamerton::configuration::TensorShape cohort_shape(
      std::array<std::uint64_t, 1U>{cohort_count});
  const shared_tensorpack::TensorRecord *first_product =
      pack.find(first_product_name);
  const shared_tensorpack::TensorRecord *second_product =
      pack.find(second_product_name);
  require_record(first_product, dtypes::ElementDataType::binary32,
                 cohort_shape.dimensions());
  require_record(second_product, dtypes::ElementDataType::binary32,
                 cohort_shape.dimensions());
  const engine::ParameterRegistryEntry &anchor = parameters.entries().front();
  OptimizerState candidate = detail::OptimizerStateBuilder::state(
      optimizer.optimizer_variant(), std::move(parameter_states),
      detail::OptimizerStateBuilder::ages(
          upload_record(anchor, *first_product, cohort_shape,
                        first_product_name, Binary32StateRole::cohort_product),
          upload_record(anchor, *second_product, cohort_shape,
                        second_product_name, Binary32StateRole::cohort_product),
          update_count),
      engine::ParameterGenerationIdentity(
          parameters.generation_identity().value()));
  detail::validate_state_structure(model, optimizer, parameters, candidate);
  return candidate;
}
} // namespace kamerton::kokkos::optimizer::inline checkpoint_internal
