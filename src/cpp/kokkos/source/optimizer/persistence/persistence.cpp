#include "kamerton/kokkos/optimizer/persistence.hpp"

#include <algorithm>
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
#include "kamerton/optimizer/representation/neuron_reset_artifact.hpp"
#include "kamerton/tensorpack/serialization.hpp"
#include "persistence_internal.hpp"

namespace kamerton::kokkos::optimizer {
namespace {
namespace reset_artifact = ::kamerton::optimizer::representation;
constexpr std::size_t maximum_checkpoint_member_bytes =
    std::size_t{16U} * 1024U * 1024U;

void validate_checkpoint_ledger(const configuration::ModelConfiguration &model,
                                const reset_contract::Ledger &ledger) {
  for (std::size_t index = 0U; index < ledger.entries.size(); ++index) {
    const auto &entry = ledger.entries[index];
    if (std::cmp_greater_equal(entry.coordinate.block_number,
                               model.block_count()) ||
        std::cmp_greater_equal(entry.coordinate.intermediate_index,
                               model.intermediate_width()) ||
        entry.neuron_reset_generation == 0U ||
        entry.neuron_reset_generation >
            reset_contract::maximum_neuron_reset_generation ||
        (index != 0U &&
         !(ledger.entries[index - 1U].coordinate < entry.coordinate))) {
      throw OptimizerError(OptimizerErrorCode::artifact_mismatch,
                           "checkpoint ledger is outside the live graph");
    }
  }
}

void require_checkpoint_member(
    std::span<const std::byte> bytes,
    std::uint64_t maximum_bytes = maximum_checkpoint_member_bytes) {
  if (bytes.empty() || bytes.size() > maximum_bytes) {
    throw OptimizerError(OptimizerErrorCode::artifact_mismatch,
                         "checkpoint member exceeds its closed extent");
  }
}
} // namespace
shared_tensorpack::ResourceBudget detail::optimizer_state_resource_budget(
    const configuration::AdmittedConfiguration &configuration) {
  return resource_budget(configuration.model_configuration(),
                         require_optimizer(configuration));
}

OptimizerStateArtifact::OptimizerStateArtifact(
    std::uint64_t byte_count, std::string sha256,
    std::string compatibility_sha256,
    engine::ParameterGenerationIdentity parameter_generation,
    configuration::OptimizerVariant optimizer_variant,
    std::uint64_t update_count)
    : byte_count_(byte_count), sha256_(std::move(sha256)),
      compatibility_sha256_(std::move(compatibility_sha256)),
      parameter_generation_(std::move(parameter_generation)),
      optimizer_variant_(optimizer_variant), update_count_(update_count) {
  if (byte_count_ == 0U || !wire::is_lowercase_sha256(sha256_) ||
      !wire::is_lowercase_sha256(compatibility_sha256_) ||
      (optimizer_variant_ != configuration::OptimizerVariant::adamw32 &&
       optimizer_variant_ !=
           configuration::OptimizerVariant::hybrid_blockwise_adamw8bit)) {
    throw OptimizerError(OptimizerErrorCode::artifact_mismatch,
                         "optimizer-state artifact identity is invalid");
  }
}

OptimizerStateDump::OptimizerStateDump(std::vector<std::byte> bytes,
                                       OptimizerStateArtifact artifact)
    : bytes_(std::move(bytes)), artifact_(std::move(artifact)) {}

OptimizerStateDump
dump_state(const configuration::AdmittedConfiguration &configuration,
           const engine::ParameterRegistry &parameter_registry,
           const OptimizerState &optimizer_state) {
  return checkpoint_persistence_boundary("optimizer-state dump", [&] {
    const configuration::OptimizerConfiguration &optimizer =
        require_optimizer(configuration);
    detail::validate_state_structure(configuration.model_configuration(),
                                     optimizer, parameter_registry,
                                     optimizer_state);
    const std::vector<shared_tensorpack::TensorRecord> records =
        records_from_state(optimizer_state);
    const shared_tensorpack::ResourceBudget budget =
        resource_budget(configuration.model_configuration(), optimizer);
    std::vector<std::byte> bytes =
        shared_tensorpack::write_tensor_pack(records, budget);
    OptimizerStateArtifact artifact(
        static_cast<std::uint64_t>(bytes.size()),
        shared_tensorpack::hash_tensor_pack(bytes),
        ::kamerton::configuration::optimizer_state_compatibility(configuration)
            .sha256(),
        engine::ParameterGenerationIdentity(
            parameter_registry.generation_identity().value()),
        optimizer_state.optimizer_variant(),
        optimizer_state.cohort_ages().update_count());
    return OptimizerStateDump(std::move(bytes), std::move(artifact));
  });
}

OptimizerState
load_state(const configuration::AdmittedConfiguration &configuration,
           const engine::ParameterRegistry &parameter_registry,
           std::span<const std::byte> bytes,
           const OptimizerStateArtifact &artifact) {
  return checkpoint_persistence_boundary("optimizer-state load", [&] {
    return execute_load(configuration, parameter_registry, bytes, artifact);
  });
}

OptimizerCheckpointDump
dump_checkpoint(const configuration::AdmittedConfiguration &configuration,
                const engine::ParameterRegistry &parameters,
                const OptimizerState &state,
                const NeuronResetLedgerState &ledger) {
  try {
    validate_checkpoint_ledger(configuration.model_configuration(),
                               ledger.ledger());
    const auto tensorpack = dump_state(configuration, parameters, state);
    require_checkpoint_member(
        tensorpack.bytes(),
        detail::optimizer_state_resource_budget(configuration)
            .maximum_file_bytes);
    require_checkpoint_member(ledger.payload());
    const record::OptimizerStateDescriptor descriptor{
        .configuration_sha256 = configuration.configuration_sha256(),
        .compatibility = record::optimizer_state_compatibility(configuration),
        .optimizer_variant = state.optimizer_variant(),
        .parameter_generation_id = parameters.generation_identity().value(),
        .neuron_reset_generation_ledger =
            record::payload_identity(ledger.payload()),
        .state_tensorpack = record::payload_identity(tensorpack.bytes()),
    };
    auto descriptor_bytes =
        record::encode_optimizer_state_descriptor(descriptor);
    auto identity = record::payload_identity(descriptor_bytes);
    return {
        .descriptor_bytes = std::move(descriptor_bytes),
        .state_tensorpack_bytes =
            {
                tensorpack.bytes().begin(),
                tensorpack.bytes().end(),
            },
        .neuron_reset_generation_ledger_bytes =
            {
                ledger.payload().begin(),
                ledger.payload().end(),
            },
        .descriptor_identity = std::move(identity),
    };
  } catch (const record::ConfigurationError &error) {
    throw OptimizerError(OptimizerErrorCode::artifact_mismatch, error.what());
  }
}

LoadedOptimizerCheckpoint
// Rule: bugprone-easily-swappable-parameters
// Reason: Descriptor, tensorpack and generation ledger have distinct
// authenticated formats.
// Owner: CPP Kokkos
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
load_checkpoint(const configuration::AdmittedConfiguration &configuration,
                const engine::ParameterRegistry &parameters,
                std::span<const std::byte> descriptor_bytes,
                std::span<const std::byte> state_tensorpack_bytes,
                std::span<const std::byte> neuron_reset_generation_ledger_bytes,
                const record::PayloadIdentity &descriptor_identity) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  try {
    require_checkpoint_member(
        state_tensorpack_bytes,
        detail::optimizer_state_resource_budget(configuration)
            .maximum_file_bytes);
    require_checkpoint_member(neuron_reset_generation_ledger_bytes);
    const auto descriptor = record::decode_optimizer_state_descriptor(
        descriptor_bytes, descriptor_identity);
    const auto compatibility =
        record::optimizer_state_compatibility(configuration);
    if (compatibility.first_difference(descriptor.compatibility).has_value() ||
        parameters.generation_identity().value() !=
            descriptor.parameter_generation_id ||
        record::payload_identity(state_tensorpack_bytes) !=
            descriptor.state_tensorpack ||
        record::payload_identity(neuron_reset_generation_ledger_bytes) !=
            descriptor.neuron_reset_generation_ledger) {
      throw OptimizerError(
          OptimizerErrorCode::artifact_mismatch,
          "checkpoint state, compatibility, or lineage changed");
    }
    auto ledger = reset_artifact::decode_ledger(
        neuron_reset_generation_ledger_bytes,
        descriptor.neuron_reset_generation_ledger.byte_count(),
        descriptor.neuron_reset_generation_ledger.sha256());
    validate_checkpoint_ledger(configuration.model_configuration(), ledger);
    auto ledger_state =
        detail::OptimizerResetCandidateBuilder::ledger(std::move(ledger));
    const auto &optimizer = require_optimizer(configuration);
    const auto pack = shared_tensorpack::read_tensor_pack(
        state_tensorpack_bytes, descriptor.state_tensorpack.sha256(),
        resource_budget(configuration.model_configuration(), optimizer));
    const OptimizerStateArtifact artifact(
        descriptor.state_tensorpack.byte_count(),
        descriptor.state_tensorpack.sha256(), compatibility.sha256(),
        engine::ParameterGenerationIdentity(descriptor.parameter_generation_id),
        descriptor.optimizer_variant, read_update_count(pack));
    auto state =
        load_state(configuration, parameters, state_tensorpack_bytes, artifact);
    return {
        .optimizer_state = std::move(state),
        .ledger_state = std::move(ledger_state),
        .source_configuration_sha256 = descriptor.configuration_sha256,
    };
  } catch (const record::ConfigurationError &error) {
    throw OptimizerError(OptimizerErrorCode::artifact_mismatch, error.what());
  } catch (const reset_artifact::ArtifactError &error) {
    throw OptimizerError(OptimizerErrorCode::artifact_mismatch, error.what());
  } catch (const shared_tensorpack::TensorPackFormatError &error) {
    throw OptimizerError(OptimizerErrorCode::tensorpack_refused, error.what());
  }
}
} // namespace kamerton::kokkos::optimizer
