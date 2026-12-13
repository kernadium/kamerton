#include "kamerton/hip/optimizer/persistence.hpp"

#include <cstddef>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "../optimizer_internal.hpp"
#include "kamerton/tensorpack/serialization.hpp"
#include "kamerton/tensorpack/tensorpack.hpp"
#include "persistence_internal.hpp"

namespace kamerton::hip::optimizer {
namespace {

namespace wire = ::kamerton::tensorpack::serialization;

[[nodiscard]] const configuration::OptimizerConfiguration &
require_optimizer(const configuration::AdmittedConfiguration &configuration) {
  if (!configuration.optimizer_configuration().has_value()) {
    throw OptimizerError(OptimizerErrorCode::artifact_mismatch,
                         "optimizer state requires a training configuration");
  }
  return *configuration.optimizer_configuration();
}

template <typename Operation>
[[nodiscard]] decltype(auto) run_persistence(std::string_view operation_name,
                                             Operation &&operation) {
  try {
    return detail::run_allocation_guarded(operation_name,
                                          std::forward<Operation>(operation));
  } catch (const tensorpack::TensorPackFormatError &error) {
    throw OptimizerError(OptimizerErrorCode::tensorpack_refused, error.what());
  }
}

} // namespace

std::vector<std::byte>
dump_state_tensorpack(const configuration::AdmittedConfiguration &configuration,
                      const engine::ParameterRegistry &parameter_registry,
                      const OptimizerState &state) {
  detail::validate_compatibility(configuration, state);
  const auto &optimizer = detail::require_optimizer(configuration);
  static_cast<void>(detail::validate_state(configuration.model_configuration(),
                                           optimizer, parameter_registry,
                                           state));
  return detail::encode_state_tensorpack(configuration.model_configuration(),
                                         optimizer, parameter_registry, state);
}

OptimizerStateDump
dump_state(const configuration::AdmittedConfiguration &configuration,
           const engine::ParameterRegistry &parameter_registry,
           const OptimizerStateAndLedger &candidate) {
  return run_persistence("optimizer-state dump", [&] {
    const auto &optimizer = require_optimizer(configuration);
    const auto &model = configuration.model_configuration();
    detail::validate_compatibility(configuration, candidate.optimizer_state());
    static_cast<void>(detail::validate_state(
        model, optimizer, parameter_registry, candidate.optimizer_state()));
    detail::validate_ledger(model, candidate.neuron_reset_generation_ledger());

    std::vector<std::byte> state_bytes = detail::encode_state_tensorpack(
        model, optimizer, parameter_registry, candidate.optimizer_state());
    std::vector<std::byte> ledger_bytes = detail::encode_ledger(
        model, candidate.neuron_reset_generation_ledger());
    const detail::OptimizerStateDescriptor descriptor{
        .configuration_sha256 =
            candidate.optimizer_state().configuration_sha256(),
        .compatibility = candidate.optimizer_state().compatibility(),
        .optimizer_variant = optimizer.optimizer_variant(),
        .parameter_generation_id =
            parameter_registry.generation_identity().value(),
        .neuron_reset_generation_ledger =
            detail::configuration_payload_identity(ledger_bytes),
        .state_tensorpack = detail::configuration_payload_identity(state_bytes),
    };
    std::vector<std::byte> descriptor_bytes =
        detail::encode_descriptor(descriptor);
    PayloadIdentity descriptor_identity =
        detail::payload_identity(descriptor_bytes);
    OptimizerStateArtifactPayloads payloads(
        configuration, std::move(descriptor_bytes), std::move(state_bytes),
        std::move(ledger_bytes));

    static_cast<void>(load_state(configuration, parameter_registry, payloads,
                                 descriptor_identity));
    return OptimizerStateDump(std::move(payloads),
                              std::move(descriptor_identity));
  });
}

OptimizerStateAndLedger
load_state(const configuration::AdmittedConfiguration &configuration,
           const engine::ParameterRegistry &parameter_registry,
           const OptimizerStateArtifactPayloads &payloads,
           const PayloadIdentity &descriptor_identity) {
  return run_persistence("optimizer-state load", [&] {
    static_cast<void>(require_optimizer(configuration));
    const auto &model = configuration.model_configuration();
    detail::validate_registry(model, parameter_registry);

    const detail::OptimizerStateDescriptor descriptor =
        detail::decode_descriptor(payloads.descriptor_bytes(),
                                  descriptor_identity);
    detail::require_compatible_configuration(configuration,
                                             descriptor.compatibility);
    if (!wire::sha256_equal(descriptor.parameter_generation_id,
                            parameter_registry.generation_identity().value())) {
      throw OptimizerError(OptimizerErrorCode::parameter_generation_mismatch,
                           "optimizer-state descriptor authority changed");
    }
    if (descriptor.neuron_reset_generation_ledger.byte_count() !=
            payloads.neuron_reset_generation_ledger_bytes().size() ||
        descriptor.state_tensorpack.byte_count() !=
            payloads.state_tensorpack_bytes().size()) {
      throw OptimizerError(OptimizerErrorCode::artifact_mismatch,
                           "optimizer-state member extent changed");
    }

    const PayloadIdentity ledger_identity(
        descriptor.neuron_reset_generation_ledger.byte_count(),
        descriptor.neuron_reset_generation_ledger.sha256());
    NeuronResetGenerationLedger ledger = detail::decode_ledger(
        model, payloads.neuron_reset_generation_ledger_bytes(),
        ledger_identity);
    OptimizerState state = detail::decode_state_tensorpack(
        configuration, parameter_registry, payloads.state_tensorpack_bytes(),
        descriptor);
    return OptimizerStateAndLedger(std::move(state), std::move(ledger));
  });
}

std::uint64_t maximum_state_tensorpack_bytes(
    const configuration::AdmittedConfiguration &configuration) {
  return detail::state_resource_budget(configuration.model_configuration(),
                                       detail::require_optimizer(configuration))
      .maximum_file_bytes;
}

} // namespace kamerton::hip::optimizer
