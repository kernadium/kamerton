#include "training_internal.hpp"

#include <span>

#include "kamerton/hip/optimizer/reset.hpp"
#include "kamerton/runner/training_lineage.hpp"

namespace kamerton::hip::runner::detail {
namespace {

[[noreturn]] void mismatch(const char *message) {
  throw TrainingStateIdentityError(message);
}

void validate_reset_history(
    const configuration::AdmittedConfiguration &configuration,
    const engine::ParameterRegistry &parameters,
    const optimizer::NeuronResetGenerationLedger &ledger,
    const configuration::AuthenticatedInitializationRecord &initialization,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs) {
  const auto *const reset = ::kamerton::runner::find_required_reset_event(
      inputs, ledger.entries().empty(), mismatch);
  if (reset == nullptr) {
    return;
  }
  const auto event = optimizer::load_reset_event(
      reset->bytes(),
      optimizer::PayloadIdentity(reset->bytes().size(),
                                 reset->reference().sha256()),
      configuration.model_configuration(), parameters, ledger);
  const auto &optimizer = configuration.optimizer_configuration();
  if (!optimizer.has_value() ||
      !::kamerton::runner::reset_event_joins_lineage(
          *optimizer, initialization,
          training_input(inputs, "neuron_reset_ledger").reference().sha256(),
          {
              .optimizer_variant =
                  configuration::identifier(event.optimizer_variant()),
              .initialization_event_identity_sha256 =
                  event.initialization_event_identity_sha256(),
              .parameter_seed = event.parameter_seed(),
              .post_generation_ledger_sha256 =
                  event.post_generation_ledger_sha256(),
          })) {
    mismatch(
        "last reset event does not join current initialization and ledger");
  }
  // The event is historical. Subsequent optimizer updates advance the current
  // generation without changing this event or its selected material hashes.
}

} // namespace

optimizer::OptimizerStateAndLedger admit_snapshot_training_state(
    const configuration::AdmittedConfiguration &configuration,
    const engine::ParameterRegistry &parameters,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs) {
  try {
    return with_training_artifact_errors([&] {
      auto state = load_training_state(configuration, parameters, inputs);
      const auto &record = training_input(inputs, "initialization_record");
      static_cast<void>(canonical_training_record(record));
      const auto initial = configuration::parse_initialization_record(
          record.bytes(), record.bytes().size(), record.reference().sha256());
      const auto &ledger = state.neuron_reset_generation_ledger();
      if (!initial.initial_state_tensorpack().has_value() ||
          initial.model_sha256() != configuration::model_sha256(
                                        configuration.model_configuration()) ||
          initial.sha256() != ledger.initialization_event_identity_sha256()) {
        mismatch(
            "training initialization does not join the current state lineage");
      }
      validate_reset_history(configuration, parameters, ledger, initial,
                             inputs);
      return state;
    });
  } catch (const configuration::ConfigurationError &error) {
    throw TrainingStateArtifactError(error.what());
  } catch (const optimizer::OptimizerError &error) {
    if (error.code() == optimizer::OptimizerErrorCode::invalid_reset_request) {
      throw TrainingStateIdentityError(error.what());
    }
    if (error.code() == optimizer::OptimizerErrorCode::nonfinite_value) {
      throw;
    }
    throw TrainingStateArtifactError(error.what());
  }
}

} // namespace kamerton::hip::runner::detail
