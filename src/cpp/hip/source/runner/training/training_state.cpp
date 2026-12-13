#include "training_internal.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

#include "kamerton/configuration/initialization.hpp"
#include "kamerton/hip/engine/state.hpp"
#include "kamerton/hip/optimizer/persistence.hpp"

namespace kamerton::hip::runner::detail {
namespace {

using ::kamerton::runner::copy_bytes;

void require_initial_tensor(
    const configuration::InitializationTensorReference &initial,
    const ::kamerton::artifacts::ArtifactPayload &actual) {
  // Paths relocate and initial/current roles map explicitly. The record codec
  // already authenticated its fixed TensorPack contract, media type and role.
  if (initial.byte_count() != actual.bytes().size() ||
      initial.sha256() != actual.reference().sha256()) {
    usage("training input does not match its authenticated initial content");
  }
}

constexpr std::string_view later_state_refusal =
    "a training-state consumer without a producer report requires "
    "authenticated initial training state and an empty reset ledger";

/** PROTOCOL-001 parameter_generation_authority.initialization: without a
 * parameter_state_report only the authenticated initial state is admitted. */
[[nodiscard]] configuration::AuthenticatedInitializationRecord
require_initial_lineage(
    const configuration::AdmittedConfiguration &configuration,
    const engine::ParameterRegistry &parameters,
    const optimizer::OptimizerStateAndLedger &state,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs) {
  const auto &record = training_input(inputs, "initialization_record");
  static_cast<void>(canonical_training_record(record));
  auto initial = configuration::parse_initialization_record(
      record.bytes(), record.bytes().size(), record.reference().sha256());
  const auto &ledger = state.neuron_reset_generation_ledger();
  const auto &initial_state = initial.initial_state_tensorpack();
  // load_state already required the descriptor generation to equal the
  // generation of these bare parameters, which is their recomputed
  // fingerprint; the record must name that same initial generation.
  if (!initial_state.has_value() ||
      initial.model_sha256() !=
          configuration::model_sha256(configuration.model_configuration()) ||
      initial.parameter_generation_id() !=
          parameters.generation_identity().value() ||
      initial.parameter_generation_id() != parameters.fingerprint_sha256() ||
      ledger.initialization_event_identity_sha256() != initial.sha256() ||
      !ledger.entries().empty() ||
      state.optimizer_state().cohort_ages().update_count() != 0U) {
    usage(later_state_refusal);
  }
  require_initial_tensor(initial.parameter_tensorpack(),
                         training_input(inputs, "parameters"));
  require_initial_tensor(*initial_state,
                         training_input(inputs, "optimizer_state_tensorpack"));
  return initial;
}

/** Without parameter_state_report only the initial generation is admitted
 * (PROTOCOL-001 parameter_generation_authority.initialization). A well-formed
 * descriptor naming any other generation is a later training state whose
 * required producer report is absent: a request-role refusal, not a malformed
 * persisted artifact. Anything malformed is left to the complete codec. */
[[nodiscard]] bool
names_later_generation(const JsonValue &descriptor,
                       const engine::ParameterRegistry &parameters) {
  const auto *object = std::get_if<JsonObject>(&descriptor.storage);
  if (object == nullptr) {
    return false;
  }
  const auto name = std::ranges::find(object->names, "parameter_generation_id");
  if (name == object->names.end()) {
    return false;
  }
  const auto index = static_cast<std::size_t>(
      std::ranges::distance(object->names.begin(), name));
  const auto *generation =
      std::get_if<std::string>(&object->values[index].storage);
  return generation != nullptr &&
         *generation != parameters.fingerprint_sha256();
}

[[nodiscard]] JsonValue state_evidence(
    std::span<const ::kamerton::contracts::protocol::ArtifactReference>
        references,
    const optimizer::OptimizerState &state, std::string_view prefix) {
  JsonObject object;
  for (const std::string_view name : {
           "parameters",
           "optimizer_state_tensorpack",
           "optimizer_state",
           "neuron_reset_ledger",
       }) {
    const auto found = std::ranges::find(
        references, std::string(prefix) + std::string(name),
        &::kamerton::contracts::protocol::ArtifactReference::name);
    if (found == references.end()) {
      usage("update evidence is missing a complete state member");
    }
    append(object, name, content_identity(*found));
  }
  append(object, "parameter_generation_id",
         text(state.parameter_generation_identity().value()));
  append(object, "update_count",
         text(std::to_string(state.cohort_ages().update_count())));
  return {.storage = std::move(object)};
}

} // namespace

const ::kamerton::artifacts::ArtifactPayload &
training_input(std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
               std::string_view name) {
  return require_input_payload(
      inputs, {
                  .name = name,
                  .missing_message =
                      "a training request is missing an authenticated input",
              });
}

void require_training_payloads(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs) {
  require_admitted_inputs(
      request, inputs,
      {
          .missing = "a training request is missing an authenticated input",
          .count_mismatch =
              "a training request requires every authenticated input payload",
          .identity_mismatch =
              "a training payload identity differs from its request",
      });
}

engine::InitializedEngine load_training_parameters(
    const configuration::AdmittedConfiguration &configuration,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs) {
  const auto &parameters = training_input(inputs, "parameters");
  return engine::load_parameters(configuration, parameters.bytes(),
                                 parameters.reference().sha256());
}

AdmittedFreezeAndParameters admit_validated_freeze_and_parameters(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
    RequestValidator validate) {
  validate(request, configuration);
  require_training_payloads(request, inputs);
  auto freeze = admit_freeze_selection(
      training_input(inputs, "freeze_selection"),
      optimizer::update_cohort_count(configuration.model_configuration()));
  auto owner = load_training_parameters(configuration, inputs);
  return {.freeze = std::move(freeze), .owner = std::move(owner)};
}

JsonValue canonical_training_record(
    const ::kamerton::artifacts::ArtifactPayload &payload) {
  auto document = parse_protocol_json(payload.bytes());
  if (!std::ranges::equal(canonicalize_protocol_json(document),
                          payload.bytes())) {
    throw RunnerError(RunnerErrorCode::invalid_json_format,
                      "training JSON artifact is not exact canonical JSON");
  }
  return document;
}

optimizer::OptimizerFreezeSelection
admit_freeze_selection(const ::kamerton::artifacts::ArtifactPayload &payload,
                       std::size_t cohort_count) {
  const auto document = canonical_training_record(payload);
  const auto &object = require_object(document, "freeze_selection");
  constexpr std::array<std::string_view, 1U> fields{"frozen_cohort_ordinals"};
  require_exact_fields(object, fields, "freeze_selection");
  const auto &values = require_array(
      required(object, fields.front(), "freeze_selection"), "frozen cohorts");
  std::vector<std::uint64_t> ordinals;
  for (const auto &value : values) {
    const std::string_view entry = require_string(value, "frozen cohort");
    std::uint64_t ordinal = 0U;
    const auto [end, error] =
        std::from_chars(entry.begin(), entry.end(), ordinal);
    if (error != std::errc{} || end != entry.end() ||
        entry != std::to_string(ordinal) || ordinal >= cohort_count ||
        (!ordinals.empty() && ordinal <= ordinals.back())) {
      usage("frozen cohort ordinals must be canonical, sorted, unique and in "
            "the configured update-cohort plan");
    }
    ordinals.push_back(ordinal);
  }
  return optimizer::OptimizerFreezeSelection(std::move(ordinals));
}

optimizer::OptimizerStateAndLedger load_training_state(
    const configuration::AdmittedConfiguration &configuration,
    const engine::ParameterRegistry &parameters,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs) {
  const auto &descriptor = training_input(inputs, "optimizer_state");
  const auto &ledger = training_input(inputs, "neuron_reset_ledger");
  static_cast<void>(canonical_training_record(descriptor));
  static_cast<void>(canonical_training_record(ledger));
  try {
    const optimizer::OptimizerStateArtifactPayloads payloads(
        configuration, copy_bytes(descriptor.bytes()),
        copy_bytes(
            training_input(inputs, "optimizer_state_tensorpack").bytes()),
        copy_bytes(ledger.bytes()));
    return optimizer::load_state(
        configuration, parameters, payloads,
        optimizer::PayloadIdentity(descriptor.bytes().size(),
                                   descriptor.reference().sha256()));
  } catch (const optimizer::OptimizerError &error) {
    if (error.code() ==
            optimizer::OptimizerErrorCode::parameter_generation_mismatch ||
        error.code() ==
            optimizer::OptimizerErrorCode::incompatible_configuration) {
      throw TrainingStateIdentityError(error.what());
    }
    if (error.code() == optimizer::OptimizerErrorCode::nonfinite_value) {
      throw;
    }
    throw TrainingStateArtifactError(error.what());
  }
}

InitialTrainingLineage admit_initial_training_state(
    const configuration::AdmittedConfiguration &configuration,
    const engine::ParameterRegistry &parameters,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs) {
  const auto descriptor =
      canonical_training_record(training_input(inputs, "optimizer_state"));
  if (names_later_generation(descriptor, parameters)) {
    usage(later_state_refusal);
  }
  auto state = load_training_state(configuration, parameters, inputs);
  auto initialization =
      require_initial_lineage(configuration, parameters, state, inputs);
  return {
      .state = std::move(state),
      .initialization = std::move(initialization),
  };
}

JsonValue content_identity(
    const ::kamerton::contracts::protocol::ArtifactReference &reference) {
  return artifact_content_identity(reference);
}

JsonValue
update_evidence(const ::kamerton::contracts::protocol::RunnerRequest &request,
                std::span<const ::kamerton::artifacts::ArtifactPayload> outputs,
                const optimizer::OptimizerState &before,
                const optimizer::OptimizerState &after) {
  JsonObject object;
  append(object, "before", state_evidence(request.inputs(), before, ""));
  std::vector<::kamerton::contracts::protocol::ArtifactReference> references;
  for (const auto &output : outputs) {
    references.push_back(output.reference());
  }
  append(object, "after", state_evidence(references, after, "next_"));
  const auto found = std::ranges::find(
      request.inputs(), "freeze_selection",
      &::kamerton::contracts::protocol::ArtifactReference::name);
  if (found == request.inputs().end()) {
    usage("update evidence is missing its freeze authority");
  }
  append(object, "freeze_selection_artifact_identity",
         content_identity(*found));
  return {.storage = std::move(object)};
}

NextTrainingState
serialize_next_state(const configuration::AdmittedConfiguration &configuration,
                     const engine::ParameterRegistry &parameters,
                     const optimizer::OptimizerStateAndLedger &state) {
  const auto parameter_bytes =
      engine::dump_state(configuration.model_configuration(), parameters);
  const auto dumped = optimizer::dump_state(configuration, parameters, state);
  const auto &payloads = dumped.payloads();
  return {
      .parameters = copy_bytes(parameter_bytes.bytes()),
      .descriptor = copy_bytes(payloads.descriptor_bytes()),
      .state_tensorpack = copy_bytes(payloads.state_tensorpack_bytes()),
      .ledger = copy_bytes(payloads.neuron_reset_generation_ledger_bytes()),
  };
}

std::vector<std::byte> take_next_state_member(NextTrainingState &state,
                                              std::string_view role) {
  if (role == "next_parameters") {
    return std::move(state.parameters);
  }
  if (role == "next_optimizer_state") {
    return std::move(state.descriptor);
  }
  if (role == "next_optimizer_state_tensorpack") {
    return std::move(state.state_tensorpack);
  }
  if (role == "next_neuron_reset_ledger") {
    return std::move(state.ledger);
  }
  throw std::logic_error("output role is not a final training-state member");
}

ApplyArtifacts publish_next_state(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    const engine::ParameterRegistry &parameters,
    const optimizer::OptimizerStateAndLedger &source,
    const optimizer::OptimizerState &after) {
  const auto &before = source.optimizer_state();
  auto next =
      serialize_next_state(configuration, parameters,
                           optimizer::OptimizerStateAndLedger(
                               after, source.neuron_reset_generation_ledger()));
  std::vector<::kamerton::artifacts::ArtifactPayload> outputs;
  for (const auto &declaration : request.expected_outputs()) {
    outputs.emplace_back(declaration,
                         take_next_state_member(next, declaration.name()));
  }
  auto evidence = update_evidence(request, outputs, before, after);
  return {
      .outputs = std::move(outputs),
      .update_evidence = std::move(evidence),
      .source_configuration_sha256 = before.configuration_sha256(),
  };
}

} // namespace kamerton::hip::runner::detail
