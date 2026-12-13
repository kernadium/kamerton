#include "training_request.hpp"

#include <algorithm>
#include <array>
#include <utility>

#include "../../optimizer/optimizer_internal.hpp"
#include "kamerton/kokkos/engine/state.hpp"
#include "kamerton/kokkos/runner/runner_error.hpp"

namespace kamerton::kokkos::runner::detail {
namespace protocol = contracts::protocol;
namespace wire = protocol::detail;
namespace {

[[noreturn]] void lineage_error(std::string_view message) {
  throw RunnerError(RunnerErrorCode::invalid_operation_shape, message);
}

void require_initial_content(
    const ::kamerton::configuration::InitializationTensorReference &initial,
    const artifacts::ArtifactPayload &actual) {
  if (initial.byte_count() != actual.bytes().size() ||
      initial.sha256() != actual.reference().sha256()) {
    lineage_error("state is not the authenticated initial content");
  }
}

void require_initial_state(const AdmittedTrainingState &state,
                           std::span<const artifacts::ArtifactPayload> inputs) {
  const auto &initial = state.initialization;
  const auto &parameters = state.owner.parameter_registry();
  if (!state.checkpoint.ledger_state.ledger().entries.empty() ||
      state.checkpoint.optimizer_state.cohort_ages().update_count() != 0U ||
      initial.parameter_generation_id() !=
          parameters.generation_identity().value()) {
    lineage_error(
        "without a producer report only initial training state is admitted");
  }
  require_initial_content(
      initial.parameter_tensorpack(),
      input_payload(inputs, "parameters", tensor_contract, tensor_media));
  const auto &initial_state = initial.initial_state_tensorpack();
  if (!initial_state.has_value()) {
    lineage_error(
        "initial training state requires its optimizer TensorPack identity");
  }
  require_initial_content(initial_state.value(),
                          input_payload(inputs, "optimizer_state_tensorpack",
                                        tensor_contract, tensor_media));
}

void require_producer_state(
    const JsonValue &document,
    std::span<const artifacts::ArtifactPayload> inputs) {
  const auto &report = wire::require_object(document, "state producer");
  const auto &outputs = wire::required(report, "outputs", "state producer");
  for (const auto *const name : {
           "parameters",
           "optimizer_state",
           "optimizer_state_tensorpack",
           "neuron_reset_ledger",
       }) {
    const bool tensor = std::string_view(name) == "parameters" ||
                        std::string_view(name) == "optimizer_state_tensorpack";
    const auto &current =
        input_payload(inputs, name, tensor ? tensor_contract : state_contract,
                      tensor ? tensor_media : "application/json");
    require_content(protocol::content_identity(current.reference()),
                    report_artifact(outputs, "next_" + std::string(name)));
  }
}

} // namespace

JsonValue canonical_control(const artifacts::ArtifactPayload &payload) {
  auto document = wire::parse_protocol_json(payload.bytes());
  if (!std::ranges::equal(wire::canonicalize_protocol_json(document),
                          payload.bytes())) {
    throw RunnerError(RunnerErrorCode::invalid_json_format,
                      "control artifact must contain exact canonical JSON");
  }
  return document;
}

optimizer::OptimizerFreezeSelection
admit_freeze(const artifacts::ArtifactPayload &payload,
             const configuration::ModelConfiguration &model) {
  const auto document = canonical_control(payload);
  const auto &object = wire::require_object(document, "freeze_selection");
  constexpr std::array fields{std::string_view{"frozen_cohort_ordinals"}};
  wire::require_exact_fields(object, fields, "freeze_selection");
  std::vector<std::uint64_t> selected;
  for (const auto &value : wire::require_array(
           wire::required(object, fields.front(), "freeze_selection"),
           "cohorts")) {
    const auto ordinal = report_count(value);
    if (ordinal >= optimizer::detail::cohort_count(model) ||
        (!selected.empty() && ordinal <= selected.back())) {
      lineage_error("freeze ordinals must be bounded, sorted and unique");
    }
    selected.push_back(ordinal);
  }
  return optimizer::OptimizerFreezeSelection(std::move(selected));
}

AdmittedTrainingState admit_training_state(
    const configuration::AdmittedConfiguration &configuration,
    std::span<const artifacts::ArtifactPayload> inputs,
    const contracts::protocol::RunnerRequest *gradient_request) {
  const auto &record = input_payload(
      inputs, "initialization_record",
      ::kamerton::configuration::AuthenticatedInitializationRecord::contract_id,
      "application/json");
  static_cast<void>(canonical_control(record));
  auto initialization = ::kamerton::configuration::parse_initialization_record(
      record.bytes(), record.bytes().size(), record.reference().sha256());
  if (!initialization.initial_state_tensorpack().has_value() ||
      initialization.model_sha256() !=
          ::kamerton::configuration::model_sha256(
              configuration.model_configuration())) {
    lineage_error("initialization record does not name this training model");
  }
  const auto &parameters =
      input_payload(inputs, "parameters", tensor_contract, tensor_media);
  auto owner = engine::load_parameters(
      configuration, parameters.bytes(), parameters.reference().sha256(),
      ::kamerton::configuration::initialization_input_from_record(
          initialization));
  const auto producer = gradient_request == nullptr
                            ? admit_parameter_producer(inputs, owner, true)
                            : JsonValue{.storage = nullptr};
  std::optional<AdmittedGradientSnapshot> gradients;
  if (gradient_request != nullptr) {
    gradients = admit_gradient_snapshot(*gradient_request, inputs, owner);
  }
  const auto &descriptor = input_payload(inputs, "optimizer_state",
                                         state_contract, "application/json");
  const auto &pack = input_payload(inputs, "optimizer_state_tensorpack",
                                   tensor_contract, tensor_media);
  const auto &ledger = input_payload(inputs, "neuron_reset_ledger",
                                     state_contract, "application/json");
  static_cast<void>(canonical_control(descriptor));
  static_cast<void>(canonical_control(ledger));
  auto checkpoint = optimizer::load_checkpoint(
      configuration, owner.parameter_registry(), descriptor.bytes(),
      pack.bytes(), ledger.bytes(),
      ::kamerton::configuration::payload_identity(descriptor.bytes()));
  if (checkpoint.ledger_state.ledger().initialization_event_identity_sha256 !=
      initialization.sha256()) {
    lineage_error(
        "ledger does not join the authenticated initialization record");
  }
  AdmittedTrainingState state{
      .owner = std::move(owner),
      .checkpoint = std::move(checkpoint),
      .initialization = std::move(initialization),
      .gradients = std::move(gradients),
  };
  if (gradient_request != nullptr) {
    // The complete snapshot admitted this generation before checkpoint loading.
  } else if (std::holds_alternative<std::nullptr_t>(producer.storage)) {
    require_initial_state(state, inputs);
  } else {
    require_producer_state(producer, inputs);
  }
  validate_reset_history(configuration, state.checkpoint.ledger_state,
                         state.initialization, inputs);
  return state;
}

} // namespace kamerton::kokkos::runner::detail
