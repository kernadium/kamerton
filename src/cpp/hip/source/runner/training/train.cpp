#include "../capability/capability_route.hpp"
#include "../runner_internal.hpp"
#include "train_internal.hpp"
#include "training_internal.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "../../optimizer/persistence/persistence_internal.hpp"
#include "kamerton/configuration/initialization.hpp"
#include "kamerton/contracts/protocol/train_sequence.hpp"
#include "kamerton/hip/engine/engine.hpp"
#include "kamerton/hip/engine/state.hpp"
#include "kamerton/hip/optimizer/persistence.hpp"
#include "kamerton/hip/optimizer/state.hpp"
#include "kamerton/hip/optimizer/step.hpp"
#include "kamerton/hip/runner/publication.hpp"
#ifdef KAMERTON_HAS_HIP_DEVICE
#include <utility>
#endif

/** PROTOCOL-001 ordinary multi-step train on the GPU route: the six shared
 * state/selection/lineage inputs and a nonempty ordered sequence of
 * step_NNNNNNNN_input/step_NNNNNNNN_target pairs. Every step runs one
 * target-free forward, one backward and one optimizer update against the
 * private state its predecessor produced, with the same request-local freeze
 * selection; only the four final-state artifacts are published. */
namespace kamerton::hip::runner::detail {
namespace {
static_assert(contracts::protocol::initialization_record_contract_id ==
              configuration::AuthenticatedInitializationRecord::contract_id);
constexpr std::uint64_t maximum_control_bytes = 16ULL * 1024ULL * 1024ULL;
constexpr std::string_view role_error =
    "train artifact type differs from its configured role";

constexpr ::kamerton::runner::TrainStepRoleMessages step_role_messages{
    .invalid_digits =
        "train step roles need eight ASCII digits before their suffix",
    .invalid_suffix = "train step roles end in _input or _target",
    .empty_steps = "train requires a nonempty sequence of step pairs",
    .incomplete_pair =
        "every train step ordinal needs one input and one target",
    .noncontiguous = "train step ordinals must be contiguous from zero, each "
                     "with one input and one target",
};

[[nodiscard]] std::vector<TrainStep>
ordered_steps(const ::kamerton::contracts::protocol::RunnerRequest &request) {
  return ::kamerton::runner::parse_ordered_train_steps(
      request, step_role_messages,
      [](const ::kamerton::contracts::protocol::ArtifactReference &input) {
        require_typed_role(
            input, {.contract_id = tensor_contract_id, .message = role_error});
      });
}

void require_shared_inputs(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    ::kamerton::runner::TrainInvocationMode mode) {
  std::size_t shared = 0U;
  bool producer = false;
  bool reset = false;
  for (const auto &input : request.inputs()) {
    if (::kamerton::runner::train_step_source_role(input.name(),
                                                   step_role_messages)
            .has_value()) {
      continue;
    }
    if (input.name() == contracts::protocol::train_sequence_control_role) {
      ::kamerton::runner::require_train_sequence_control_session(mode);
      require_typed_role(
          input,
          {
              .contract_id = contracts::protocol::engine_protocol_contract_id,
              .message = role_error,
          });
      continue;
    }
    const auto contract =
        shared_training_input_contract(input.name(), "freeze_selection");
    if (!contract.has_value()) {
      usage("train input inventory contains an unexpected role");
    }
    require_typed_role(input,
                       {.contract_id = *contract, .message = role_error});
    if (input.name() == "parameter_state_report") {
      producer = true;
    } else if (input.name() == "last_reset_event") {
      reset = true;
    } else {
      ++shared;
    }
  }
  // Names are unique, so six known shared roles are the six mandatory ones.
  if (shared != 6U || (reset && !producer)) {
    usage("train requires each shared state, selection and lineage input "
          "exactly once");
  }
}

void require_final_outputs(
    const ::kamerton::contracts::protocol::RunnerRequest &request) {
  if (request.expected_outputs().size() != 4U) {
    usage("train publishes exactly the four final-state artifacts");
  }
  validate_typed_role_inventory(
      request.expected_outputs(), next_state_output_contract,
      {
          .unexpected_role =
              "train output inventory contains an unexpected role",
          .role_error = role_error,
      });
}

} // namespace

void validate_train_shape(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    ::kamerton::runner::TrainInvocationMode mode) {
  if (!configuration.workload_configuration().has_value() ||
      !configuration.workload_configuration()->loss_identity().has_value() ||
      !configuration.optimizer_configuration().has_value()) {
    usage("train requires a loss and an optimizer");
  }
  require_shared_inputs(request, mode);
  static_cast<void>(ordered_steps(request));
  require_final_outputs(request);
  require_hipblaslt_backward_widths(configuration.model_configuration());
}

std::uint64_t train_input_limit(
    const configuration::AdmittedConfiguration &configuration,
    const ::kamerton::contracts::protocol::ArtifactReference &reference) {
  if (reference.name() == "parameters") {
    return engine::maximum_parameter_state_bytes(
        configuration.model_configuration());
  }
  if (reference.name() == "optimizer_state_tensorpack") {
    return optimizer::maximum_state_tensorpack_bytes(configuration);
  }
  if (const auto source = ::kamerton::runner::train_step_source_role(
          reference.name(), step_role_messages)) {
    return graph_source_limit(configuration, *source);
  }
  // State descriptor, ledger, record and freeze selection are JSON control
  // members; their existing fixed JSON bounds are unchanged.
  return maximum_control_bytes;
}

namespace {

class HipPreparedTrain final : public PreparedTrain {
public:
  HipPreparedTrain(
      const ::kamerton::contracts::protocol::RunnerRequest &admitted_request,
      const ::kamerton::configuration::AdmittedConfiguration
          &admitted_configuration,
      std::span<const ::kamerton::artifacts::ArtifactPayload> admitted_inputs,
      ::kamerton::runner::TrainSchedule schedule)
      : request_(admitted_request), configuration_(admitted_configuration),
        inputs_(admitted_inputs), steps_(ordered_steps(request_)),
        freeze_(
            admit_freeze_selection(training_input(inputs_, "freeze_selection"),
                                   optimizer::update_cohort_count(
                                       configuration_.model_configuration()))),
        owner_(load_owner()), source_state_(admit_producer_training_state(
                                  configuration_, owner_, inputs_)),
        cursor_(::kamerton::runner::TrainSessionCursor::for_schedule(
            schedule,
            {
                .fixed_step_count = static_cast<std::uint32_t>(steps_.size()),
                .initial_update_count = source_state_.optimizer_state()
                                            .cohort_ages()
                                            .update_count(),
            })) {
    initialize_resident();
  }

protected:
  ::kamerton::runner::TrainSessionCursor &cursor() noexcept override {
    return cursor_;
  }
  [[nodiscard]] const ::kamerton::runner::TrainSessionCursor &
  cursor() const noexcept override {
    return cursor_;
  }

  void run_fixed_steps(::kamerton::runner::FixedStepRange range) override {
#ifdef KAMERTON_HAS_HIP_DEVICE
    resident_->run(inputs_,
                   std::span(steps_).subspan(
                       static_cast<std::size_t>(range.offset), range.count));
#else
    static_cast<void>(range);
    throw engine::EngineError(
        engine::EngineErrorCode::graph_operation_refused,
        "this executable was built without the HIP route");
#endif
  }

  void run_cyclic_steps(std::uint32_t count) override {
#ifdef KAMERTON_HAS_HIP_DEVICE
    resident_->run_cyclic(count);
#else
    static_cast<void>(count);
    throw engine::EngineError(
        engine::EngineErrorCode::graph_operation_refused,
        "this executable was built without the HIP route");
#endif
  }

  [[nodiscard]] FinishedTrainResult finish_and_publish() override {
#ifdef KAMERTON_HAS_HIP_DEVICE
    auto result = resident_->publish();
    auto [parameters_candidate, optimizer_candidate] =
        std::move(result.candidate).release();
    engine::adopt_parameters(owner_, std::move(parameters_candidate));
    const auto current = std::move(optimizer_candidate);
    const auto final_count = current.cohort_ages().update_count();
    auto published =
        publish_next_state(request_, configuration_,
                           owner_.parameter_registry(), source_state_, current);
    return {
        .result =
            {
                .outputs = std::move(published.outputs),
                .update_evidence = std::move(published.update_evidence),
                .source_configuration_sha256 =
                    std::move(published.source_configuration_sha256),
                .train_steps = std::move(result.records),
            },
        .final_update_count = final_count,
    };
#else
    throw engine::EngineError(
        engine::EngineErrorCode::graph_operation_refused,
        "this executable was built without the HIP route");
#endif
  }

private:
  void initialize_resident() {
    require_device_route_capabilities(configuration_.execution_configuration());
#ifdef KAMERTON_HAS_HIP_DEVICE
    if (cursor_.is_cyclic()) {
      resident_ = std::make_unique<ResidentTrainOwner>(
          configuration_, owner_, source_state_.optimizer_state(), freeze_,
          ResidentCyclicBinding{
              .inputs = inputs_,
              .steps = steps_,
              .cursor = cursor_,
          });
    } else {
      resident_ = std::make_unique<ResidentTrainOwner>(
          configuration_, owner_, source_state_.optimizer_state(), freeze_);
    }
#else
    throw engine::EngineError(
        engine::EngineErrorCode::graph_operation_refused,
        "this executable was built without the HIP route");
#endif
  }

  [[nodiscard]] engine::InitializedEngine load_owner() {
    require_training_host_materialization(
        configuration_, engine::capacity::query_host_materialization_limit());
    return load_training_parameters(configuration_, inputs_);
  }

  const ::kamerton::contracts::protocol::RunnerRequest &request_;
  const configuration::AdmittedConfiguration &configuration_;
  std::span<const ::kamerton::artifacts::ArtifactPayload> inputs_;
  std::vector<TrainStep> steps_;
  optimizer::OptimizerFreezeSelection freeze_;
  engine::InitializedEngine owner_;
  optimizer::OptimizerStateAndLedger source_state_;
  ::kamerton::runner::TrainSessionCursor cursor_;
#ifdef KAMERTON_HAS_HIP_DEVICE
  std::unique_ptr<ResidentTrainOwner> resident_;
#endif
};

} // namespace

std::unique_ptr<PreparedTrain>
prepare_train(const ::kamerton::contracts::protocol::RunnerRequest &request,
              const configuration::AdmittedConfiguration &configuration,
              std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
              ::kamerton::runner::TrainSchedule schedule) {
  validate_train_shape(request, configuration, schedule.invocation_mode());
  require_training_payloads(request, inputs);
  return std::make_unique<HipPreparedTrain>(request, configuration, inputs,
                                            schedule);
}

TrainArtifacts execute_train_request(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs) {
  return prepare_train(request, configuration, inputs,
                       ::kamerton::runner::TrainSchedule::one_shot())
      ->finish_all();
}

} // namespace kamerton::hip::runner::detail
