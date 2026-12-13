#pragma once

#include "../graph/graph_request.hpp"
#include "kamerton/configuration/initialization.hpp"
#include "kamerton/kokkos/optimizer/persistence.hpp"
#include "kamerton/kokkos/runner/training.hpp"
#include "kamerton/runner/protocol_command.hpp"

namespace kamerton::kokkos::runner::detail {

inline constexpr std::string_view state_contract =
    ::kamerton::runner::optimizer_state_contract_id;

using ::kamerton::runner::next_state_output_contract;
using ::kamerton::runner::shared_training_input_contract;

using TrainStep = ::kamerton::runner::OrderedTrainStep;
[[nodiscard]] std::vector<TrainStep>
ordered_train_steps(const contracts::protocol::RunnerRequest &request);
[[nodiscard]] std::optional<std::string_view>
train_source_role(std::string_view role);

struct AdmittedGradientSnapshot final {
  engine::GradientRegistry registry;
  contracts::protocol::ContentIdentity input;
  contracts::protocol::ContentIdentity target;
};

struct AdmittedTrainingState final {
  engine::InitializedEngine owner;
  optimizer::LoadedOptimizerCheckpoint checkpoint;
  ::kamerton::configuration::AuthenticatedInitializationRecord initialization;
  std::optional<AdmittedGradientSnapshot> gradients;
};

struct CompletedTrainStepSummary final {
  float loss = 0.0F;
  std::string incoming_generation;
  std::string outgoing_generation;
};

struct PublishedTrainOutputs final {
  std::vector<artifacts::ArtifactPayload> outputs;
  ReportProvenance provenance;
  std::uint64_t final_update_count = 0U;
};

/** Step backend seam for KokkosPreparedTrain; used by shipping resident
 * training and the host delayed-completion session controls. */
class PreparedTrainBackend {
public:
  virtual ~PreparedTrainBackend() = default;
  PreparedTrainBackend(const PreparedTrainBackend &) = delete;
  PreparedTrainBackend &operator=(const PreparedTrainBackend &) = delete;
  PreparedTrainBackend(PreparedTrainBackend &&) = delete;
  PreparedTrainBackend &operator=(PreparedTrainBackend &&) = delete;

  [[nodiscard]] virtual std::uint64_t initial_update_count() const noexcept = 0;
  virtual void bind_session(std::span<const TrainStep> steps,
                            ::kamerton::runner::TrainSessionCursor &cursor) = 0;
  virtual void run_fixed_steps(::kamerton::runner::FixedStepRange range) = 0;
  virtual void run_cyclic_steps(std::uint32_t count) = 0;
  [[nodiscard]] virtual std::vector<CompletedTrainStepSummary>
  finish_fixed_steps() = 0;
  [[nodiscard]] virtual float finish_cyclic_loss() = 0;
  [[nodiscard]] virtual PublishedTrainOutputs
  build_published_outputs(JsonValue::Array train_steps) = 0;

protected:
  PreparedTrainBackend() = default;
};

/** Owns one ordinary train admission for both file and framed process hosts. */
using PreparedTrain = ::kamerton::runner::PreparedTrainOwner<ExecutionResult>;

[[nodiscard]] std::unique_ptr<PreparedTrain>
prepare_train(const contracts::protocol::RunnerRequest &request,
              const configuration::AdmittedConfiguration &configuration,
              std::span<const artifacts::ArtifactPayload> inputs,
              ::kamerton::runner::TrainSchedule schedule);

/** Prepare a train session with an injected PreparedTrainBackend; used by the
 * host delayed-completion session controls. */
[[nodiscard]] std::unique_ptr<PreparedTrain> prepare_train_with_backend(
    const contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    std::span<const artifacts::ArtifactPayload> inputs,
    ::kamerton::runner::TrainSchedule schedule,
    std::unique_ptr<PreparedTrainBackend> backend);

[[nodiscard]] JsonValue
canonical_control(const artifacts::ArtifactPayload &payload);
[[nodiscard]] optimizer::OptimizerFreezeSelection
admit_freeze(const artifacts::ArtifactPayload &payload,
             const configuration::ModelConfiguration &model);
[[nodiscard]] AdmittedTrainingState admit_training_state(
    const configuration::AdmittedConfiguration &configuration,
    std::span<const artifacts::ArtifactPayload> inputs,
    const contracts::protocol::RunnerRequest *gradient_request = nullptr);
[[nodiscard]] AdmittedGradientSnapshot
admit_gradient_snapshot(const contracts::protocol::RunnerRequest &request,
                        std::span<const artifacts::ArtifactPayload> inputs,
                        engine::InitializedEngine &owner);
[[nodiscard]] optimizer::OptimizerTransactionIdentity
transaction_identity(const configuration::AdmittedConfiguration &configuration,
                     contracts::protocol::ContentIdentity input,
                     contracts::protocol::ContentIdentity target,
                     contracts::protocol::ContentIdentity freeze);
void validate_reset_history(
    const configuration::AdmittedConfiguration &configuration,
    const optimizer::NeuronResetLedgerState &ledger,
    const ::kamerton::configuration::AuthenticatedInitializationRecord
        &initialization,
    std::span<const artifacts::ArtifactPayload> inputs);
[[nodiscard]] std::vector<artifacts::ArtifactPayload>
next_state_payloads(const contracts::protocol::RunnerRequest &request,
                    const configuration::AdmittedConfiguration &configuration,
                    const engine::InitializedEngine &owner,
                    const optimizer::OptimizerState &state,
                    const optimizer::NeuronResetLedgerState &ledger);
[[nodiscard]] JsonValue state_update_evidence(
    const contracts::protocol::RunnerRequest &request,
    std::span<const artifacts::ArtifactPayload> outputs,
    const engine::ParameterGenerationIdentity &before_generation,
    std::uint64_t before_count, const optimizer::OptimizerState &after);
void validate_training_shape(
    const contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    ::kamerton::runner::TrainInvocationMode mode);
void validate_training_request(
    const contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration);
[[nodiscard]] ConfiguredRequestHandler training_request;
[[nodiscard]] ConfiguredRequestHandler apply_request;
[[nodiscard]] ConfiguredRequestHandler train_step_request;
[[nodiscard]] ConfiguredRequestHandler train_request;
[[nodiscard]] ConfiguredRequestHandler reset_request;

struct AdmittedFreeze final {
  optimizer::OptimizerFreezeSelection selection;
  contracts::protocol::ContentIdentity identity;
};

[[nodiscard]] AdmittedFreeze
admit_freeze_with_identity(std::span<const artifacts::ArtifactPayload> inputs,
                           const configuration::ModelConfiguration &model);

struct OptimizerStepApplyRequest final {
  const contracts::protocol::RunnerRequest *request = nullptr;
  const configuration::AdmittedConfiguration *configuration = nullptr;
  const configuration::OptimizerConfiguration *optimizer = nullptr;
  AdmittedTrainingState *source = nullptr;
  const engine::GradientRegistry *gradients = nullptr;
  const optimizer::OptimizerFreezeSelection *freeze = nullptr;
  contracts::protocol::ContentIdentity input;
  contracts::protocol::ContentIdentity target;
  contracts::protocol::ContentIdentity freeze_identity;
};

[[nodiscard]] std::vector<artifacts::ArtifactPayload>
apply_and_collect_state_payloads(const OptimizerStepApplyRequest &step_request);

struct CompletedOptimizerUpdateRequest final {
  const contracts::protocol::RunnerRequest *request = nullptr;
  const AdmittedTrainingState *source = nullptr;
  engine::ParameterGenerationIdentity before_generation;
  std::uint64_t before_count = 0U;
  std::vector<artifacts::ArtifactPayload> outputs;
  ReportProvenance provenance;
};

[[nodiscard]] ExecutionResult
complete_optimizer_update_result(CompletedOptimizerUpdateRequest completed);

} // namespace kamerton::kokkos::runner::detail
