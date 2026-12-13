#include "training_request.hpp"

#include <cmath>
#include <utility>

#include "kamerton/kokkos/runner/runner_error.hpp"
#include "kamerton/runner/train_provenance.hpp"

namespace kamerton::kokkos::runner::detail {
namespace protocol = contracts::protocol;
namespace {

void require_finite_loss(float loss) {
  if (!std::isfinite(loss)) {
    throw backend::DeviceError(backend::DeviceErrorCode::non_finite,
                               "train loss is not finite");
  }
}

} // namespace

namespace {

class ResidentPreparedTrainBackend final : public PreparedTrainBackend {
public:
  ResidentPreparedTrainBackend(
      const protocol::RunnerRequest &admitted,
      const ::kamerton::kokkos::configuration::AdmittedConfiguration &selected,
      std::span<const artifacts::ArtifactPayload> payloads)
      : request_(admitted), configuration_(selected), inputs_(payloads),
        freeze_(
            admit_freeze(input_payload(inputs_, "freeze_selection",
                                       protocol::engine_protocol_contract_id,
                                       "application/json"),
                         configuration_.model_configuration())),
        source_(admit_training_state(configuration_, inputs_)),
        initial_generation_(
            source_.owner.parameter_generation_identity().value()),
        initial_count_(
            source_.checkpoint.optimizer_state.cohort_ages().update_count()) {}

  [[nodiscard]] std::uint64_t initial_update_count() const noexcept override {
    return initial_count_;
  }

  void bind_session(std::span<const TrainStep> steps,
                    ::kamerton::runner::TrainSessionCursor &cursor) override {
    storage_.reserve(steps.size());
    for (const auto &step : steps) {
      storage_.push_back(
          read_training_sources(configuration_,
                                input_payload(inputs_, step.input_role,
                                              tensor_contract, tensor_media),
                                input_payload(inputs_, step.target_role,
                                              tensor_contract, tensor_media)));
    }
    const auto freeze_identity = protocol::content_identity(
        input_payload(inputs_, "freeze_selection",
                      protocol::engine_protocol_contract_id, "application/json")
            .reference());
    batches_.reserve(steps.size());
    for (std::size_t index = 0U; index < steps.size(); ++index) {
      const auto &input = input_payload(inputs_, steps[index].input_role,
                                        tensor_contract, tensor_media);
      const auto &target = input_payload(inputs_, steps[index].target_role,
                                         tensor_contract, tensor_media);
      batches_.push_back({
          .input = storage_[index].input_view(),
          .target = storage_[index].target_view(),
          .batch_identity = input.reference().sha256(),
          .transaction_identity = transaction_identity(
              configuration_, protocol::content_identity(input.reference()),
              protocol::content_identity(target.reference()), freeze_identity),
      });
    }
    if (cursor.is_cyclic()) {
      owner_ = std::make_unique<ResidentTrainingOwner>(
          configuration_, std::move(source_.owner),
          std::move(source_.checkpoint.optimizer_state), freeze_,
          std::move(batches_), cursor);
    } else {
      owner_ = std::make_unique<ResidentTrainingOwner>(
          configuration_, std::move(source_.owner),
          std::move(source_.checkpoint.optimizer_state), freeze_);
    }
  }

  void run_fixed_steps(::kamerton::runner::FixedStepRange range) override {
    owner_->run(std::span(batches_).subspan(
        static_cast<std::size_t>(range.offset), range.count));
  }

  void run_cyclic_steps(std::uint32_t count) override {
    owner_->run_cyclic(count);
  }

  [[nodiscard]] std::vector<CompletedTrainStepSummary>
  finish_fixed_steps() override {
    fixed_result_.emplace(owner_->finish());
    std::vector<CompletedTrainStepSummary> summaries;
    summaries.reserve(fixed_result_->losses().size());
    for (std::size_t index = 0U; index < fixed_result_->losses().size();
         ++index) {
      const auto &receipt = fixed_result_->receipts()[index];
      summaries.push_back({
          .loss = fixed_result_->losses()[index],
          .incoming_generation = receipt.source_generation().value(),
          .outgoing_generation = receipt.result_generation().value(),
      });
    }
    return summaries;
  }

  [[nodiscard]] float finish_cyclic_loss() override {
    cyclic_result_.emplace(owner_->finish_cyclic());
    return cyclic_result_->final_loss;
  }

  [[nodiscard]] PublishedTrainOutputs
  build_published_outputs(JsonValue::Array train_steps) override {
    if (cyclic_result_.has_value()) {
      return make_published_outputs(cyclic_result_->engine,
                                    cyclic_result_->optimizer_state,
                                    std::move(train_steps));
    }
    if (!fixed_result_.has_value()) {
      throw RunnerError(RunnerErrorCode::invalid_operation_shape,
                        "resident train publication requires finished work");
    }
    return make_published_outputs(fixed_result_->engine(),
                                  fixed_result_->optimizer_state(),
                                  std::move(train_steps));
  }

private:
  [[nodiscard]] PublishedTrainOutputs
  make_published_outputs(const engine::InitializedEngine &final_engine,
                         const optimizer::OptimizerState &final_state,
                         JsonValue::Array train_steps) const {
    auto outputs =
        next_state_payloads(request_, configuration_, final_engine, final_state,
                            source_.checkpoint.ledger_state);
    ReportProvenance provenance;
    provenance.update_evidence = state_update_evidence(
        request_, outputs, initial_generation_, initial_count_, final_state);
    provenance.source_state_configuration_sha256.storage =
        source_.checkpoint.source_configuration_sha256;
    provenance.train_steps = std::move(train_steps);
    return {
        .outputs = std::move(outputs),
        .provenance = std::move(provenance),
        .final_update_count = final_state.cohort_ages().update_count(),
    };
  }

  const protocol::RunnerRequest &request_;
  const configuration::AdmittedConfiguration &configuration_;
  std::span<const artifacts::ArtifactPayload> inputs_;
  optimizer::OptimizerFreezeSelection freeze_;
  AdmittedTrainingState source_;
  std::vector<GraphSources> storage_;
  std::vector<TrainingBatch> batches_;
  engine::ParameterGenerationIdentity initial_generation_;
  std::uint64_t initial_count_;
  std::unique_ptr<ResidentTrainingOwner> owner_;
  std::optional<TrainingResult> fixed_result_;
  std::optional<CyclicTrainingResult> cyclic_result_;
};

class KokkosPreparedTrain final : public PreparedTrain {
public:
  KokkosPreparedTrain(const protocol::RunnerRequest &admitted,
                      std::span<const artifacts::ArtifactPayload> payloads,
                      ::kamerton::runner::TrainSchedule schedule,
                      std::unique_ptr<PreparedTrainBackend> backend)
      : request_(admitted), inputs_(payloads),
        steps_(ordered_train_steps(request_)), backend_(std::move(backend)),
        cursor_(::kamerton::runner::TrainSessionCursor::for_schedule(
            schedule,
            {
                .fixed_step_count = static_cast<std::uint32_t>(steps_.size()),
                .initial_update_count = backend_->initial_update_count(),
            })) {
    backend_->bind_session(steps_, cursor_);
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
    backend_->run_fixed_steps(range);
  }

  void run_cyclic_steps(std::uint32_t count) override {
    backend_->run_cyclic_steps(count);
  }

  [[nodiscard]] FinishedTrainResult finish_and_publish() override {
    if (cursor_.is_cyclic()) {
      const float final_loss = backend_->finish_cyclic_loss();
      require_finite_loss(final_loss);
      JsonValue::Array train_steps;
      train_steps.push_back(cursor_.make_final_step_record(
          final_loss,
          [&](std::size_t index) -> const TrainStep & { return steps_[index]; },
          [&](std::string_view role) -> const protocol::ArtifactReference & {
            return input_payload(inputs_, role, tensor_contract, tensor_media)
                .reference();
          }));
      auto published =
          backend_->build_published_outputs(std::move(train_steps));
      return {
          .result = completed_result(request_, std::move(published.outputs),
                                     std::move(published.provenance)),
          .final_update_count = published.final_update_count,
      };
    }
    const auto summaries = backend_->finish_fixed_steps();
    if (summaries.size() != steps_.size()) {
      throw RunnerError(
          RunnerErrorCode::invalid_operation_shape,
          "completed train step count differs from admitted work");
    }
    JsonValue::Array train_steps;
    train_steps.reserve(steps_.size());
    for (std::size_t index = 0U; index < steps_.size(); ++index) {
      require_finite_loss(summaries[index].loss);
      const auto &step = steps_[index];
      train_steps.push_back(::kamerton::runner::make_train_step_record({
          .step_ordinal = step.ordinal,
          .input = input_payload(inputs_, step.input_role, tensor_contract,
                                 tensor_media)
                       .reference(),
          .target = input_payload(inputs_, step.target_role, tensor_contract,
                                  tensor_media)
                        .reference(),
          .loss = summaries[index].loss,
          .incoming_generation = summaries[index].incoming_generation,
          .outgoing_generation = summaries[index].outgoing_generation,
      }));
    }
    auto published = backend_->build_published_outputs(std::move(train_steps));
    return {
        .result = completed_result(request_, std::move(published.outputs),
                                   std::move(published.provenance)),
        .final_update_count = published.final_update_count,
    };
  }

private:
  const protocol::RunnerRequest &request_;
  std::span<const artifacts::ArtifactPayload> inputs_;
  std::vector<TrainStep> steps_;
  std::unique_ptr<PreparedTrainBackend> backend_;
  ::kamerton::runner::TrainSessionCursor cursor_;
};

} // namespace

std::unique_ptr<PreparedTrain>
prepare_train(const protocol::RunnerRequest &request,
              const configuration::AdmittedConfiguration &configuration,
              std::span<const artifacts::ArtifactPayload> inputs,
              ::kamerton::runner::TrainSchedule schedule) {
  validate_training_shape(request, configuration, schedule.invocation_mode());
  require_input_binding(request, inputs);
  auto backend = std::make_unique<ResidentPreparedTrainBackend>(
      request, configuration, inputs);
  return std::make_unique<KokkosPreparedTrain>(request, inputs, schedule,
                                               std::move(backend));
}

std::unique_ptr<PreparedTrain> prepare_train_with_backend(
    const protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    std::span<const artifacts::ArtifactPayload> inputs,
    ::kamerton::runner::TrainSchedule schedule,
    std::unique_ptr<PreparedTrainBackend> backend) {
  validate_training_shape(request, configuration, schedule.invocation_mode());
  require_input_binding(request, inputs);
  if (!backend) {
    throw RunnerError(RunnerErrorCode::invalid_operation_shape,
                      "prepared train backend is required");
  }
  return std::make_unique<KokkosPreparedTrain>(request, inputs, schedule,
                                               std::move(backend));
}

ExecutionResult
train_request(const protocol::RunnerRequest &request,
              const configuration::AdmittedConfiguration &configuration,
              std::span<const artifacts::ArtifactPayload> inputs) {
  return prepare_train(request, configuration, inputs,
                       ::kamerton::runner::TrainSchedule::one_shot())
      ->finish_all();
}

} // namespace kamerton::kokkos::runner::detail
