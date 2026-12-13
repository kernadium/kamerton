#include "kamerton/kokkos/runner/training.hpp"

#include <functional>
#include <limits>
#include <optional>
#include <utility>
#include <variant>

#include "../../engine/runner_access/runner_access.hpp"
#include "../../optimizer/optimizer_internal.hpp"

namespace kamerton::kokkos::runner {
namespace {
[[nodiscard]] float
download_scalar_loss(const backend::ConstDeviceFloatStorage &loss_storage) {
  const auto host_loss =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, loss_storage);
  return host_loss(0);
}

[[noreturn]] void invalid_owner(std::string_view message) {
  throw TrainingError(TrainingErrorCode::invalid_training_request, message);
}
} // namespace

class ResidentTrainingOwner::State final {
public:
  struct FixedMode final {
    std::vector<OptimizerAdoptionReceipt> receipts;
    std::vector<float> losses;
    std::uint64_t completed = 0U;
  };
  struct CyclicMode final {
    std::vector<TrainingBatch> pairs;
    std::reference_wrapper<::kamerton::runner::TrainSessionCursor> cursor;
    backend::ConstDeviceFloatStorage last_loss;
  };

  const configuration::AdmittedConfiguration &configuration;
  engine::InitializedEngine model;
  optimizer::OptimizerState optimizer_state;
  optimizer::OptimizerFreezeSelection freeze;
  std::optional<engine::ResidentPredictionOwner> prediction;
  std::string prediction_generation;
  std::variant<FixedMode, CyclicMode> mode;
  std::uint64_t predictions = 0U;
  bool terminal = false;

  State(
      const ::kamerton::kokkos::configuration::AdmittedConfiguration &admitted,
      engine::InitializedEngine source,
      optimizer::OptimizerState source_optimizer,
      optimizer::OptimizerFreezeSelection selection)
      : configuration(admitted), model(std::move(source)),
        optimizer_state(std::move(source_optimizer)),
        freeze(std::move(selection)), mode(std::in_place_type<FixedMode>) {}

  State(
      const ::kamerton::kokkos::configuration::AdmittedConfiguration &admitted,
      engine::InitializedEngine source,
      optimizer::OptimizerState source_optimizer,
      optimizer::OptimizerFreezeSelection selection,
      std::vector<TrainingBatch> bound_pairs,
      ::kamerton::runner::TrainSessionCursor &cursor)
      : configuration(admitted), model(std::move(source)),
        optimizer_state(std::move(source_optimizer)),
        freeze(std::move(selection)),
        mode(std::in_place_type<CyclicMode>, std::move(bound_pairs), cursor) {}

  ~State() = default;
  State(const State &) = delete;
  State &operator=(const State &) = delete;
  State(State &&) = delete;
  State &operator=(State &&) = delete;

  [[nodiscard]] const configuration::OptimizerConfiguration &
  require_optimizer() const {
    const auto &configured_optimizer = configuration.optimizer_configuration();
    if (!configured_optimizer.has_value()) {
      invalid_owner("resident training requires an optimizer configuration");
    }
    return *configured_optimizer;
  }

  [[nodiscard]] TrainingStepResult execute_step(
      const TrainingBatch &batch,
      const configuration::OptimizerConfiguration &configured_optimizer) {
    auto step = run_training_step(
        model, batch.input, batch.target, batch.batch_identity, optimizer_state,
        configured_optimizer, freeze, batch.transaction_identity);
    // The committed candidate is a new generation. Drop old compute handles
    // without touching its immutable master allocation or publishing state.
    prediction.reset();
    return step;
  }
};

ResidentTrainingOwner::ResidentTrainingOwner(
    const configuration::AdmittedConfiguration &configuration,
    engine::InitializedEngine engine, optimizer::OptimizerState optimizer_state,
    const optimizer::OptimizerFreezeSelection &selection) {
  validate_source(configuration, engine, optimizer_state);
  state_ = std::make_unique<State>(configuration, std::move(engine),
                                   std::move(optimizer_state), selection);
}

ResidentTrainingOwner::ResidentTrainingOwner(
    const configuration::AdmittedConfiguration &configuration,
    engine::InitializedEngine engine, optimizer::OptimizerState optimizer_state,
    const optimizer::OptimizerFreezeSelection &selection,
    std::vector<TrainingBatch> cyclic_pairs,
    ::kamerton::runner::TrainSessionCursor &cursor) {
  validate_source(configuration, engine, optimizer_state);
  if (!cursor.is_cyclic() || cyclic_pairs.size() != cursor.pair_count()) {
    invalid_owner("cyclic train requires bound pairs matching the cursor");
  }
  for (const auto &batch : cyclic_pairs) {
    if (batch.batch_identity.empty()) {
      invalid_owner("train batch identities must be nonempty");
    }
  }
  state_ = std::make_unique<State>(configuration, std::move(engine),
                                   std::move(optimizer_state), selection,
                                   std::move(cyclic_pairs), cursor);
}

ResidentTrainingOwner::~ResidentTrainingOwner() = default;

ResidentTrainingOwner ResidentTrainingOwner::retain_source(
    const configuration::AdmittedConfiguration &configuration,
    const engine::InitializedEngine &engine,
    const optimizer::OptimizerState &optimizer_state,
    const optimizer::OptimizerFreezeSelection &selection) {
  validate_source(configuration, engine, optimizer_state);
  return ResidentTrainingOwner(
      configuration,
      engine::detail::RunnerEngineAccess::retain_source(configuration, engine),
      optimizer::detail::OptimizerStateBuilder::retain_source(optimizer_state),
      selection);
}

void ResidentTrainingOwner::run(std::span<const TrainingBatch> batches) {
  auto *fixed = state_ ? std::get_if<State::FixedMode>(&state_->mode) : nullptr;
  if (fixed == nullptr || state_->terminal) {
    invalid_owner("resident train requires a live owner and nonempty work");
  }
  auto &state = *state_;
  try {
    if (batches.empty() ||
        batches.size() >
            std::numeric_limits<std::uint64_t>::max() - fixed->completed) {
      invalid_owner("resident train requires nonempty unexhausted work");
    }
    for (const auto &batch : batches) {
      if (batch.batch_identity.empty()) {
        invalid_owner("train batch identities must be nonempty");
      }
    }
    const auto &configured_optimizer = state.require_optimizer();
    for (const auto &batch : batches) {
      const auto step = state.execute_step(batch, configured_optimizer);
      ++fixed->completed;
      fixed->losses.push_back(
          download_scalar_loss(step.backward_result().loss().storage()));
      fixed->receipts.push_back(step.adoption_receipt());
    }
  } catch (...) {
    state.terminal = true;
    throw;
  }
}

void ResidentTrainingOwner::run_cyclic(std::uint32_t count) {
  auto *cyclic =
      state_ ? std::get_if<State::CyclicMode>(&state_->mode) : nullptr;
  if (cyclic == nullptr) {
    invalid_owner("cyclic train requires a cyclic resident owner");
  }
  if (state_->terminal) {
    invalid_owner("resident train requires a live owner and nonempty work");
  }
  auto &state = *state_;
  auto &cursor = cyclic->cursor.get();
  cursor.require_run_count(count);
  try {
    const auto &configured_optimizer = state.require_optimizer();
    // execute_adamw32_program fences the execution space before returning each
    // step; scalar loss stays device-resident until finish_cyclic().
    for (std::uint32_t step_index = 0U; step_index < count; ++step_index) {
      const std::size_t pair_index = cursor.next_pair_index();
      const auto step =
          state.execute_step(cyclic->pairs[pair_index], configured_optimizer);
      cyclic->last_loss = step.backward_result().loss().storage();
      cursor.record_completed_step({
          .pair_index = pair_index,
          .incoming_generation =
              step.adoption_receipt().source_generation().value(),
          .outgoing_generation =
              step.adoption_receipt().result_generation().value(),
      });
    }
  } catch (...) {
    cursor.retire();
    state.terminal = true;
    throw;
  }
}

engine::PredictionResult
ResidentTrainingOwner::predict(const backend::DeviceTensorView &input) {
  if (!state_ || state_->terminal) {
    invalid_owner(
        "resident prediction requires a live unexhausted training owner");
  }
  auto &state = *state_;
  try {
    if (state.predictions == std::numeric_limits<std::uint64_t>::max()) {
      invalid_owner("resident prediction completion counter is exhausted");
    }
    const auto &generation =
        state.model.parameter_generation_identity().value();
    if (!state.prediction || state.prediction_generation != generation) {
      state.prediction.emplace(
          engine::detail::RunnerEngineAccess::prepare_training_prediction(
              state.model, input));
      state.prediction_generation = generation;
    }
    auto result = state.prediction->predict(input);
    ++state.predictions;
    return result;
  } catch (...) {
    state.terminal = true;
    throw;
  }
}

TrainingResult ResidentTrainingOwner::finish() {
  auto *fixed = state_ ? std::get_if<State::FixedMode>(&state_->mode) : nullptr;
  if (fixed == nullptr || state_->terminal || fixed->receipts.empty()) {
    invalid_owner("resident train publication requires completed live work");
  }
  state_->terminal = true;
  state_->prediction.reset();
  return TrainingResult(std::move(state_->model),
                        std::move(state_->optimizer_state),
                        std::move(fixed->receipts), std::move(fixed->losses));
}

CyclicTrainingResult ResidentTrainingOwner::finish_cyclic() {
  const auto *cyclic =
      state_ ? std::get_if<State::CyclicMode>(&state_->mode) : nullptr;
  if (cyclic == nullptr) {
    invalid_owner("cyclic train requires a cyclic resident owner");
  }
  if (state_->terminal) {
    invalid_owner("resident train publication requires completed live work");
  }
  auto &state = *state_;
  const auto &cursor = cyclic->cursor.get();
  cursor.require_finishable();
  const float final_loss = download_scalar_loss(cyclic->last_loss);
  cursor.verify_final_update_count(
      state.optimizer_state.cohort_ages().update_count());
  state.terminal = true;
  state.prediction.reset();
  return {
      .engine = std::move(state.model),
      .optimizer_state = std::move(state.optimizer_state),
      .final_loss = final_loss,
  };
}

std::uint64_t ResidentTrainingOwner::completed_forward_count() const noexcept {
  return state_ ? state_->predictions : 0U;
}

TrainingResult
run_training(const configuration::AdmittedConfiguration &configuration,
             const engine::InitializedEngine &source_engine,
             const optimizer::OptimizerState &source_optimizer_state,
             std::span<const TrainingBatch> batches,
             const optimizer::OptimizerFreezeSelection &selection) {
  auto owner = ResidentTrainingOwner::retain_source(
      configuration, source_engine, source_optimizer_state, selection);
  owner.run(batches);
  return owner.finish();
}
} // namespace kamerton::kokkos::runner
