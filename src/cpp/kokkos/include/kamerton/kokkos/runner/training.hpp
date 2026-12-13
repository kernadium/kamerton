#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "kamerton/kokkos/configuration/parameter_shape_plan.hpp"
#include "kamerton/kokkos/engine/engine.hpp"
#include "kamerton/kokkos/engine/resident_prediction.hpp"
#include "kamerton/kokkos/optimizer/reset.hpp"
#include "kamerton/kokkos/optimizer/step.hpp"
#include "kamerton/runner/train_session_cursor.hpp"

namespace kamerton::kokkos::runner {

enum class TrainingErrorCode : std::uint8_t {
  live_optimizer_generation_mismatch,
  stale_optimizer_candidate,
  invalid_optimizer_candidate,
  invalid_training_request,
};

[[nodiscard]] std::string_view identifier(TrainingErrorCode code);

using TrainingError = ::kamerton::configuration::BasicCodedError<
    TrainingErrorCode,
    static_cast<std::string_view (*)(TrainingErrorCode)>(identifier)>;

/** Immutable receipt for one runner-owned candidate adoption. */
class OptimizerAdoptionReceipt final {
public:
  OptimizerAdoptionReceipt(
      engine::ParameterGenerationIdentity source_generation,
      engine::ParameterGenerationIdentity result_generation,
      std::uint64_t update_count);

  [[nodiscard]] const engine::ParameterGenerationIdentity &
  source_generation() const & noexcept {
    return source_generation_;
  }
  [[nodiscard]] const engine::ParameterGenerationIdentity &
  source_generation() const && = delete;
  [[nodiscard]] const engine::ParameterGenerationIdentity &
  result_generation() const & noexcept {
    return result_generation_;
  }
  [[nodiscard]] const engine::ParameterGenerationIdentity &
  result_generation() const && = delete;
  [[nodiscard]] std::uint64_t update_count() const noexcept {
    return update_count_;
  }

private:
  engine::ParameterGenerationIdentity source_generation_;
  engine::ParameterGenerationIdentity result_generation_;
  std::uint64_t update_count_;
};

/** Device-resident outputs and adoption receipt for one complete train step. */
class TrainingStepResult final {
public:
  TrainingStepResult(const TrainingStepResult &) = delete;
  TrainingStepResult &operator=(const TrainingStepResult &) = delete;
  TrainingStepResult(TrainingStepResult &&) noexcept = default;
  TrainingStepResult &operator=(TrainingStepResult &&) noexcept = default;
  ~TrainingStepResult() = default;

  [[nodiscard]] const engine::GraphBackwardResult &
  backward_result() const & noexcept {
    return backward_result_;
  }
  [[nodiscard]] const engine::GraphBackwardResult &
  backward_result() const && = delete;
  [[nodiscard]] const OptimizerAdoptionReceipt &
  adoption_receipt() const & noexcept {
    return adoption_receipt_;
  }
  [[nodiscard]] const OptimizerAdoptionReceipt &
  adoption_receipt() const && = delete;

private:
  friend TrainingStepResult run_training_step(
      engine::InitializedEngine &engine, const backend::DeviceTensorView &input,
      const engine::GraphTarget &target, const std::string &batch_identity,
      optimizer::OptimizerState &optimizer_state,
      const configuration::OptimizerConfiguration &optimizer_configuration,
      const optimizer::OptimizerFreezeSelection &freeze_selection,
      const optimizer::OptimizerTransactionIdentity &transaction_identity);

  TrainingStepResult(engine::GraphBackwardResult backward_result,
                     OptimizerAdoptionReceipt adoption_receipt) noexcept;

  engine::GraphBackwardResult backward_result_;
  OptimizerAdoptionReceipt adoption_receipt_;
};

/** Validates and atomically commits one complete optimizer candidate. */
[[nodiscard]] OptimizerAdoptionReceipt
adopt_optimizer_candidate(engine::InitializedEngine &engine,
                          optimizer::OptimizerState &live_optimizer_state,
                          optimizer::OptimizerStepCandidate &&candidate);

/** Validates and atomically commits one complete explicit reset candidate. */
[[nodiscard]] OptimizerAdoptionReceipt adopt_optimizer_reset_candidate(
    engine::InitializedEngine &engine,
    optimizer::OptimizerState &live_optimizer_state,
    optimizer::NeuronResetLedgerState &live_ledger_state,
    optimizer::OptimizerResetCandidate &&candidate);

/** Composes engine-owned reset material with optimizer and runner ownership. */
[[nodiscard]] OptimizerAdoptionReceipt
run_optimizer_reset(const configuration::AdmittedConfiguration &configuration,
                    engine::InitializedEngine &engine,
                    optimizer::OptimizerState &live_optimizer_state,
                    optimizer::NeuronResetLedgerState &live_ledger_state,
                    const optimizer::OptimizerResetRequest &request);

/** One complete train-step transaction on a runner-owned generation. */
[[nodiscard]] TrainingStepResult run_training_step(
    engine::InitializedEngine &engine, const backend::DeviceTensorView &input,
    const engine::GraphTarget &target, const std::string &batch_identity,
    optimizer::OptimizerState &optimizer_state,
    const configuration::OptimizerConfiguration &optimizer_configuration,
    const optimizer::OptimizerFreezeSelection &freeze_selection,
    const optimizer::OptimizerTransactionIdentity &transaction_identity);

/** One already authenticated batch in the ordinary train request order. */
struct TrainingBatch final {
  backend::DeviceTensorView input;
  engine::GraphTarget target;
  std::string batch_identity;
  optimizer::OptimizerTransactionIdentity transaction_identity;
};

/** Final private generation and ordered scalar receipts for one train request.
 * No input generation or optimizer allocation is adopted before return.
 */
class TrainingResult final {
public:
  TrainingResult(engine::InitializedEngine engine,
                 optimizer::OptimizerState optimizer_state,
                 std::vector<OptimizerAdoptionReceipt> receipts,
                 std::vector<float> losses);

  [[nodiscard]] const engine::InitializedEngine &engine() const & noexcept {
    return engine_;
  }
  [[nodiscard]] const engine::InitializedEngine &engine() const && = delete;
  [[nodiscard]] const optimizer::OptimizerState &
  optimizer_state() const & noexcept {
    return optimizer_state_;
  }
  [[nodiscard]] const optimizer::OptimizerState &
  optimizer_state() const && = delete;
  [[nodiscard]] std::span<const OptimizerAdoptionReceipt>
  receipts() const & noexcept {
    return receipts_;
  }
  [[nodiscard]] std::span<const OptimizerAdoptionReceipt>
  receipts() const && = delete;
  [[nodiscard]] std::span<const float> losses() const & noexcept {
    return losses_;
  }
  [[nodiscard]] std::span<const float> losses() const && = delete;

private:
  engine::InitializedEngine engine_;
  optimizer::OptimizerState optimizer_state_;
  std::vector<OptimizerAdoptionReceipt> receipts_;
  std::vector<float> losses_;
};

/** Final resident state and single downloaded loss for one cyclic session. */
struct CyclicTrainingResult final {
  engine::InitializedEngine engine;
  optimizer::OptimizerState optimizer_state;
  float final_loss = 0.0F;
};

/** One advancing device owner. Initial admitted state is moved in once;
 * every predict/run uses that generation, fixed-horizon callers complete via
 * run()/finish(), and cyclic sessions bind K pairs at construction and complete
 * via run_cyclic()/finish_cyclic(). A failed operation retires the owner. The
 * configuration is borrowed and must outlive it; Kokkos must outlive all device
 * allocations. */
class ResidentTrainingOwner final {
public:
  ResidentTrainingOwner(
      const configuration::AdmittedConfiguration &configuration,
      engine::InitializedEngine engine,
      optimizer::OptimizerState optimizer_state,
      const optimizer::OptimizerFreezeSelection &selection);
  /** Construct a cyclic resident owner binding K uploaded pairs and the shared
   * session cursor once before READY. */
  ResidentTrainingOwner(
      const configuration::AdmittedConfiguration &configuration,
      engine::InitializedEngine engine,
      optimizer::OptimizerState optimizer_state,
      const optimizer::OptimizerFreezeSelection &selection,
      std::vector<TrainingBatch> cyclic_pairs,
      ::kamerton::runner::TrainSessionCursor &cursor);
  ~ResidentTrainingOwner();
  ResidentTrainingOwner(const ResidentTrainingOwner &) = delete;
  ResidentTrainingOwner &operator=(const ResidentTrainingOwner &) = delete;
  ResidentTrainingOwner(ResidentTrainingOwner &&) = delete;
  ResidentTrainingOwner &operator=(ResidentTrainingOwner &&) = delete;
  /** Private receipt/token wrappers retain immutable device allocations;
   * this never serializes, downloads or reloads the source. */
  [[nodiscard]] static ResidentTrainingOwner
  retain_source(const configuration::AdmittedConfiguration &configuration,
                const engine::InitializedEngine &engine,
                const optimizer::OptimizerState &optimizer_state,
                const optimizer::OptimizerFreezeSelection &selection);
  void run(std::span<const TrainingBatch> batches);
  void run_cyclic(std::uint32_t count);
  [[nodiscard]] engine::PredictionResult
  predict(const backend::DeviceTensorView &input);
  [[nodiscard]] TrainingResult finish();
  [[nodiscard]] CyclicTrainingResult finish_cyclic();
  [[nodiscard]] std::uint64_t completed_forward_count() const noexcept;

private:
  static void
  validate_source(const configuration::AdmittedConfiguration &configuration,
                  const engine::InitializedEngine &engine,
                  const optimizer::OptimizerState &optimizer_state);
  class State;
  std::unique_ptr<State> state_;
};

/** Runs all batches on a private retained owner; failures publish no partial
 * state. The supplied source owner remains unchanged, including its cache.
 */
[[nodiscard]] TrainingResult
run_training(const configuration::AdmittedConfiguration &configuration,
             const engine::InitializedEngine &source_engine,
             const optimizer::OptimizerState &source_optimizer_state,
             std::span<const TrainingBatch> batches,
             const optimizer::OptimizerFreezeSelection &freeze_selection);

} // namespace kamerton::kokkos::runner
