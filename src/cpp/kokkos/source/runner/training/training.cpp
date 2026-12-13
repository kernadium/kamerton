#include "kamerton/kokkos/runner/training.hpp"

#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include "../../engine/runner_access/runner_access.hpp"
#include "../../optimizer/optimizer_internal.hpp"
#include "../reset/reset_candidate.hpp"
#include "kamerton/contracts/training_transaction.hpp"
#include "kamerton/tensorpack/serialization.hpp"

namespace kamerton::kokkos::runner {
namespace {

namespace transaction = ::kamerton::contracts::training;
namespace wire = ::kamerton::tensorpack::serialization;

[[nodiscard]] transaction::LiveStateReceipt
live_receipt(const engine::InitializedEngine &engine,
             const optimizer::OptimizerState &optimizer_state) noexcept {
  return {
      .parameter_generation = engine.parameter_generation_identity().value(),
      .optimizer_generation =
          optimizer_state.parameter_generation_identity().value(),
      .optimizer_update_count = optimizer_state.cohort_ages().update_count(),
      .optimizer_variant = optimizer_state.optimizer_variant(),
      .optimizer_state_identity = optimizer_state.state_identity(),
  };
}

[[noreturn]] void fail_validation(transaction::ValidationResult result) {
  switch (result) {
  case transaction::ValidationResult::live_optimizer_generation_mismatch:
    throw TrainingError(
        TrainingErrorCode::live_optimizer_generation_mismatch,
        "live optimizer state generation differs from the engine");
  case transaction::ValidationResult::stale_source_receipt:
    throw TrainingError(TrainingErrorCode::stale_optimizer_candidate,
                        "optimizer transaction source is stale");
  case transaction::ValidationResult::invalid_transition_receipt:
    throw TrainingError(TrainingErrorCode::invalid_optimizer_candidate,
                        "optimizer candidate state transition is invalid");
  case transaction::ValidationResult::valid:
    break;
  }
  throw std::logic_error("valid optimizer transaction was rejected");
}

void require_valid(transaction::ValidationResult result) {
  if (result != transaction::ValidationResult::valid) {
    fail_validation(result);
  }
}

void validate_live_source(const engine::InitializedEngine &engine,
                          const optimizer::OptimizerState &optimizer_state,
                          const engine::GradientRegistry &gradient_registry) {
  require_valid(transaction::validate_gradient_source(
      live_receipt(engine, optimizer_state),
      {
          .parameter_generation =
              gradient_registry.source_parameter_generation_identity().value(),
      }));
}

void validate_candidate(const engine::InitializedEngine &engine,
                        const optimizer::OptimizerState &live_optimizer_state,
                        const optimizer::OptimizerStepCandidate &candidate) {
  require_valid(transaction::validate_optimizer_candidate(
      live_receipt(engine, live_optimizer_state),
      {
          .source_parameter_generation =
              candidate.source_parameter_generation_identity().value(),
          .source_update_count = candidate.source_update_count(),
          .result_parameter_generation =
              candidate.parameter_registry().generation_identity().value(),
          .result_optimizer_generation = candidate.optimizer_state()
                                             .parameter_generation_identity()
                                             .value(),
          .result_update_count =
              candidate.optimizer_state().cohort_ages().update_count(),
          .optimizer_variant = candidate.optimizer_state().optimizer_variant(),
          .source_optimizer_state_identity =
              candidate.source_optimizer_state_identity(),
          .result_optimizer_state_identity =
              candidate.optimizer_state().state_identity(),
      }));
}

void validate_reset_candidate(
    const engine::InitializedEngine &engine,
    const optimizer::OptimizerState &live_optimizer_state,
    const optimizer::NeuronResetLedgerState &live_ledger_state,
    const optimizer::OptimizerResetCandidate &candidate) {
  require_valid(transaction::validate_live_state(
      live_receipt(engine, live_optimizer_state)));
  const auto &result_state = candidate.optimizer_state();
  const auto &result_parameters = candidate.parameter_registry();
  const auto &event = candidate.event();
  const bool stale =
      candidate.source_model_configuration() != engine.model_configuration() ||
      candidate.source_parameter_generation_identity() !=
          engine.parameter_generation_identity() ||
      candidate.source_update_count() !=
          live_optimizer_state.cohort_ages().update_count() ||
      candidate.source_optimizer_state_identity() !=
          live_optimizer_state.state_identity() ||
      candidate.source_ledger_sha256() != live_ledger_state.sha256();
  if (stale) {
    throw TrainingError(TrainingErrorCode::stale_optimizer_candidate,
                        "optimizer reset transaction source is stale");
  }
  const bool invalid =
      result_parameters.generation_identity() !=
          result_state.parameter_generation_identity() ||
      result_parameters.generation_identity() ==
          engine.parameter_generation_identity() ||
      result_state.optimizer_variant() !=
          live_optimizer_state.optimizer_variant() ||
      result_state.state_identity() == live_optimizer_state.state_identity() ||
      result_state.cohort_ages().update_count() !=
          live_optimizer_state.cohort_ages().update_count() ||
      candidate.ledger_state().sha256() == live_ledger_state.sha256() ||
      candidate.ledger_state().ledger().initialization_event_identity_sha256 !=
          live_ledger_state.ledger().initialization_event_identity_sha256 ||
      event.pre_parameter_generation_id !=
          engine.parameter_generation_identity().value() ||
      event.post_parameter_generation_id !=
          result_parameters.generation_identity().value() ||
      event.pre_generation_ledger_sha256 != live_ledger_state.sha256() ||
      event.post_generation_ledger_sha256 !=
          candidate.ledger_state().sha256() ||
      event.initialization_event_identity_sha256 !=
          live_ledger_state.ledger().initialization_event_identity_sha256 ||
      !wire::sha256_equal(wire::sha256_hex(candidate.event_payload()),
                          candidate.event_sha256());
  if (invalid) {
    throw TrainingError(TrainingErrorCode::invalid_optimizer_candidate,
                        "optimizer reset candidate transition is invalid");
  }
}

template <typename Candidate>
[[nodiscard]] OptimizerAdoptionReceipt
make_adoption_receipt(const Candidate &candidate) {
  return OptimizerAdoptionReceipt(
      engine::ParameterGenerationIdentity(
          candidate.source_parameter_generation_identity().value()),
      engine::ParameterGenerationIdentity(
          candidate.parameter_registry().generation_identity().value()),
      candidate.optimizer_state().cohort_ages().update_count());
}

void adopt_parameters_and_optimizer(
    engine::InitializedEngine &engine,
    optimizer::OptimizerState &live_optimizer_state,
    engine::ParameterRegistry &&next_parameters,
    optimizer::OptimizerState &&next_optimizer_state) {
  static_assert(std::is_nothrow_move_assignable_v<optimizer::OptimizerState>);
  engine::detail::RunnerEngineAccess::adopt(engine, std::move(next_parameters));
  live_optimizer_state = std::move(next_optimizer_state);
}

} // namespace

std::string_view identifier(TrainingErrorCode code) {
  static constexpr auto names = std::to_array<std::string_view>({
      "live_optimizer_generation_mismatch",
      "stale_optimizer_candidate",
      "invalid_optimizer_candidate",
      "invalid_training_request",
  });
  return ::kamerton::configuration::enum_name<
      TrainingErrorCode::invalid_training_request>(
      code, names, "training error code is outside the registry");
}

OptimizerAdoptionReceipt::OptimizerAdoptionReceipt(
    engine::ParameterGenerationIdentity source_generation,
    engine::ParameterGenerationIdentity result_generation,
    std::uint64_t update_count)
    : source_generation_(std::move(source_generation)),
      result_generation_(std::move(result_generation)),
      update_count_(update_count) {}

TrainingStepResult::TrainingStepResult(
    engine::GraphBackwardResult backward_result,
    OptimizerAdoptionReceipt adoption_receipt) noexcept
    : backward_result_(std::move(backward_result)),
      adoption_receipt_(std::move(adoption_receipt)) {}

OptimizerAdoptionReceipt
adopt_optimizer_candidate(engine::InitializedEngine &engine,
                          optimizer::OptimizerState &live_optimizer_state,
                          optimizer::OptimizerStepCandidate &&candidate) {
  validate_candidate(engine, live_optimizer_state, candidate);
  OptimizerAdoptionReceipt receipt = make_adoption_receipt(candidate);
  auto [next_parameters, next_optimizer_state] = std::move(candidate).release();
  adopt_parameters_and_optimizer(engine, live_optimizer_state,
                                 std::move(next_parameters),
                                 std::move(next_optimizer_state));
  return receipt;
}

OptimizerAdoptionReceipt adopt_optimizer_reset_candidate(
    engine::InitializedEngine &engine,
    optimizer::OptimizerState &live_optimizer_state,
    optimizer::NeuronResetLedgerState &live_ledger_state,
    optimizer::OptimizerResetCandidate &&candidate) {
  validate_reset_candidate(engine, live_optimizer_state, live_ledger_state,
                           candidate);
  OptimizerAdoptionReceipt receipt = make_adoption_receipt(candidate);
  auto [next_parameters, next_optimizer_state, next_ledger_state] =
      std::move(candidate).release();
  static_assert(
      std::is_nothrow_move_assignable_v<optimizer::NeuronResetLedgerState>);
  adopt_parameters_and_optimizer(engine, live_optimizer_state,
                                 std::move(next_parameters),
                                 std::move(next_optimizer_state));
  live_ledger_state = std::move(next_ledger_state);
  return receipt;
}

OptimizerAdoptionReceipt
run_optimizer_reset(const configuration::AdmittedConfiguration &configuration,
                    engine::InitializedEngine &engine,
                    optimizer::OptimizerState &live_optimizer_state,
                    optimizer::NeuronResetLedgerState &live_ledger_state,
                    const optimizer::OptimizerResetRequest &request) {
  auto candidate = detail::prepare_reset_candidate(
      configuration, engine, live_optimizer_state, live_ledger_state, request);
  return adopt_optimizer_reset_candidate(
      engine, live_optimizer_state, live_ledger_state, std::move(candidate));
}

TrainingStepResult run_training_step(
    engine::InitializedEngine &engine, const backend::DeviceTensorView &input,
    const engine::GraphTarget &target, const std::string &batch_identity,
    optimizer::OptimizerState &optimizer_state,
    const configuration::OptimizerConfiguration &optimizer_configuration,
    const optimizer::OptimizerFreezeSelection &freeze_selection,
    const optimizer::OptimizerTransactionIdentity &transaction_identity) {
  const engine::GraphForwardResult forward_result =
      engine::forward(engine, input, batch_identity);
  try {
    engine::GraphBackwardResult backward_result =
        engine::backward(engine, forward_result, target, batch_identity);
    validate_live_source(engine, optimizer_state,
                         backward_result.gradient_registry());
    optimizer::OptimizerStepCandidate candidate = optimizer::apply_step(
        engine.model_configuration(), optimizer_configuration,
        engine.parameter_registry(), backward_result.gradient_registry(),
        optimizer_state, freeze_selection, transaction_identity);
    OptimizerAdoptionReceipt receipt = adopt_optimizer_candidate(
        engine, optimizer_state, std::move(candidate));
    static_assert(std::is_nothrow_move_constructible_v<TrainingStepResult>);
    return TrainingStepResult(std::move(backward_result), std::move(receipt));
  } catch (...) {
    // Forward admission proves that no older cache existed. Restore that exact
    // pre-step state when target, backward, or candidate validation refuses.
    engine::detail::RunnerEngineAccess::discard_forward(engine);
    throw;
  }
}

TrainingResult::TrainingResult(engine::InitializedEngine engine,
                               optimizer::OptimizerState optimizer_state,
                               std::vector<OptimizerAdoptionReceipt> receipts,
                               std::vector<float> losses)
    : engine_(std::move(engine)), optimizer_state_(std::move(optimizer_state)),
      receipts_(std::move(receipts)), losses_(std::move(losses)) {}

void ResidentTrainingOwner::validate_source(
    const configuration::AdmittedConfiguration &configuration,
    const engine::InitializedEngine &source_engine,
    const optimizer::OptimizerState &source_optimizer_state) {
  const auto &workload = configuration.workload_configuration();
  const auto &optimizer = configuration.optimizer_configuration();
  if (!workload.has_value() || !workload->loss_identity().has_value() ||
      !optimizer.has_value() ||
      configuration.model_configuration() !=
          source_engine.model_configuration()) {
    throw TrainingError(
        TrainingErrorCode::invalid_training_request,
        "train requires a matching model, workload and optimizer");
  }
  const auto &source_workload = source_engine.workload_configuration();
  if (source_workload.batch_size() != workload->batch_size() ||
      source_workload.loss_identity() != workload->loss_identity()) {
    throw TrainingError(TrainingErrorCode::invalid_training_request,
                        "train workload differs from its source owner");
  }
  require_valid(transaction::validate_live_state(
      live_receipt(source_engine, source_optimizer_state)));
  // Retaining immutable device handles replaces checkpoint restoration, not
  // its required source lineage/inventory admission.
  static_cast<void>(source_engine.initialization_input());
  optimizer::detail::validate_state_structure(
      configuration.model_configuration(), *optimizer,
      source_engine.parameter_registry(), source_optimizer_state);
}

} // namespace kamerton::kokkos::runner
