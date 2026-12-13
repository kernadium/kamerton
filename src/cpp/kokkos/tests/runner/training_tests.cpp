// One two-step resident-training fixture joins its independent update oracle,
// cache adoption, exact predecessor state, and later-batch refusal atomicity.
#include "doctest/doctest.h"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../../../test/current_configuration_test_support.hpp"
#include "../../source/backend/device_storage/device_tensor_internal.hpp"
#include "../optimizer/optimizer_test_support.hpp"
#include "../optimizer/transaction_test_support.hpp"
#include "device_port.hpp"
#include "kamerton/contracts/training_transaction.hpp"
#include "kamerton/kokkos/configuration/model_configuration.hpp"
#include "kamerton/kokkos/engine/engine.hpp"
#include "kamerton/kokkos/engine/error.hpp"
#include "kamerton/kokkos/optimizer/state.hpp"
#include "kamerton/kokkos/optimizer/step.hpp"
#include "kamerton/kokkos/runner/training.hpp"
#include "kokkos_device_test_support.hpp"

namespace backend = kamerton::kokkos::backend;
namespace configuration = kamerton::kokkos::configuration;
namespace contracts = kamerton::contracts;
namespace engine = kamerton::kokkos::engine;
namespace optimizer = kamerton::kokkos::optimizer;
namespace opt_support = kamerton::kokkos::optimizer::test_support;
namespace runner = kamerton::kokkos::runner;
namespace support = kamerton::kokkos::backend::test_support;
namespace input_support = kamerton::configuration::test_support;

namespace {

[[nodiscard]] configuration::AdmittedConfiguration training_configuration() {
  return opt_support::training_configuration(
      opt_support::unit_model(), configuration::NumericDataType::fp32, 2);
}

template <typename Operation>
void require_training_error(Operation &&operation,
                            runner::TrainingErrorCode expected) {
  opt_support::require_error_code<runner::TrainingError>(
      std::forward<Operation>(operation), expected,
      "cpp_kokkos runner did not return the expected typed refusal");
}

[[nodiscard]] engine::GraphTarget
target(const opt_support::TrainingBatch &values) {
  return engine::GraphTarget(
      opt_support::view(values.target, std::array<std::uint64_t, 2U>{2U, 2U}));
}

[[nodiscard]] auto input_view(const opt_support::TrainingBatch &values) {
  return opt_support::view(values.input, std::array<std::uint64_t, 2U>{2U, 2U});
}

struct InitializedTrainingFixture final {
  configuration::AdmittedConfiguration configuration;
  engine::InitializedEngine initialized;
  optimizer::OptimizerState state;
  opt_support::TrainingBatch values;

  explicit InitializedTrainingFixture(
      configuration::AdmittedConfiguration admitted_configuration =
          input_support::graph_configuration(opt_support::unit_model(), 2))
      : configuration(std::move(admitted_configuration)),
        initialized(engine::initialize(configuration,
                                       input_support::initialization(31U))),
        state(optimizer::create_state(initialized.model_configuration(),
                                      opt_support::adamw32_configuration(),
                                      initialized.parameter_registry())),
        values(opt_support::default_training_batch("runner_train")) {}
};

[[nodiscard]] runner::TrainingStepResult run_default_adamw_step(
    engine::InitializedEngine &initialized, optimizer::OptimizerState &state,
    const opt_support::TrainingBatch &values, const std::string &batch_identity,
    const std::string &expected_source_generation,
    std::uint64_t expected_update_count) {
  optimizer::detail::reset_device_port_instrumentation_for_testing();
  runner::TrainingStepResult result = runner::run_training_step(
      initialized, input_view(values), target(values), batch_identity, state,
      opt_support::adamw32_configuration(),
      optimizer::OptimizerFreezeSelection({}),
      optimizer::test_support::synthetic_transaction());
  opt_support::require_transfer_counts(0U, 0U);
  CHECK(result.adoption_receipt().source_generation().value() ==
        expected_source_generation);
  CHECK(result.adoption_receipt().update_count() == expected_update_count);
  return result;
}

struct ScalarAdamPriorState final {
  float old_value = 0.0F;
  float old_first_moment = 0.0F;
  float old_second_moment = 0.0F;
  float old_first_product = 1.0F;
  float old_second_product = 1.0F;
};

struct ScalarAdamWeightDecay final {
  bool enabled = false;
};

struct VerifiedAdamParameter final {
  opt_support::ScalarAdamStep expected;
  float first_moment;
  float second_moment;
};

VerifiedAdamParameter verify_adamw_scalar_step(
    const runner::TrainingStepResult &step, const opt_support::TensorMap &after,
    const optimizer::OptimizerState &state, const std::string &parameter_name,
    const ScalarAdamPriorState &prior_state,
    ScalarAdamWeightDecay weight_decay) {
  const auto *gradient_entry =
      step.backward_result().gradient_registry().find(parameter_name);
  REQUIRE(gradient_entry != nullptr);
  const float gradient = opt_support::download(gradient_entry->view()).front();
  const opt_support::ScalarAdamStep expected = opt_support::adamw_scalar_update(
      prior_state.old_value, gradient, prior_state.old_first_moment,
      prior_state.old_second_moment, prior_state.old_first_product,
      prior_state.old_second_product, opt_support::adamw32_configuration(),
      weight_decay.enabled);
  opt_support::require_close(after.at(parameter_name).front(),
                             expected.parameter);
  const auto &parameter_state =
      opt_support::require_parameter_state(state, parameter_name);
  const float first_moment =
      opt_support::download(parameter_state.first_moment()).front();
  const float second_moment =
      opt_support::download(parameter_state.second_moment()).front();
  opt_support::require_close(first_moment, expected.first_moment);
  opt_support::require_close(second_moment, expected.second_moment);
  return {.expected = expected,
          .first_moment = first_moment,
          .second_moment = second_moment};
}

struct TrainingSourceControl final {
  InitializedTrainingFixture base;
  configuration::AdmittedConfiguration &configuration{base.configuration};
  engine::InitializedEngine &source{base.initialized};
  optimizer::OptimizerState &state{base.state};
  opt_support::TrainingBatch &values{base.values};
  engine::GraphForwardResult cached;
  opt_support::TensorMap parameters;
  opt_support::LiveOwnershipSnapshot snapshot;
  std::string tag;

  explicit TrainingSourceControl(std::string cache_tag)
      : base(training_configuration()),
        cached(engine::forward(source, input_view(values), cache_tag)),
        parameters(opt_support::parameter_values(source.parameter_registry())),
        snapshot(opt_support::capture_live_ownership(source, state)),
        tag(std::move(cache_tag)) {}

  TrainingSourceControl(const TrainingSourceControl &) = delete;
  TrainingSourceControl &operator=(const TrainingSourceControl &) = delete;
  TrainingSourceControl(TrainingSourceControl &&) = delete;
  TrainingSourceControl &operator=(TrainingSourceControl &&) = delete;

  [[nodiscard]] runner::TrainingBatch batch(const std::string &identity,
                                            engine::GraphTarget target_view) {
    return runner::TrainingBatch{
        input_view(values), target_view, identity,
        optimizer::test_support::synthetic_transaction()};
  }

  void expect_unchanged() {
    CHECK(opt_support::parameter_values(source.parameter_registry()) ==
          parameters);
    opt_support::require_live_ownership_unchanged(source, state, snapshot);
    CHECK_NOTHROW(static_cast<void>(
        engine::backward(source, cached, target(values), tag)));
  }
};

TEST_CASE("Should compose resident training when two physical steps execute") {
  // Given: one initialized graph, resident optimizer state, and fixed batch.
  InitializedTrainingFixture fixture;
  auto &initialized = fixture.initialized;
  auto &state = fixture.state;
  const auto &values = fixture.values;
  const opt_support::TensorMap before =
      opt_support::parameter_values(initialized.parameter_registry());
  const std::string initial_generation =
      initialized.parameter_generation_identity().value();

  // When: the runner executes the first currently admitted all-active step.
  const runner::TrainingStepResult initial_step =
      run_default_adamw_step(initialized, state, values,
                             "runner.train.00000000", initial_generation, 1U);

  // Then: adoption is generation-bound and the independent fp32 Adam equation
  // matches one non-decayed output-bias element.
  CHECK(initial_step.adoption_receipt().result_generation() ==
        initialized.parameter_generation_identity());
  CHECK(state.parameter_generation_identity() ==
        initialized.parameter_generation_identity());
  const engine::EngineStateDump initial_checkpoint =
      engine::dump_state(initialized);
  CHECK(initial_checkpoint.artifact().parameter_generation_identity() ==
        initialized.parameter_generation_identity());
  CHECK(initial_checkpoint.artifact().parameter_fingerprint() !=
        initialized.parameter_generation_identity().value());
  CHECK(initial_step.backward_result()
            .gradient_registry()
            .source_parameter_generation_identity()
            .value() == initial_generation);
  const opt_support::TensorMap after_initial_step =
      opt_support::parameter_values(initialized.parameter_registry());
  const auto initial_bias = verify_adamw_scalar_step(
      initial_step, after_initial_step, state, "output_projection.bias",
      {.old_value = before.at("output_projection.bias").front()},
      {.enabled = false});

  // Cohort 4 is active, so its up-projection weight must take an AdamW step.
  // A nonuniform freeze request is covered separately by the freeze-selection
  // refusal.
  static_cast<void>(verify_adamw_scalar_step(
      initial_step, after_initial_step, state,
      "blocks.00000000.up_projection.weight",
      {.old_value = before.at("blocks.00000000.up_projection.weight").front()},
      {.enabled = true}));

  const float old_value =
      after_initial_step.at("output_projection.bias").front();
  const float old_first_moment = initial_bias.first_moment;
  const float old_second_moment = initial_bias.second_moment;
  const float old_first_product =
      opt_support::download(state.cohort_ages().first_beta_product())[9U];
  const float old_second_product =
      opt_support::download(state.cohort_ages().second_beta_product())[9U];
  const std::string prior_generation =
      initialized.parameter_generation_identity().value();

  // When: the same physical batch advances every cohort on a second step.
  const runner::TrainingStepResult second_step =
      run_default_adamw_step(initialized, state, values,
                             "runner.train.00000001", prior_generation, 2U);

  // Then: cache cleanup permits the second forward and age two uses its own old
  // moments/products, not the root receipt, for correction.
  CHECK(initialized.parameter_generation_identity().value() !=
        prior_generation);
  const opt_support::TensorMap after_second_step =
      opt_support::parameter_values(initialized.parameter_registry());
  const auto second_bias = verify_adamw_scalar_step(
      second_step, after_second_step, state, "output_projection.bias",
      {.old_value = old_value,
       .old_first_moment = old_first_moment,
       .old_second_moment = old_second_moment,
       .old_first_product = old_first_product,
       .old_second_product = old_second_product},
      {.enabled = false});
  opt_support::require_close(
      opt_support::download(state.cohort_ages().first_beta_product())[9U],
      second_bias.expected.first_product);
  opt_support::require_close(
      opt_support::download(state.cohort_ages().second_beta_product())[9U],
      second_bias.expected.second_product);
  CHECK(std::isfinite(
      opt_support::download(second_step.backward_result().loss()).front()));

#ifdef KOKKOS_ENABLE_HIP
  CHECK(backend::detail::runtime_architecture().starts_with("gfx1151"));
#elifdef KOKKOS_ENABLE_OPENMP
  CHECK(backend::detail::runtime_architecture() == "openmp_cpu");
#endif
}

TEST_CASE("Should preserve atomic cache ownership when training adoption "
          "succeeds or refuses") {
  // Given: two complete candidates from the live state, one candidate from an
  // independently owned but otherwise matching state, and one live cache.
  InitializedTrainingFixture fixture;
  auto &initialized = fixture.initialized;
  auto &state = fixture.state;
  const auto &values = fixture.values;
  const engine::GraphForwardResult gradient_forward =
      engine::forward(initialized, input_view(values), "runner.adopt.gradient");
  const engine::GraphBackwardResult backward = engine::backward(
      initialized, gradient_forward, target(values), "runner.adopt.gradient");
  const auto make_candidate =
      [&](const optimizer::OptimizerState &target_state) {
        return optimizer::apply_step(
            initialized.model_configuration(),
            opt_support::adamw32_configuration(),
            initialized.parameter_registry(), backward.gradient_registry(),
            target_state, optimizer::OptimizerFreezeSelection({}),
            optimizer::test_support::synthetic_transaction());
      };
  optimizer::OptimizerStepCandidate accepted = make_candidate(state);
  optimizer::OptimizerStepCandidate stale = make_candidate(state);
  optimizer::OptimizerStepCandidate independent = [&] {
    optimizer::OptimizerState independent_state = optimizer::create_state(
        initialized.model_configuration(), opt_support::adamw32_configuration(),
        initialized.parameter_registry());
    return make_candidate(independent_state);
  }();

  REQUIRE(independent.source_parameter_generation_identity() ==
          initialized.parameter_generation_identity());
  REQUIRE(independent.source_update_count() ==
          state.cohort_ages().update_count());
  const auto root_snapshot =
      opt_support::capture_live_ownership(initialized, state);
  CHECK(accepted.source_optimizer_state_identity() ==
        root_snapshot.state_identity);
  CHECK(accepted.optimizer_state().state_identity() !=
        root_snapshot.state_identity);

  // When: require_training_error exercises the stated case inputs.
  // Then: matching generation/count/variant values cannot authorize a
  // candidate built from a different optimizer-state snapshot. Its source
  // snapshot is already destroyed, so the candidate itself must retain that
  // authority through refusal. Live allocations and authority stay unchanged.
  require_training_error(
      [&] {
        static_cast<void>(runner::adopt_optimizer_candidate(
            initialized, state, std::move(independent)));
      },
      runner::TrainingErrorCode::stale_optimizer_candidate);
  opt_support::require_live_ownership_unchanged(initialized, state,
                                                root_snapshot);

  const engine::GraphForwardResult invalidated = engine::forward(
      initialized, input_view(values), "runner.adopt.invalidate");
  const contracts::training::OptimizerStateIdentity accepted_identity =
      accepted.optimizer_state().state_identity();

  // When: the runner validates then commits the first complete candidate.
  const runner::OptimizerAdoptionReceipt receipt =
      runner::adopt_optimizer_candidate(initialized, state,
                                        std::move(accepted));

  // Then: parameter/state adoption agrees and only successful commit clears
  // the old generation's cache.
  CHECK(receipt.result_generation() ==
        initialized.parameter_generation_identity());
  CHECK(receipt.source_generation() != receipt.result_generation());
  CHECK(state.parameter_generation_identity() ==
        initialized.parameter_generation_identity());
  CHECK(state.state_identity() == accepted_identity);
  opt_support::require_engine_error(
      [&] {
        static_cast<void>(engine::backward(initialized, invalidated,
                                           target(values),
                                           "runner.adopt.invalidate"));
      },
      engine::EngineErrorCode::stale_or_missing_activation_cache);

  const engine::GraphForwardResult preserved =
      engine::forward(initialized, input_view(values), "runner.adopt.preserve");
  const auto preserved_snapshot =
      opt_support::capture_live_ownership(initialized, state);

  // When: require_training_error exercises the stated case inputs.
  // Then: the second source is now stale and refusal changes no live
  // parameters, optimizer state, or outstanding activation-cache authority.
  require_training_error(
      [&] {
        static_cast<void>(runner::adopt_optimizer_candidate(initialized, state,
                                                            std::move(stale)));
      },
      runner::TrainingErrorCode::stale_optimizer_candidate);
  opt_support::require_live_ownership_unchanged(initialized, state,
                                                preserved_snapshot);
  CHECK_NOTHROW(static_cast<void>(engine::backward(
      initialized, preserved, target(values), "runner.adopt.preserve")));

  // Given: the live state is coherent and no activation cache is outstanding.
  const auto failure_snapshot =
      opt_support::capture_live_ownership(initialized, state);
  const backend::DeviceFloatStorage wrong_target = support::upload(
      std::array<float, 2U>{0.5F, -0.25F}, "runner_wrong_target");

  // When: opt_support::require_engine_error exercises the stated case inputs.
  // Then: a post-forward target refusal restores the empty cache and
  // preserves every live generation/state allocation for a clean retry.
  opt_support::require_engine_error(
      [&] {
        static_cast<void>(runner::run_training_step(
            initialized, input_view(values),
            engine::GraphTarget(opt_support::view(
                wrong_target, std::array<std::uint64_t, 2U>{1U, 2U})),
            "runner.failure.rollback", state,
            opt_support::adamw32_configuration(),
            optimizer::OptimizerFreezeSelection({}),
            optimizer::test_support::synthetic_transaction()));
      },
      engine::EngineErrorCode::graph_operation_refused);
  opt_support::require_live_ownership_unchanged(initialized, state,
                                                failure_snapshot);
  const engine::GraphForwardResult retry =
      engine::forward(initialized, input_view(values), "runner.failure.retry");
  CHECK_NOTHROW(static_cast<void>(engine::backward(
      initialized, retry, target(values), "runner.failure.retry")));
}

TEST_CASE(
    "Should return only the final generation when ordered training completes") {
  // Given: one live source with an unconsumed forward cache and two batches.
  TrainingSourceControl control("source.cached");
  const std::array batches{
      control.batch("train.00000000", target(control.values)),
      control.batch("train.00000001", target(control.values))};

  // When: the request executes both steps on its private retained owner.
  const auto result =
      runner::run_training(control.configuration, control.source, control.state,
                           batches, optimizer::OptimizerFreezeSelection({}));

  // Then: only the returned owner advances, and the source cache still works.
  REQUIRE(result.receipts().size() == 2U);
  REQUIRE(result.losses().size() == 2U);
  CHECK(result.receipts()[0].source_generation().value() ==
        control.snapshot.generation);
  CHECK(result.receipts()[1].source_generation() ==
        result.receipts()[0].result_generation());
  CHECK(result.receipts()[1].result_generation() ==
        result.engine().parameter_generation_identity());
  CHECK(result.optimizer_state().cohort_ages().update_count() == 2U);
  CHECK(result.optimizer_state().parameter_generation_identity() ==
        result.engine().parameter_generation_identity());
  CHECK(std::isfinite(result.losses()[0]));
  CHECK(std::isfinite(result.losses()[1]));
  control.expect_unchanged();
}

TEST_CASE("Should preserve the source when a later training batch refuses") {
  // Given: a valid first batch and a shape-invalid second target.
  TrainingSourceControl control("source.rollback");
  const auto wrong_target = support::upload(std::array<float, 2U>{0.0F, 0.0F},
                                            "train.invalid.target");
  const std::array batches{
      control.batch("train.00000000", target(control.values)),
      control.batch("train.00000001",
                    engine::GraphTarget(opt_support::view(
                        wrong_target, std::array<std::uint64_t, 2U>{1U, 2U})))};

  // When: the second step refuses after a private first-step adoption.
  opt_support::require_engine_error(
      [&] {
        static_cast<void>(runner::run_training(
            control.configuration, control.source, control.state, batches,
            optimizer::OptimizerFreezeSelection({})));
      },
      engine::EngineErrorCode::graph_operation_refused);

  // Then: no private update or cache invalidation escaped to the source.
  control.expect_unchanged();
}

} // namespace
