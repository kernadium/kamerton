#include "doctest/doctest.h"

#include <Kokkos_Core.hpp>

#include <array>
#include <bit>
#include <cstdint>
#include <ranges>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "../../../test/current_configuration_test_support.hpp"
#include "../optimizer/optimizer_test_support.hpp"
#include "../optimizer/transaction_test_support.hpp"
#include "device_port.hpp"
#include "kamerton/kokkos/engine/error.hpp"
#include "kamerton/kokkos/optimizer/persistence.hpp"
#include "kamerton/kokkos/runner/training.hpp"
#include "kokkos_device_test_support.hpp"

namespace {
namespace configuration = kamerton::kokkos::configuration;
namespace engine = kamerton::kokkos::engine;
namespace optimizer = kamerton::kokkos::optimizer;
namespace opt_support = kamerton::kokkos::optimizer::test_support;
namespace runner = kamerton::kokkos::runner;
namespace support = kamerton::kokkos::backend::test_support;
namespace input_support = kamerton::configuration::test_support;

kamerton::kokkos::backend::DeviceTensorView
input_view(const kamerton::kokkos::backend::DeviceFloatStorage &storage) {
  return support::matrix_view(storage, 1U, 2U);
}

/** One admitted two-step fixture, shared by the three independent behaviors. */
struct ResidentFixture final {
  configuration::AdmittedConfiguration admitted;
  engine::InitializedEngine source;
  optimizer::OptimizerState state;
  kamerton::kokkos::backend::DeviceFloatStorage input;
  kamerton::kokkos::backend::DeviceFloatStorage target;
  std::array<runner::TrainingBatch, 2U> batches;
  optimizer::OptimizerFreezeSelection freeze{std::vector<std::uint64_t>{}};

  ResidentFixture(configuration::NumericDataType mode,
                  configuration::OptimizerVariant variant =
                      configuration::OptimizerVariant::adamw32)
      : admitted(opt_support::training_configuration(opt_support::unit_model(),
                                                     mode, 1, variant)),
        source(
            engine::initialize(admitted, input_support::initialization(31U))),
        state(optimizer::create_state(admitted.model_configuration(),
                                      *admitted.optimizer_configuration(),
                                      source.parameter_registry())),
        input(support::upload(std::array{0.25F, -0.5F}, "resident.input")),
        target(support::upload(std::array{0.5F, -0.25F}, "resident.target")),
        batches{
            {{input_view(input), engine::GraphTarget(input_view(target)),
              "resident.0",
              optimizer::test_support::synthetic_transaction("resident.0")},
             {input_view(input), engine::GraphTarget(input_view(target)),
              "resident.1",
              optimizer::test_support::synthetic_transaction("resident.1")}}} {}
};

struct RetainedSourceCheck final {
  ResidentFixture &fixture;
  engine::ParameterGenerationIdentity generation;
  decltype(std::declval<const optimizer::OptimizerState &>()
               .state_identity()) identity;
  engine::EngineStateDump parameters;
  std::string cache_tag;
  engine::GraphForwardResult cached;
  runner::ResidentTrainingOwner owner;

  RetainedSourceCheck(ResidentFixture &owner_fixture, std::string tag)
      : fixture(owner_fixture),
        generation(fixture.source.parameter_generation_identity()),
        identity(fixture.state.state_identity()),
        parameters(engine::dump_state(fixture.source)),
        cache_tag(std::move(tag)),
        cached(engine::forward(fixture.source, input_view(fixture.input),
                               cache_tag)),
        owner(runner::ResidentTrainingOwner::retain_source(
            fixture.admitted, fixture.source, fixture.state, fixture.freeze)) {}

  void expect_unchanged() {
    CHECK(fixture.source.parameter_generation_identity() == generation);
    CHECK(fixture.state.state_identity() == identity);
    CHECK(fixture.state.cohort_ages().update_count() == 0U);
    const auto unchanged = engine::dump_state(fixture.source);
    CHECK(std::ranges::equal(parameters.bytes(), unchanged.bytes()));
    CHECK_NOTHROW(static_cast<void>(engine::backward(
        fixture.source, cached, engine::GraphTarget(input_view(fixture.target)),
        cache_tag)));
  }
};

// Compare exact logical FP32/BF16 stores without converting BF16 to host FP32.
std::vector<std::uint32_t> output_bits(const engine::GraphOutputView &output) {
  return std::visit(
      [](const auto &view) {
        const auto values = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace{}, view.storage());
        std::vector<std::uint32_t> bits;
        bits.reserve(values.extent(0));
        for (std::size_t index = 0U; index < values.extent(0); ++index) {
          const auto value = values(index);
          if constexpr (std::is_same_v<std::remove_cv_t<decltype(value)>,
                                       float>) {
            bits.push_back(std::bit_cast<std::uint32_t>(value));
          } else {
            bits.push_back(std::bit_cast<std::uint16_t>(value));
          }
        }
        return bits;
      },
      output);
}

TEST_CASE("Should execute Kokkos resident predict without checkpoint transfers "
          "when training runs from current masters") {
  for (const auto mode : {configuration::NumericDataType::fp32,
                          configuration::NumericDataType::bf16}) {
    const auto case_id = std::string(configuration::identifier(mode));
    SUBCASE(case_id.c_str()) {
      // Given: admitted device state and the ordinary weights-only refusal.
      ResidentFixture fixture(mode);
      CHECK_THROWS_AS(engine::ResidentPredictionOwner(
                          fixture.source, input_view(fixture.input)),
                      engine::EngineError);
      auto reference = engine::initialize(fixture.admitted,
                                          input_support::initialization(31U));
      auto reference_state =
          optimizer::create_state(fixture.admitted.model_configuration(),
                                  *fixture.admitted.optimizer_configuration(),
                                  reference.parameter_registry());
      optimizer::detail::reset_device_port_instrumentation_for_testing();
      auto owner = runner::ResidentTrainingOwner::retain_source(
          fixture.admitted, fixture.source, fixture.state, fixture.freeze);

      // When: prediction and two separate training chunks use one advancing
      // owner.
      const auto before = owner.predict(input_view(fixture.input));
      const auto initial_bits = output_bits(before.output());
      owner.run(std::span(fixture.batches).first(1U));
      owner.run(std::span(fixture.batches).last(1U));
      const auto after = owner.predict(input_view(fixture.input));

      // Then: completion is real and the current-master graph agrees with an
      // independent ordinary-step composition, including exact BF16 stores.
      CHECK(owner.completed_forward_count() == 2U);
      opt_support::require_transfer_counts(0U, 0U);
      for (const auto &batch : fixture.batches) {
        static_cast<void>(runner::run_training_step(
            reference, batch.input, batch.target, batch.batch_identity,
            reference_state, *fixture.admitted.optimizer_configuration(),
            fixture.freeze, batch.transaction_identity));
      }
      const auto expected = engine::forward(
          reference, input_view(fixture.input), "reference.current");
      CHECK(output_bits(after.output()) == output_bits(expected.output()));
      CHECK(output_bits(before.output()) == initial_bits);
      CHECK(output_bits(after.output()) != initial_bits);
      const auto result = owner.finish();
      CHECK(result.receipts().size() == 2U);
      CHECK(result.optimizer_state().cohort_ages().update_count() == 2U);
      CHECK(result.engine().parameter_generation_identity() ==
            reference.parameter_generation_identity());
      CHECK(result.optimizer_state().parameter_generation_identity() ==
            reference.parameter_generation_identity());
    }
  }
}

TEST_CASE("Should match Kokkos ordinary training without changing source "
          "authority when resident chunks are split") {
  for (const auto &entry :
       kamerton::configuration::test_support::numeric_optimizer_cases()) {
    SUBCASE(std::string(entry.label).c_str()) {
      // Given: one source with an outstanding ordinary reverse authority.
      ResidentFixture fixture(entry.mode, entry.variant);
      RetainedSourceCheck retained(fixture, "source.cached");

      // When: the same admitted prefix is run as 1+1 and as ordinary 2.
      retained.owner.run(std::span(fixture.batches).first(1U));
      retained.owner.run(std::span(fixture.batches).last(1U));
      const auto split = retained.owner.finish();
      const auto ordinary =
          runner::run_training(fixture.admitted, fixture.source, fixture.state,
                               fixture.batches, fixture.freeze);

      // Then: exact state and lineage agree; no wrapper invalidates the
      // source.
      const auto split_parameters = engine::dump_state(split.engine());
      const auto ordinary_parameters = engine::dump_state(ordinary.engine());
      CHECK(std::ranges::equal(split_parameters.bytes(),
                               ordinary_parameters.bytes()));
      const auto split_state = optimizer::dump_state(
          fixture.admitted, split.engine().parameter_registry(),
          split.optimizer_state());
      const auto ordinary_state = optimizer::dump_state(
          fixture.admitted, ordinary.engine().parameter_registry(),
          ordinary.optimizer_state());
      CHECK(std::ranges::equal(split_state.bytes(), ordinary_state.bytes()));
      CHECK(std::ranges::equal(split.losses(), ordinary.losses()));
      REQUIRE(split.receipts().size() == 2U);
      REQUIRE(ordinary.receipts().size() == 2U);
      CHECK(split.receipts()[0].source_generation() == retained.generation);
      CHECK(split.receipts()[1].source_generation() ==
            split.receipts()[0].result_generation());
      CHECK(split.receipts()[1].result_generation() ==
            ordinary.receipts()[1].result_generation());
      CHECK(split.optimizer_state().cohort_ages().update_count() == 2U);
      retained.expect_unchanged();
    }
  }
}

TEST_CASE("Should retire a Kokkos resident owner without publishing partial "
          "state when a later chunk fails") {
  // Given: valid device state and a completed private first step.
  ResidentFixture fixture(configuration::NumericDataType::fp32);
  RetainedSourceCheck retained(fixture, "source.failure");
  retained.owner.run(std::span(fixture.batches).first(1U));
  const auto wrong_storage =
      support::upload(std::array{0.0F}, "resident.wrong_target");
  const kamerton::kokkos::backend::DeviceTensorView wrong_target(
      wrong_storage, support::contiguous_descriptor(
                         wrong_storage, std::array<std::uint64_t, 2U>{1U, 1U}));
  const std::array invalid{runner::TrainingBatch{
      input_view(fixture.input), engine::GraphTarget(wrong_target), "invalid",
      optimizer::test_support::synthetic_transaction()}};

  // When: the next command refuses after forward admission.
  CHECK_THROWS_AS(retained.owner.run(invalid), engine::EngineError);

  // Then: no later command can expose the private update, and the source cache
  // survives.
  CHECK_THROWS_AS(retained.owner.run(std::span(fixture.batches).last(1U)),
                  runner::TrainingError);
  CHECK_THROWS_AS(
      static_cast<void>(retained.owner.predict(input_view(fixture.input))),
      runner::TrainingError);
  CHECK_THROWS_AS(static_cast<void>(retained.owner.finish()),
                  runner::TrainingError);
  retained.expect_unchanged();
}
} // namespace
