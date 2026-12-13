#include "doctest/doctest.h"

#include "../../../source/runner/training/training_internal.hpp"
#include "../../optimizer/optimizer_state_test_support.hpp"
#include "train_test_support.hpp"

namespace {
namespace runner = kamerton::hip::runner;
namespace training = runner::train_step_test_support;
namespace engine = kamerton::hip::engine;
namespace optimizer = kamerton::hip::optimizer;

TEST_CASE("Should transfer owned parameter buffers when native training "
          "adopts a typed optimizer candidate") {
  // Given: each retained reference precision and optimizer produces an owned
  // candidate.
  for (const bool bf16 : {true}) {
    for (const std::string_view optimizer :
         {"adamw32", "hybrid_blockwise_adamw8bit"}) {
      CAPTURE(bf16);
      CAPTURE(optimizer);
      const auto fixture =
          training::training_fixture({.bf16 = bf16,
                                      .loss = "mean_squared_error",
                                      .optimizer = optimizer,
                                      .width = 2U});
      const auto configuration =
          engine::test_support::admit_payload(fixture.configuration);
      const auto &parameters = training::named(fixture.inputs, "parameters");
      auto owner = engine::load_parameters(configuration, parameters.bytes(),
                                           parameters.reference().sha256());
      const auto source = runner::detail::admit_producer_training_state(
          configuration, owner, fixture.inputs);
      const auto &input = training::named(fixture.inputs, "input");
      const auto &target = training::named(fixture.inputs, "target");
      const auto &freeze = training::named(fixture.inputs, "freeze_selection");
      auto candidate =
          optimizer::optimizer_state_test_support::make_aged_host_candidate(
              configuration,
              {.input_sha256 = input.reference().sha256(),
               .target_sha256 = target.reference().sha256(),
               .freeze_selection_sha256 = freeze.reference().sha256()},
              owner.parameter_registry(), source.optimizer_state(), 0.125F,
              false);
      const auto *allocation = candidate.parameter_registry()
                                   .entries()
                                   .front()
                                   .tensor()
                                   .values()
                                   .data();
      const auto generation =
          candidate.parameter_registry().generation_identity();
      const auto fingerprint =
          candidate.parameter_registry().fingerprint_sha256();
      // When: the train path consumes the already admitted candidate directly.
      auto [registry, state] = std::move(candidate).release();
      engine::adopt_parameters(owner, std::move(registry));
      // Then: storage identity itself survives; an encode/decode reload would
      // allocate replacement tensors while the candidate still owned these.
      CHECK(owner.parameter_registry()
                .entries()
                .front()
                .tensor()
                .values()
                .data() == allocation);
      CHECK(owner.parameter_generation_identity() == generation);
      CHECK(owner.parameter_registry().fingerprint_sha256() == fingerprint);
      CHECK(state.parameter_generation_identity() == generation);
      CHECK(state.cohort_ages().update_count() == 1U);
    }
  }
}

TEST_CASE("Should preserve native private state when a foreign typed "
          "parameter inventory is refused") {
  // Given: an admitted engine and a typed registry for a different model width.
  const auto fixture = training::training_fixture({.bf16 = true,
                                                   .loss = "mean_squared_error",
                                                   .optimizer = "adamw32",
                                                   .width = 2U});
  const auto configuration =
      engine::test_support::admit_payload(fixture.configuration);
  const auto &parameters = training::named(fixture.inputs, "parameters");
  auto owner = engine::load_parameters(configuration, parameters.bytes(),
                                       parameters.reference().sha256());
  const auto generation = owner.parameter_generation_identity();
  const auto fingerprint = owner.parameter_registry().fingerprint_sha256();
  const auto *allocation =
      owner.parameter_registry().entries().front().tensor().values().data();
  const auto foreign = engine::test_support::admit_payload(
      training::configuration_json({.bf16 = true,
                                    .loss = "mean_squared_error",
                                    .optimizer = "adamw32",
                                    .width = 3U},
                                   true));
  std::vector<engine::ParameterRegistryEntry> entries;
  for (const auto descriptor : kamerton::configuration::plan_parameter_shapes(
           foreign.model_configuration())) {
    entries.push_back(engine::detail::ParameterRegistryBuilder::entry(
        descriptor,
        std::vector<float>(static_cast<std::size_t>(
                               descriptor.shape().checked_element_count()),
                           0.0F)));
  }
  auto registry =
      engine::detail::ParameterRegistryBuilder::registry(std::move(entries));
  // When: the declared engine interface attempts to adopt the foreign registry.
  try {
    engine::adopt_parameters(owner, std::move(registry));
    FAIL("foreign model inventory was adopted");
  } catch (const engine::EngineError &error) {
    // Then: exact inventory refusal preserves the original state and
    // allocation.
    CHECK(error.code() ==
          engine::EngineErrorCode::parameter_inventory_mismatch);
  }
  CHECK(owner.parameter_generation_identity() == generation);
  CHECK(owner.parameter_registry().fingerprint_sha256() == fingerprint);
  CHECK(owner.parameter_registry().entries().front().tensor().values().data() ==
        allocation);
}

} // namespace
