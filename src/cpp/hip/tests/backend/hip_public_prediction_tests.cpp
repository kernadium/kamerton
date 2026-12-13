#include "doctest/doctest.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "../engine/engine_test_support.hpp"
#include "../engine/resident_prediction_public_consumer.hpp"
#include "../optimizer/optimizer_state_test_support.hpp"
#include "hip_device_test_support.hpp"
#include "kamerton/hip/engine/engine.hpp"
#include "kamerton/hip/optimizer/optimizer.hpp"
#include "optimizer/hip_optimizer_route_test_support.hpp"

namespace {
namespace engine = kamerton::hip::engine;
namespace support = kamerton::hip::backend::test_support;
namespace dtypes = kamerton::dtypes;

auto prediction_configuration() {
  auto payload = engine::test_support::tiny_payload(true, 8U);
  engine::test_support::replace_once(
      payload,
      R"("execution_configuration":{"accumulation_dtype":"fp64","backend_id":"none","compute_dtype":"bf16","configuration_id":"scen001_benign_mse_output_bias_bf16","device_id":"none","engine_id":"none","master_dtype":"fp32","materialization_permission":"none","provider_id":"none","storage_dtype":"bf16","target_id":"none"})",
      R"("execution_configuration":{"accumulation_dtype":"fp32","backend_id":"rocm_hip","compute_dtype":"bf16","configuration_id":"cpp_hip_rocm_gfx1151_bf16","device_id":"gfx1151","engine_id":"cpp_hip","master_dtype":"fp32","materialization_permission":"forbid","provider_id":"hipblaslt","storage_dtype":"bf16","target_id":"gpu"})");
  engine::test_support::replace_once(payload, "\"input_width\":1",
                                     "\"input_width\":8");
  engine::test_support::replace_once(payload, "\"intermediate_width\":1",
                                     "\"intermediate_width\":8");
  engine::test_support::replace_once(payload, "\"model_width\":1",
                                     "\"model_width\":8");
  engine::test_support::replace_once(payload,
                                     "\"loss_identity\":\"mean_squared_error\"",
                                     "\"loss_identity\":null");
  return engine::test_support::admit_payload(payload);
}

void require_bf16_equal(const engine::GraphOutput &actual,
                        const engine::GraphOutput &expected) {
  const auto &actual_tensor =
      std::get<dtypes::OwnedTensor<dtypes::BFloat16>>(actual);
  const auto &expected_tensor =
      std::get<dtypes::OwnedTensor<dtypes::BFloat16>>(expected);
  CHECK(actual_tensor.shape() == expected_tensor.shape());
  REQUIRE(actual_tensor.values().size() == expected_tensor.values().size());
  for (std::size_t index = 0U; index < actual_tensor.values().size(); ++index) {
    CHECK(actual_tensor.values()[index].bits() ==
          expected_tensor.values()[index].bits());
  }
}

void require_stale_prediction(engine::ResidentPredictionOwner &resident,
                              const dtypes::TensorView<float> &input,
                              const char *failure_message) {
  try {
    static_cast<void>(resident.predict(input));
    FAIL(failure_message);
  } catch (const engine::EngineError &error) {
    CHECK(error.code() ==
          engine::EngineErrorCode::parameter_generation_mismatch);
  }
}

TEST_CASE("Should publish the actual last prefix when a public-only library "
          "consumer repeats distinct inputs") {
  // Given: Real execution weights and four distinct inputs; the consumer TU has
  // only public engine headers, with no runner or backend-private dependency.
  const auto configuration = prediction_configuration();
  const auto weights = engine::initialize(
      configuration, engine::test_support::initialization(7U));
  const std::array<std::array<float, 8U>, 4U> cycle{{
      {0.25F, -0.5F, 0.125F, -0.25F, 0.5F, -0.125F, 0.375F, -0.375F},
      {-0.25F, 0.5F, -0.125F, 0.25F, -0.5F, 0.125F, -0.375F, 0.375F},
      {0.5F, 0.25F, -0.5F, -0.25F, 0.125F, 0.375F, -0.125F, -0.375F},
      {-0.5F, -0.25F, 0.5F, 0.25F, -0.125F, -0.375F, 0.125F, 0.375F},
  }};
  for (const std::size_t count : {7U, 10U}) {
    CAPTURE(count);
    std::vector<dtypes::TensorView<float>> inputs;
    for (std::size_t index = 0U; index < count; ++index) {
      inputs.push_back(support::contiguous(
          cycle[index % cycle.size()], std::array<std::uint64_t, 2U>{1U, 8U}));
    }
    // When: The engine's library owner runs the complete non-divisible prefix.
    const auto result =
        engine::public_consumer::predict_sequence(weights, inputs);
    // Then: Actual BF16 output storage equals a fresh single-input resident
    // owner on the final input, without optimizer, loss, or backward cache.
    engine::ResidentPredictionOwner fresh(weights, inputs.back());
    const auto expected = fresh.predict(inputs.back());
    require_bf16_equal(result, expected);
  }
}

TEST_CASE("Should refuse stale prediction when external training adopts a new "
          "generation") {
  // Given: actual execution weights, an optimizer and one prepared public
  // owner.
  auto payload = engine::test_support::text(
      kamerton::configuration::serialize_configuration(
          prediction_configuration()));
  engine::test_support::replace_once(
      payload, "\"optimizer_configuration\":null",
      "\"optimizer_configuration\":" +
          std::string(engine::test_support::current_optimizer_payload));
  engine::test_support::replace_once(
      payload, "\"loss_identity\":null",
      "\"loss_identity\":\"mean_squared_error\"");
  const auto configuration = engine::test_support::admit_payload(payload);
  auto weights = engine::initialize(configuration,
                                    engine::test_support::initialization(7U));
  const std::array<float, 8U> values{0.25F, -0.5F,   0.125F, -0.25F,
                                     0.5F,  -0.125F, 0.375F, -0.375F};
  const auto input =
      support::contiguous(values, std::array<std::uint64_t, 2U>{1U, 8U});
  engine::ResidentPredictionOwner resident(weights, input);
  const auto before = resident.predict(input);
  namespace optimizer = kamerton::hip::optimizer;
  const auto state =
      optimizer::create_state(configuration, weights.parameter_registry());
  const auto gradients =
      optimizer::optimizer_state_test_support::deterministic_gradients(
          weights.parameter_registry());
  // When: a real device optimizer transaction is atomically adopted by the
  // source.
  auto candidate =
      kamerton::hip::backend::optimizer_route_test_support::device_step(
          configuration,
          {.input_sha256 = std::string(64U, 'a'),
           .target_sha256 = std::string(64U, 'b'),
           .freeze_selection_sha256 = std::nullopt},
          weights.parameter_registry(), gradients, state,
          optimizer::OptimizerFreezeSelection({}));
  auto [parameters, next_state] = std::move(candidate).release();
  static_cast<void>(next_state);
  engine::adopt_parameters(weights, std::move(parameters));
  // Then: stale predictions refuse until the caller explicitly adopts weights.
  require_stale_prediction(
      resident, input,
      "old prepared weights must not survive an external update silently");
  CHECK(resident.completed_forward_count() == 1U);
  resident.adopt_weights(weights, input);
  const auto actual = resident.predict(input);
  engine::ResidentPredictionOwner fresh(weights, input);
  const auto expected = fresh.predict(input);
  require_bf16_equal(actual, expected);
  CHECK_FALSE(std::ranges::equal(
      std::get<dtypes::OwnedTensor<dtypes::BFloat16>>(before).values(),
      std::get<dtypes::OwnedTensor<dtypes::BFloat16>>(actual).values(),
      [](dtypes::BFloat16 left, dtypes::BFloat16 right) {
        return left.bits() == right.bits();
      }));
}

TEST_CASE("Should invalidate prepared weights when state adoption repeats a "
          "generation label") {
  // Given: loading the same authenticated generation still constitutes an
  // adoption.
  const auto configuration = prediction_configuration();
  auto weights = engine::initialize(configuration,
                                    engine::test_support::initialization(7U));
  const std::array<float, 8U> values{0.25F, -0.5F,   0.125F, -0.25F,
                                     0.5F,  -0.125F, 0.375F, -0.375F};
  const auto input = support::contiguous(values, {1U, 8U});
  engine::ResidentPredictionOwner resident(weights, input);
  const auto dump = engine::dump_state(weights);
  // When: authenticated state is loaded, even with its original generation
  // label.
  engine::load_state(weights, dump.bytes(), dump.artifact());
  // Then: token freshness cannot be forged by copying the generation label.
  require_stale_prediction(resident, input,
                           "state load must invalidate the old prepared owner");
  resident.adopt_weights(weights, input);
  CHECK_NOTHROW(static_cast<void>(resident.predict(input)));
}

TEST_CASE("Should refuse old prepared weights when source move assignment "
          "replaces its token") {
  // Given: independent sources can legitimately have equal generation
  // labels/counters.
  const auto configuration = prediction_configuration();
  const std::array<float, 8U> values{0.25F, -0.5F,   0.125F, -0.25F,
                                     0.5F,  -0.125F, 0.375F, -0.375F};
  const auto input = support::contiguous(values, {1U, 8U});
  for (const auto seed : {7U, 11U}) {
    CAPTURE(seed);
    auto weights = engine::initialize(configuration,
                                      engine::test_support::initialization(7U));
    engine::ResidentPredictionOwner resident(weights, input);
    auto replacement = engine::initialize(
        configuration, engine::test_support::initialization(seed));
    // When: public move assignment replaces the source's complete contents.
    weights = std::move(replacement);
    // Then: the old shared token is retired, not falsely fresh through its
    // equal value.
    require_stale_prediction(
        resident, input,
        "source move assignment must invalidate old prepared owners");
    resident.adopt_weights(weights, input);
    CHECK_NOTHROW(static_cast<void>(resident.predict(input)));
  }
}

TEST_CASE("Should retain safe prediction ownership when the source moves and "
          "is destroyed") {
  // Given: the source lifetime is not borrowed by the immutable owner.
  const auto configuration = prediction_configuration();
  const std::array<float, 8U> values{0.25F, -0.5F,   0.125F, -0.25F,
                                     0.5F,  -0.125F, 0.375F, -0.375F};
  const auto input =
      support::contiguous(values, std::array<std::uint64_t, 2U>{1U, 8U});
  auto resident = [&] {
    auto weights = engine::initialize(configuration,
                                      engine::test_support::initialization(7U));
    engine::ResidentPredictionOwner owner(weights, input);
    auto moved = std::move(weights);
    // When: a moved source retains the same token and then leaves scope.
    static_cast<void>(moved);
    return owner;
  }();
  // Then: actual prediction is safe after both source objects are destroyed.
  CHECK_NOTHROW(static_cast<void>(resident.predict(input)));
  CHECK(resident.completed_forward_count() == 1U);
}

TEST_CASE("Should refuse moved-from sources when parameter adoption or "
          "resident preparation is requested") {
  // Given: A valid source whose token/registry have already moved to another
  // owner.
  const auto configuration = prediction_configuration();
  auto source = engine::initialize(configuration,
                                   engine::test_support::initialization(7U));
  auto destination = std::move(source);
  const std::array<float, 8U> values{0.25F, -0.5F,   0.125F, -0.25F,
                                     0.5F,  -0.125F, 0.375F, -0.375F};
  const auto input =
      support::contiguous(values, std::array<std::uint64_t, 2U>{1U, 8U});
  // When: either public materialization boundary receives the moved source.
  // Then: neither boundary dereferences an absent token.
  SUBCASE("resident preparation") {
    CHECK_THROWS_WITH_AS(engine::ResidentPredictionOwner(source, input),
                         "resident prediction refuses a moved-from engine",
                         engine::EngineError);
  }
  SUBCASE("parameter adoption") {
    std::vector<engine::ParameterRegistryEntry> entries;
    for (const auto &entry : destination.parameter_registry().entries()) {
      entries.push_back(engine::detail::ParameterRegistryBuilder::entry(
          entry.descriptor(),
          std::vector<float>(entry.tensor().values().begin(),
                             entry.tensor().values().end())));
    }
    auto parameters =
        engine::detail::ParameterRegistryBuilder::registry(std::move(entries));
    CHECK_THROWS_WITH_AS(
        engine::adopt_parameters(source, std::move(parameters)),
        "parameter adoption refuses a moved-from engine", engine::EngineError);
  }
}

TEST_CASE("Should preserve a typed stale-owner failure when a capability cycle "
          "cannot execute") {
  // Given: An actually prepared owner invalidated by authenticated state load.
  const auto configuration = prediction_configuration();
  auto weights = engine::initialize(configuration,
                                    engine::test_support::initialization(7U));
  const std::array<float, 8U> first{0.25F, -0.5F,   0.125F, -0.25F,
                                    0.5F,  -0.125F, 0.375F, -0.375F};
  const std::array<float, 8U> second{-0.25F, 0.5F,   -0.125F, 0.25F,
                                     -0.5F,  0.125F, -0.375F, 0.375F};
  const std::array inputs{
      support::contiguous(first, std::array<std::uint64_t, 2U>{1U, 8U}),
      support::contiguous(second, std::array<std::uint64_t, 2U>{1U, 8U})};
  engine::ResidentPredictionOwner resident(weights, inputs[0]);
  const auto dump = engine::dump_state(weights);
  engine::load_state(weights, dump.bytes(), dump.artifact());
  // When: Discovery tries its real K-cycle, failure is not lack of a backend.
  try {
    static_cast<void>(resident.observe_resident_forward_sequence(inputs));
    FAIL("a failed resident probe must not silently become not_started");
  } catch (const engine::EngineError &error) {
    // Then: Preserve the original typed cause and do not claim a completed
    // call.
    CHECK(error.code() ==
          engine::EngineErrorCode::parameter_generation_mismatch);
  }
  CHECK(resident.completed_forward_count() == 0U);
}

} // namespace
