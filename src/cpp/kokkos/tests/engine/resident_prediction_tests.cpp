#include "doctest/doctest.h"

#include <array>
#include <limits>

#include "../../../test/current_configuration_test_support.hpp"
#include "../../source/engine/graph/resident_prediction_access.hpp"
#include "../../source/engine/runner_access/runner_access.hpp"
#include "../optimizer/transaction_test_support.hpp"
#include "engine_test_support.hpp"
#include "kamerton/contracts/protocol/json.hpp"
#include "kamerton/kokkos/engine/error.hpp"
#include "kamerton/kokkos/engine/resident_prediction.hpp"
#include "kamerton/kokkos/engine/state.hpp"
#include "kamerton/kokkos/optimizer/state.hpp"
#include "kokkos_device_test_support.hpp"

namespace {
namespace backend = kamerton::kokkos::backend;
namespace configuration = kamerton::configuration;
namespace contracts = kamerton::contracts;
namespace engine = kamerton::kokkos::engine;
namespace engine_support = kamerton::kokkos::engine::test_support;
namespace support = backend::test_support;
namespace wire = kamerton::contracts::protocol::detail;

template <typename Value>
concept HasTemporaryOutput =
    requires(Value &&value) { std::move(value).output(); };
static_assert(!HasTemporaryOutput<engine::PredictionResult>);
static_assert(!std::is_copy_constructible_v<engine::PredictionResult>);
static_assert(std::is_nothrow_move_constructible_v<engine::PredictionResult>);

template <typename Entry>
concept ExposesInPlaceParameterWrite =
    requires(const Entry &entry) { entry.view().storage()(0U) = 1.0F; };
// Actual public parameter API: read-only Kokkos Views cannot write an element
// or expose a mutable pointer. Mutation requires an owned generation
// replacement.
static_assert(!ExposesInPlaceParameterWrite<engine::ParameterRegistryEntry>);
static_assert(std::is_assignable_v<
              decltype(std::declval<const backend::DeviceFloatStorage &>()(0U)),
              float>);
static_assert(std::is_same_v<
              decltype(std::declval<const engine::ParameterRegistryEntry &>()
                           .view()
                           .storage()
                           .data()),
              const float *>);

void strip_configuration_field(wire::JsonObject &object, std::string_view key) {
  object
      .values[static_cast<std::size_t>(std::ranges::find(object.names, key) -
                                       object.names.begin())]
      .storage = nullptr;
}

configuration::AdmittedConfiguration
validate_mutated_configuration(const configuration::AdmittedConfiguration &base,
                               bool strip_optimizer, bool strip_loss) {
  auto document =
      wire::parse_protocol_json(configuration::serialize_configuration(base));
  auto &object = std::get<wire::JsonObject>(document.storage);
  if (strip_optimizer) {
    strip_configuration_field(object, "optimizer_configuration");
  }
  if (strip_loss) {
    auto &workload = std::get<wire::JsonObject>(
        object
            .values[static_cast<std::size_t>(
                std::ranges::find(object.names, "workload_configuration") -
                object.names.begin())]
            .storage);
    strip_configuration_field(workload, "loss_identity");
  }
  const auto bytes = wire::canonicalize_protocol_json(document);
  return configuration::validate_configuration(
      configuration::parse_configuration(
          bytes, bytes.size(), kamerton::cryptography::sha256_hex(bytes)));
}

configuration::AdmittedConfiguration
prediction_configuration(configuration::NumericDataType dtype, bool bias) {
  auto configured = configuration::test_support::graph_configuration(
      configuration::ModelConfiguration(3, 5, 7, 2, 2, bias, 1.0e-6), 1,
      configuration::LossIdentity::mean_squared_error, dtype);
  return validate_mutated_configuration(configured, true, true);
}

backend::DeviceTensorView
prediction_view(const backend::DeviceFloatStorage &storage) {
  return support::matrix_view(storage, 1U, 3U);
}

std::vector<std::uint32_t> bits(const engine::GraphOutputView &output) {
  return std::visit(
      [](const auto &typed) {
        const auto values = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace{}, typed.storage());
        std::vector<std::uint32_t> result;
        for (std::size_t index = 0U; index < values.extent(0); ++index) {
          if constexpr (std::is_same_v<typename std::remove_cvref_t<
                                           decltype(typed)>::element_type,
                                       float>) {
            result.push_back(std::bit_cast<std::uint32_t>(values(index)));
          } else {
            result.push_back(std::bit_cast<std::uint16_t>(values(index)));
          }
        }
        return result;
      },
      output);
}

std::vector<std::uint32_t> bits(const engine::PredictionResult &result) {
  return bits(result.output());
}

contracts::StorageIdentity identity(const engine::PredictionResult &result) {
  return std::visit(
      [](const auto &view) { return view.descriptor().storage_identity(); },
      result.output());
}

TEST_CASE("Should refuse stale compute weights when loaded generations require "
          "explicit adoption") {
  // Given: distinct widths and two blocks, for both dtypes and bias selections.
  for (const auto dtype : {configuration::NumericDataType::fp32,
                           configuration::NumericDataType::bf16}) {
    for (const bool bias : {false, true}) {
      CAPTURE(dtype);
      CAPTURE(bias);
      const auto admitted = prediction_configuration(dtype, bias);
      auto source = engine::initialize(
          admitted, configuration::test_support::initialization());
      const auto first =
          support::upload(std::array{0.25F, -0.5F, 0.75F}, "prediction.first");
      const auto second = support::upload(std::array{-0.625F, 0.125F, 0.5F},
                                          "prediction.second");
      engine::ResidentPredictionOwner owner(source, prediction_view(first));
      const auto retained = owner.predict(prediction_view(first));
      const auto retained_bits = bits(retained);
      if (dtype == configuration::NumericDataType::fp32) {
        CHECK(engine::detail::ResidentPredictionAccess::compute_weight_data(
                  owner, "input_projection.weight") ==
              source.parameter_registry()
                  .find("input_projection.weight")
                  ->view()
                  .storage()
                  .data());
      }
      // When: load retires the bound generation without altering live outputs.
      const auto other = engine::initialize(
          admitted, configuration::test_support::initialization(7U));
      const auto changed = engine::dump_state(other);
      engine::load_state(source, changed.bytes(), changed.artifact());
      engine_support::require_engine_error(
          [&] { static_cast<void>(owner.predict(prediction_view(first))); },
          engine::EngineErrorCode::parameter_generation_mismatch);
      CHECK(owner.completed_forward_count() == 1U);
      owner.adopt_weights(source, prediction_view(first));
      for (std::size_t index = 0U; index < 5U; ++index) {
        const auto input = prediction_view(index % 2U == 0U ? second : first);
        auto reference = engine::load_parameters(admitted, changed.bytes(),
                                                 changed.artifact().sha256());
        const auto expected =
            engine::forward(reference, input, "resident.equivalence");
        const auto actual = owner.predict(input);
        // Then: explicit adoption executes the authenticated new generation.
        CHECK(bits(actual) == bits(expected.output()));
        CHECK(identity(actual) != identity(retained));
        CHECK(bits(retained) == retained_bits);
        CHECK(owner.completed_forward_count() == index + 1U);
      }
      // Resident prediction has not installed any training reverse authority.
      CHECK_NOTHROW(static_cast<void>(engine::forward(
          source, prediction_view(first), "independent.training")));
    }
  }
}

TEST_CASE("Should retire a prepared token when state reload reuses the same "
          "generation label") {
  // Given: one owner and its authenticated unchanged source state.
  const auto admitted =
      prediction_configuration(configuration::NumericDataType::fp32, false);
  auto source = engine::initialize(
      admitted, configuration::test_support::initialization());
  const auto input =
      support::upload(std::array{0.25F, -0.5F, 0.75F}, "reload.input");
  engine::ResidentPredictionOwner owner(source, prediction_view(input));
  const auto state = engine::dump_state(source);
  const auto generation = source.parameter_generation_identity();
  // When: a genuine load replaces storage while preserving the declared
  // generation.
  engine::load_state(source, state.bytes(), state.artifact());
  // Then: label equality cannot revive the old preparation token.
  CHECK(source.parameter_generation_identity() == generation);
  CHECK_THROWS_AS(static_cast<void>(owner.predict(prediction_view(input))),
                  engine::EngineError);
  owner.adopt_weights(source, prediction_view(input));
  CHECK_NOTHROW(static_cast<void>(owner.predict(prediction_view(input))));
}

TEST_CASE("Should preserve prediction ownership when bad input or a moved "
          "owner refuses") {
  // Given: one weights-only snapshot and one successful retained output.
  const auto admitted =
      prediction_configuration(configuration::NumericDataType::bf16, true);
  const auto source = engine::initialize(
      admitted, configuration::test_support::initialization());
  const auto input =
      support::upload(std::array{0.25F, -0.5F, 0.75F}, "prediction.valid");
  engine::ResidentPredictionOwner owner(source, prediction_view(input));
  const auto first = owner.predict(prediction_view(input));
  const auto expected = bits(first);
  const auto nonfinite = support::upload(
      std::array{0.25F, std::numeric_limits<float>::infinity(), 0.75F},
      "prediction.bad");
  // When: actual nonfinite arithmetic refuses, completion does not advance.
  CHECK_THROWS_AS(static_cast<void>(owner.predict(prediction_view(nonfinite))),
                  backend::DeviceError);
  CHECK(owner.completed_forward_count() == 1U);
  const auto short_input =
      support::upload(std::array{0.5F}, "prediction.shape");
  const auto wrong = support::matrix_view(short_input, 1U, 1U);
  CHECK_THROWS_AS(static_cast<void>(owner.predict(wrong)), engine::EngineError);
  CHECK_THROWS_AS(engine::ResidentPredictionOwner(source, wrong),
                  engine::EngineError);
  CHECK_THROWS_AS(owner.adopt_weights(source, wrong), engine::EngineError);
  // Then: the same owner remains usable, and moving it transfers all authority.
  CHECK(bits(owner.predict(prediction_view(input))) == expected);
  auto moved = std::move(owner);
  CHECK_THROWS_AS(static_cast<void>(owner.predict(prediction_view(input))),
                  engine::EngineError);
  CHECK(bits(moved.predict(prediction_view(input))) == expected);
  CHECK(moved.completed_forward_count() == 3U);
  CHECK(bits(first) == expected);
}

TEST_CASE("Should retain borrowed FP32 weight storage when the source owner is "
          "destroyed") {
  // Given: a prediction owner that outlives the original registry handles.
  std::optional<engine::ResidentPredictionOwner> owner;
  const auto admitted =
      prediction_configuration(configuration::NumericDataType::fp32, false);
  const auto input =
      support::upload(std::array{0.25F, -0.5F, 0.75F}, "borrow.lifetime");
  const void *original = nullptr;
  std::vector<std::uint32_t> expected;
  {
    auto source = engine::initialize(
        admitted, configuration::test_support::initialization());
    original = source.parameter_registry()
                   .find("input_projection.weight")
                   ->view()
                   .storage()
                   .data();
    owner.emplace(source, prediction_view(input));
    expected = bits(owner->predict(prediction_view(input)));
    auto moved_source = std::move(source);
    CHECK(engine::detail::ResidentPredictionAccess::compute_weight_data(
              *owner, "input_projection.weight") == original);
    CHECK(moved_source.parameter_registry()
              .find("input_projection.weight")
              ->view()
              .storage()
              .data() == original);
  }
  // When: prediction executes after source destruction, no source object is
  // borrowed.
  const auto actual = owner->predict(prediction_view(input));
  // Then: the retained allocation is unchanged and its computation stays exact.
  CHECK(engine::detail::ResidentPredictionAccess::compute_weight_data(
            *owner, "input_projection.weight") == original);
  CHECK(bits(actual) == expected);
}

TEST_CASE("Should preserve a live prediction identity when its result moves "
          "past its owner") {
  // Given: a real completed prediction whose source and prediction owner end.
  std::optional<engine::PredictionResult> result;
  const auto configured =
      prediction_configuration(configuration::NumericDataType::fp32, true);
  const auto input =
      support::upload(std::array{0.25F, -0.5F, 0.75F}, "prediction.lifetime");
  {
    const auto source = engine::initialize(
        configured, configuration::test_support::initialization());
    engine::ResidentPredictionOwner owner(source, prediction_view(input));
    result.emplace(owner.predict(prediction_view(input)));
  }
  const auto expected = bits(*result);
  const auto original_identity = identity(*result);
  CHECK(
      original_identity ==
      engine::detail::ResidentPredictionAccess::owned_output_identity(*result));
  // When: the owning result moves, its opaque live storage identity remains
  // stable.
  auto moved = std::move(*result);
  CHECK_THROWS_AS(static_cast<void>(result->output()), engine::EngineError);
  // Then: fresh borrowed views still authenticate the same live output
  // allocation.
  CHECK(identity(moved) == original_identity);
  CHECK(identity(moved) ==
        engine::detail::ResidentPredictionAccess::owned_output_identity(moved));
  CHECK(bits(moved) == expected);
  const auto moved_view = moved.output();
  CHECK(bits(moved_view) == expected);
}

TEST_CASE("Should refuse a cached return when repeated distinct resident "
          "cycles require real projections") {
  // Given: two immutable inputs with distinct live identities and a real
  // completed output.
  const auto admitted =
      prediction_configuration(configuration::NumericDataType::bf16, true);
  const auto source = engine::initialize(
      admitted, configuration::test_support::initialization());
  const auto first =
      support::upload(std::array{0.25F, -0.5F, 0.75F}, "witness.first");
  const auto second =
      support::upload(std::array{-0.5F, 0.25F, -0.75F}, "witness.second");
  const std::array inputs{prediction_view(first), prediction_view(second)};
  engine::ResidentPredictionOwner owner(source, inputs.front());
  owner.observe_resident_forward_sequence(inputs);
  const auto cached = owner.predict(inputs.front());
  const auto completed = owner.completed_forward_count();
  // When: a planted cached branch bypasses all real low-level projection
  // completions.
  engine::detail::ResidentPredictionAccess::inject_cached_return_once(owner,
                                                                      cached);
  CHECK_THROWS_AS(owner.observe_resident_forward_sequence(inputs),
                  backend::DeviceError);
  // Then: it cannot advertise completion, and ordinary repeated cycles still
  // work.
  CHECK(owner.completed_forward_count() == completed);
  owner.observe_resident_forward_sequence(inputs);
  CHECK(owner.completed_forward_count() == completed + 4U);
}

TEST_CASE("Should retire prediction preparation when the ordinary training "
          "commit adopts an optimizer update") {
  // Given: an inference generation and real training graph with the same
  // initialized parameters.
  const auto admitted =
      prediction_configuration(configuration::NumericDataType::bf16, true);
  auto source = engine::initialize(
      admitted, configuration::test_support::initialization());
  const auto input =
      support::upload(std::array{0.25F, -0.5F, 0.75F}, "update.input");
  const auto target = support::upload(std::array{0.0F, 0.25F}, "update.target");
  const auto training_config =
      kamerton::kokkos::optimizer::test_support::training_configuration(
          source.model_configuration(), configuration::NumericDataType::bf16);
  REQUIRE(training_config.optimizer_configuration().has_value());
  auto training = engine::initialize(
      training_config, configuration::test_support::initialization());
  const auto forward =
      engine::forward(training, prediction_view(input), "resident.update");
  const auto target_view = support::matrix_view(target, 1U, 2U);
  const auto gradients =
      engine::backward(training, forward, target_view, "resident.update");
  const auto &optimizer_config = *training_config.optimizer_configuration();
  const auto state = kamerton::kokkos::optimizer::create_state(
      training.model_configuration(), optimizer_config,
      training.parameter_registry());
  auto update = kamerton::kokkos::optimizer::apply_step(
      training.model_configuration(), optimizer_config,
      training.parameter_registry(), gradients.gradient_registry(), state,
      kamerton::kokkos::optimizer::OptimizerFreezeSelection({}),
      kamerton::kokkos::optimizer::test_support::synthetic_transaction(
          "resident.update"));
  engine::ResidentPredictionOwner owner(source, prediction_view(input));
  const auto retained = owner.predict(prediction_view(input));
  const auto expected = bits(retained);
  // When: the unchanged ordinary training adoption seam commits the real
  // optimizer candidate.
  auto [parameters, next_state] = std::move(update).release();
  engine::detail::RunnerEngineAccess::adopt(source, std::move(parameters));
  // Then: stale preparation refuses until explicit atomic owner adoption.
  CHECK_THROWS_AS(static_cast<void>(owner.predict(prediction_view(input))),
                  engine::EngineError);
  owner.adopt_weights(source, prediction_view(input));
  const auto actual = owner.predict(prediction_view(input));
  const auto reference = engine::forward(source, prediction_view(input),
                                         "resident.updated.reference");
  CHECK(bits(actual) == bits(reference.output()));
  CHECK(bits(retained) == expected);
  CHECK(next_state.cohort_ages().update_count() == 1U);
}

TEST_CASE("Should refuse training workload when a resident prediction snapshot "
          "is requested") {
  // Given: independent loss-only and optimizer-only training declarations.
  for (const std::string mutation : {"loss", "optimizer"}) {
    CAPTURE(mutation);
    const auto original =
        kamerton::kokkos::optimizer::test_support::training_configuration(
            configuration::ModelConfiguration(3, 5, 7, 2, 2, true, 1.0e-6),
            configuration::NumericDataType::fp32);
    REQUIRE(original.optimizer_configuration().has_value());
    const auto admitted = validate_mutated_configuration(
        original, mutation == "loss", mutation == "optimizer");
    REQUIRE(admitted.optimizer_configuration().has_value() ==
            (mutation == "optimizer"));
    REQUIRE(admitted.workload_configuration()->loss_identity().has_value() ==
            (mutation == "loss"));
    const auto training = engine::initialize(
        admitted, configuration::test_support::initialization());
    const auto input =
        support::upload(std::array{0.25F, -0.5F, 0.75F}, "prediction.training");
    // When: resident prediction preparation receives the training source.
    // Then: the library backstop cannot silently discard either form of state.
    CHECK_THROWS_AS(
        engine::ResidentPredictionOwner(training, prediction_view(input)),
        engine::EngineError);
  }
}
} // namespace
