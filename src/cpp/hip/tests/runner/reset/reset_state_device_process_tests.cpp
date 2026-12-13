#include "doctest/doctest.h"

#include "../../optimizer/optimizer_state_test_support.hpp"
#include "../training/train_device_test_support.hpp"
#include "reset_process_test_support.hpp"

using namespace kamerton::hip::runner::reset_process_test_support;

namespace {

/** Authenticated native state one reset transaction consumes. */
struct NativeResetSource final {
  const engine::ParameterRegistry *parameters;
  const optimizer::OptimizerStateAndLedger *state;
  std::span<const std::byte> ledger;
  std::string ledger_sha256;
};

[[nodiscard]] optimizer::OptimizerResetCandidate
reset_once(const config::AdmittedConfiguration &configuration,
           const config::AuthenticatedInitializationRecord &record,
           const NativeResetSource &source,
           std::span<const reset::Coordinate> coordinates) {
  std::vector<optimizer::OptimizerResetCoordinate> selected;
  selected.reserve(coordinates.size());
  for (const auto &coordinate : coordinates) {
    selected.push_back({.block_number = coordinate.block_number,
                        .intermediate_index = coordinate.intermediate_index});
  }
  const auto &generation = source.parameters->generation_identity().value();
  const optimizer::OptimizerResetRequest request(
      std::move(selected),
      std::vector<std::byte>(source.ledger.begin(), source.ledger.end()),
      optimizer::OptimizerResetAuthorityValues(
          std::string(optimizer::reset_configuration_identity),
          configuration.configuration_sha256(), generation,
          record.parameter_seed_identity(), source.ledger_sha256,
          record.sha256(), std::string(64U, 'a'), std::nullopt,
          ::kamerton::configuration::optimizer_reset_prng_semantics_id()));
  const runner::detail::EngineResetMaterial material(configuration, record,
                                                     generation);
  return optimizer::reset_state(configuration, record, *source.parameters,
                                *source.state, request, material);
}

/** The initial native state of one reset fixture. */
struct NativeInitial final {
  config::AdmittedConfiguration configuration;
  config::AuthenticatedInitializationRecord record;
  engine::InitializedEngine owner;
  optimizer::OptimizerStateAndLedger state;
};

[[nodiscard]] NativeInitial native_initial(const reset::ResetFixture &fixture) {
  auto loaded =
      training::load_owner_and_state(fixture.configuration, fixture.inputs);
  const auto &record_input =
      training::named(fixture.inputs, "initialization_record");
  auto record = config::parse_initialization_record(
      record_input.bytes(), record_input.bytes().size(),
      record_input.reference().sha256());
  return {.configuration = std::move(loaded.configuration),
          .record = std::move(record),
          .owner = std::move(loaded.owner),
          .state = std::move(loaded.state)};
}

[[nodiscard]] optimizer::OptimizerResetCandidate
reset_with_fixture_ledger(const NativeInitial &initial,
                          const reset::ResetFixture &fixture,
                          const engine::ParameterRegistry &parameters,
                          const optimizer::OptimizerStateAndLedger &state,
                          std::span<const reset::Coordinate> coordinates) {
  const auto &ledger = training::named(fixture.inputs, "neuron_reset_ledger");
  return reset_once(initial.configuration, initial.record,
                    {.parameters = &parameters,
                     .state = &state,
                     .ledger = ledger.bytes(),
                     .ledger_sha256 = ledger.reference().sha256()},
                    coordinates);
}

TEST_CASE("Should draw the next generation's material when one coordinate is "
          "reset twice") {
  // Given: the width-two initial state and coordinate (0, 0).
  const training::TrainingCase row{.bf16 = true,
                                   .loss = "mean_squared_error",
                                   .optimizer = "adamw32",
                                   .width = 2U};
  const std::array coordinates{
      reset::Coordinate{.block_number = 0U, .intermediate_index = 0U}};
  const auto fixture =
      reset::reset_fixture(row, reset::selection_json(coordinates));
  const auto initial = native_initial(fixture);
  // When: two reset transactions run in sequence, the second consuming the
  // first's complete candidate and its post-reset ledger.
  const auto first = reset_with_fixture_ledger(
      initial, fixture, initial.owner.parameter_registry(), initial.state,
      coordinates);
  const auto second =
      reset_once(initial.configuration, initial.record,
                 {.parameters = &first.parameter_registry(),
                  .state = &first.state_and_ledger(),
                  .ledger = first.generation_ledger_payload(),
                  .ledger_sha256 = first.generation_ledger_sha256()},
                 coordinates);
  // Then: the ledger advanced to generation 2 and the second draw is the
  // independent oracle's generation-2 material (harness
  // reset_material_oracle.py, equal to the canonical reference).
  const auto &model = initial.configuration.model_configuration();
  expect(second.event()
                     .selected_slices()
                     .front()
                     .selection()
                     .neuron_reset_generation == 2U &&
             second.state_and_ledger()
                     .neuron_reset_generation_ledger()
                     .entries()
                     .front()
                     .neuron_reset_generation() == 2U,
         "second reset did not advance the coordinate's generation");
  constexpr std::array<std::uint32_t, 6U> generation_two{
      0x3f4038d0U, 0xbec7ac56U, 0xbe16ade9U,
      0x3f199403U, 0xbdd35d94U, 0x3f38aa00U};
  expect(bits_of(selected_slices(second.parameter_registry(), model,
                                 coordinates.front())) == generation_two,
         "second reset material differs from the generation-2 oracle bits");
  expect(!same_weights(selected_slices(first.parameter_registry(), model,
                                       coordinates.front()),
                       selected_slices(second.parameter_registry(), model,
                                       coordinates.front())),
         "consecutive generations drew identical material");
}

/** One native update from the initial state: nonzero moments and advanced
 * beta products everywhere. */
struct TrainedState final {
  optimizer::OptimizerStepCandidate candidate;
  optimizer::OptimizerStateAndLedger state;
};

[[nodiscard]] TrainedState trained_once(const training::TrainingCase &row,
                                        const reset::ResetFixture &fixture,
                                        const NativeInitial &initial) {
  const auto training_configuration =
      native::admit_payload(training::configuration_json(row, true));
  const auto trainer = engine::load_parameters(
      training_configuration,
      training::named(fixture.inputs, "parameters").bytes(),
      training::named(fixture.inputs, "parameters").reference().sha256());
  const std::string batch(64U, 'c');
  const auto gradients =
      optimizer::optimizer_state_test_support::deterministic_gradients(
          trainer.parameter_registry());
  auto candidate = training::apply_device_optimizer_step(
      training_configuration,
      {.input_sha256 = batch,
       .target_sha256 = std::string(64U, 'd'),
       .freeze_selection_sha256 = std::nullopt},
      trainer.parameter_registry(), gradients, initial.state.optimizer_state(),
      optimizer::OptimizerFreezeSelection({}));
  optimizer::OptimizerStateAndLedger state(
      candidate.optimizer_state(),
      initial.state.neuron_reset_generation_ledger());
  return {.candidate = std::move(candidate), .state = std::move(state)};
}

/** OPT-STATE-001: 256 row-major moment elements share each stored scale. */
constexpr std::size_t q8_block_elements = 256U;

/** Checks v2 selected moment decodes and returns touched q8 blocks. */
[[nodiscard]] std::vector<bool>
expect_selected_reset(std::string_view name, std::span<const float> logical,
                      const optimizer::OptimizerMomentStorage &stored,
                      bool first, const config::ModelConfiguration &model,
                      std::span<const reset::Coordinate> coordinates) {
  const auto *q8 = std::get_if<optimizer::Q8MomentStorage>(&stored);
  std::vector<bool> touched_blocks(
      (logical.size() + q8_block_elements - 1U) / q8_block_elements, false);
  for (std::size_t element = 0U; element < logical.size(); ++element) {
    if (is_selected(name, element, model, coordinates)) {
      CAPTURE(element);
      const float expected =
          q8 != nullptr && !first
              ? q8->moment_scale()[element / q8_block_elements] *
                    std::bit_cast<float>(0x336c3924U)
              : 0.0F;
      expect(q8 == nullptr || q8->moment_code()[element] == (first ? 127U : 0U),
             "a selected q8 moment does not retain its reset code");
      expect(std::bit_cast<std::uint32_t>(logical[element]) ==
                 std::bit_cast<std::uint32_t>(expected),
             "a selected moment differs from the exact reset decode");
      touched_blocks[element / q8_block_elements] = true;
    }
  }
  return touched_blocks;
}

/** Untouched fp32 moments keep their exact bits. */
void expect_dense_untouched(std::string_view name,
                            std::span<const float> previous,
                            std::span<const float> logical,
                            const config::ModelConfiguration &model,
                            std::span<const reset::Coordinate> coordinates) {
  for (std::size_t element = 0U; element < previous.size(); ++element) {
    if (!is_selected(name, element, model, coordinates)) {
      CAPTURE(element);
      expect(std::bit_cast<std::uint32_t>(previous[element]) ==
                 std::bit_cast<std::uint32_t>(logical[element]),
             "reset changed an unselected fp32 moment");
    }
  }
}

/** A q8 block without a selected element keeps its codes and scale; a block
 * holding one is re-encoded as a whole. */
void expect_q8_untouched(const optimizer::Q8MomentStorage &previous,
                         const optimizer::Q8MomentStorage &next,
                         const std::vector<bool> &touched_blocks) {
  expect(next.moment_scale().size() == touched_blocks.size(),
         "q8 block extent differs from the contract block size");
  const std::size_t element_count = previous.moment_code().size();
  for (std::size_t block = 0U; block < touched_blocks.size(); ++block) {
    if (touched_blocks[block]) {
      continue;
    }
    CAPTURE(block);
    const std::size_t start = block * q8_block_elements;
    const std::size_t length =
        std::min(q8_block_elements, element_count - start);
    expect(std::bit_cast<std::uint32_t>(previous.moment_scale()[block]) ==
                   std::bit_cast<std::uint32_t>(next.moment_scale()[block]) &&
               std::ranges::equal(previous.moment_code().subspan(start, length),
                                  next.moment_code().subspan(start, length)),
           "reset re-encoded a q8 block without a selected element");
  }
}

/** Every stored moment after a reset, fp32 or q8. Returns the number of q8
 * moment tensors compared, so an all-fp32 traversal is visible. */
[[nodiscard]] std::size_t
expect_reset_moments(const optimizer::OptimizerState &before,
                     const optimizer::OptimizerState &after,
                     const config::AdmittedConfiguration &configuration,
                     const engine::ParameterRegistry &parameters,
                     std::span<const reset::Coordinate> coordinates) {
  const auto &model = configuration.model_configuration();
  const auto &optimizer = configuration.optimizer_configuration();
  if (!optimizer.has_value()) {
    throw std::runtime_error("reset fixture has no optimizer configuration");
  }
  const auto decoded =
      optimizer::detail::validate_state(model, *optimizer, parameters, after);
  std::size_t q8_tensors = 0U;
  for (std::size_t entry = 0U; entry < before.parameter_states().size();
       ++entry) {
    const auto &name = before.parameter_states()[entry].canonical_name();
    CAPTURE(name);
    for (const bool first_moment : {true, false}) {
      const auto &state_before = before.parameter_states()[entry];
      const auto &state_after = after.parameter_states()[entry];
      const auto &previous = first_moment ? state_before.first_moment()
                                          : state_before.second_moment();
      const auto &next = first_moment ? state_after.first_moment()
                                      : state_after.second_moment();
      const auto &logical = first_moment ? decoded[entry].first_moment
                                         : decoded[entry].second_moment;
      const auto touched_blocks = expect_selected_reset(
          name, logical, next, first_moment, model, coordinates);
      if (const auto *dense =
              std::get_if<kamerton::dtypes::OwnedTensor<float>>(&previous)) {
        expect_dense_untouched(name, dense->values(), logical, model,
                               coordinates);
        continue;
      }
      expect_q8_untouched(std::get<optimizer::Q8MomentStorage>(previous),
                          std::get<optimizer::Q8MomentStorage>(next),
                          touched_blocks);
      ++q8_tensors;
    }
  }
  return q8_tensors;
}

/** Only the selected neurons' cohorts restart both beta products at one;
 * update_count is kept. */
void expect_reset_ages(const optimizer::OptimizerState &before,
                       const optimizer::OptimizerState &after,
                       const config::ModelConfiguration &model,
                       std::span<const reset::Coordinate> coordinates) {
  const auto &old_ages = before.cohort_ages();
  const auto &new_ages = after.cohort_ages();
  for (std::size_t index = 0U; index < old_ages.first_beta_product().size();
       ++index) {
    CAPTURE(index);
    const bool selected =
        std::ranges::any_of(coordinates, [&](const auto &coordinate) {
          return cohort_of(model, coordinate) == index;
        });
    expect(selected ? new_ages.first_beta_product()[index] == 1.0F &&
                          new_ages.second_beta_product()[index] == 1.0F &&
                          old_ages.first_beta_product()[index] != 1.0F
                    : std::bit_cast<std::uint32_t>(
                          old_ages.first_beta_product()[index]) ==
                              std::bit_cast<std::uint32_t>(
                                  new_ages.first_beta_product()[index]) &&
                          std::bit_cast<std::uint32_t>(
                              old_ages.second_beta_product()[index]) ==
                              std::bit_cast<std::uint32_t>(
                                  new_ages.second_beta_product()[index]),
           "reset re-aged a cohort outside the selected neurons");
  }
  expect(new_ages.update_count() == old_ages.update_count() &&
             old_ages.update_count() == 1U,
         "reset changed the diagnostic update count");
}

TEST_CASE("Should reset selected moment encodings and restart only selected "
          "cohorts when a trained state is reset") {
  struct TrainedRow final {
    training::TrainingCase row;
    std::vector<reset::Coordinate> coordinates;
  };
  const std::array rows{
      TrainedRow{
          .row = {.bf16 = true,
                  .loss = "mean_squared_error",
                  .optimizer = "adamw32",
                  .width = 2U},
          .coordinates = {{.block_number = 1U, .intermediate_index = 2U}}},
      TrainedRow{
          .row = {.bf16 = true,
                  .loss = "mean_squared_error",
                  .optimizer = "hybrid_blockwise_adamw8bit",
                  .width = 64U},
          .coordinates = {{.block_number = 0U, .intermediate_index = 5U},
                          {.block_number = 1U, .intermediate_index = 64U}}}};
  for (const auto &trained_row : rows) {
    const auto &row = trained_row.row;
    const auto &coordinates = trained_row.coordinates;
    CAPTURE(row.optimizer);
    // Given: the initial state after one native update, which leaves nonzero
    // moments and advanced beta products everywhere (q8 codes for every
    // q8-eligible matrix of the width-64 hybrid row).
    const auto fixture =
        reset::reset_fixture(row, reset::selection_json(coordinates));
    const auto initial = native_initial(fixture);
    const auto trained = trained_once(row, fixture, initial);
    // When: one reset transaction consumes the trained candidate.
    const auto candidate = reset_with_fixture_ledger(
        initial, fixture, trained.candidate.parameter_registry(), trained.state,
        coordinates);
    // Then: the selected slices hold the engine material with zero moments,
    // only the selected cohorts restart, everything else keeps its trained
    // bits (q8 blocks without a selected element included), and the complete
    // candidate state survives its own persistence round trip.
    const auto &model = initial.configuration.model_configuration();
    for (const auto &coordinate : coordinates) {
      expect(same_weights(selected_slices(candidate.parameter_registry(), model,
                                          coordinate),
                          engine::materialize_neuron_reset_weights(
                              model, 7U, coordinate.block_number,
                              coordinate.intermediate_index, 1U)),
             "trained reset did not install the engine material");
    }
    expect_untouched(trained.candidate.parameter_registry(),
                     candidate.parameter_registry(), model, coordinates);
    const std::size_t q8_tensors = expect_reset_moments(
        trained.candidate.optimizer_state(), candidate.optimizer_state(),
        initial.configuration, candidate.parameter_registry(), coordinates);
    expect((q8_tensors != 0U) ==
               (row.optimizer == "hybrid_blockwise_adamw8bit"),
           "the q8 moment comparison ran on the wrong optimizer variant");
    expect_reset_ages(trained.candidate.optimizer_state(),
                      candidate.optimizer_state(), model, coordinates);
    const auto dumped = optimizer::dump_state(initial.configuration,
                                              candidate.parameter_registry(),
                                              candidate.state_and_ledger());
    const auto reloaded = optimizer::load_state(
        initial.configuration, candidate.parameter_registry(),
        dumped.payloads(), dumped.descriptor_identity());
    const auto redumped = optimizer::dump_state(
        initial.configuration, candidate.parameter_registry(), reloaded);
    expect(std::ranges::equal(redumped.payloads().state_tensorpack_bytes(),
                              dumped.payloads().state_tensorpack_bytes()) &&
               std::ranges::equal(redumped.payloads().descriptor_bytes(),
                                  dumped.payloads().descriptor_bytes()),
           "the reset state does not survive its persistence round trip");
  }
}

} // namespace
