#include "doctest/doctest.h"

#include "hip_optimizer_route_test_support.hpp"

using namespace kamerton::hip::backend::optimizer_route_test_support;
using namespace kamerton::hip::backend::optimizer_test_support;
using namespace kamerton::hip::optimizer::optimizer_state_test_support;
namespace route_support = kamerton::hip::backend::optimizer_route_test_support;

namespace {

TEST_CASE("Should apply one atomic AdamW step when gradients are complete") {
  // Given: one fresh state and complete exact gradients from the same
  // generation.
  auto context = make_fresh_optimizer_context(13U);
  const auto &configuration = context.configuration;
  const auto &state = context.current.optimizer_state();
  const engine::GradientRegistry gradients = gradients_for(context.initialized);

  // When: an unfrozen apply and an independently all-frozen apply execute on
  // the device.
  const optimizer::OptimizerStepCandidate active = device_step(
      configuration, step_content(), context.initialized.parameter_registry(),
      gradients, state, optimizer::OptimizerFreezeSelection({}));
  const optimizer::OptimizerStepCandidate frozen =
      device_step(configuration, step_content(true),
                  context.initialized.parameter_registry(), gradients, state,
                  optimizer::OptimizerFreezeSelection({0U, 1U, 2U, 3U, 4U}));

  // Then: active ages advance, while all-frozen state changes only
  // update_count.
  support::expect(
      active.parameter_registry().generation_identity() !=
              context.initialized.parameter_generation_identity() &&
          active.optimizer_state().cohort_ages().update_count() == 1U &&
          std::bit_cast<std::uint32_t>(active.optimizer_state()
                                           .cohort_ages()
                                           .first_beta_product()
                                           .front()) == 0x3f66'6666U &&
          std::bit_cast<std::uint32_t>(active.optimizer_state()
                                           .cohort_ages()
                                           .second_beta_product()
                                           .front()) == 0x3f7f'be77U,
      "active AdamW cohort age changed");
  support::expect(
      frozen.parameter_registry().generation_identity() !=
              context.initialized.parameter_generation_identity() &&
          frozen.parameter_registry().generation_identity() !=
              active.parameter_registry().generation_identity() &&
          frozen.parameter_registry().fingerprint_sha256() ==
              context.initialized.parameter_registry().fingerprint_sha256() &&
          frozen.optimizer_state().cohort_ages().update_count() == 1U &&
          std::ranges::equal(
              frozen.optimizer_state().cohort_ages().first_beta_product(),
              state.cohort_ages().first_beta_product()),
      "all-frozen apply changed logical optimizer payload");
}

TEST_CASE("Should retain fresh generations when identical parameters reload "
          "and continue") {
  // Given: an all-frozen transaction changes only state count and freshness.
  auto context = make_fresh_optimizer_context(13U);
  const auto &configuration = context.configuration;
  auto &initialized = context.initialized;
  const auto &lineage = context.lineage;
  const auto gradients = gradients_for(initialized);
  const optimizer::OptimizerFreezeSelection freeze({0U, 1U, 2U, 3U, 4U});
  const auto first = device_step(configuration, step_content(true),
                                 initialized.parameter_registry(), gradients,
                                 context.current.optimizer_state(), freeze);
  const auto parameters = engine::dump_state(
      configuration.model_configuration(), first.parameter_registry());
  const optimizer::OptimizerStateAndLedger current(
      first.optimizer_state(),
      optimizer::NeuronResetGenerationLedger::root(lineage.sha256()));
  const auto state =
      optimizer::dump_state(configuration, first.parameter_registry(), current);
  std::string target_text =
      support::text(configuration::serialize_configuration(configuration));
  support::replace_once(target_text, "\"learning_rate\":0.009999999776482582",
                        "\"learning_rate\":0.5");
  const auto target_configuration = support::admit_payload(target_text);
  // When: parameter and optimizer persistence adopt the declared later
  // generation.
  auto restored =
      engine::initialize(target_configuration, support::initialization(42U));
  engine::load_state(restored, parameters.bytes(), parameters.artifact());
  const auto restored_state =
      optimizer::load_state(target_configuration, restored.parameter_registry(),
                            state.payloads(), state.descriptor_identity());
  const auto restored_gradients = gradients_for(restored);
  const auto second = device_step(
      target_configuration, step_content(true), restored.parameter_registry(),
      restored_gradients, restored_state.optimizer_state(), freeze);
  // Then: bytes and historical initialization stay fixed while each commit is
  // fresh.
  const auto original = engine::dump_state(initialized);
  support::expect(std::ranges::equal(parameters.bytes(), original.bytes()),
                  "frozen parameter bytes changed");
  support::expect(parameters.artifact().parameter_fingerprint_sha256() ==
                      initialized.parameter_registry().fingerprint_sha256(),
                  "frozen fingerprint changed");
  support::expect(restored.parameter_generation_identity() ==
                      first.parameter_registry().generation_identity(),
                  "reload lost producer freshness");
  support::expect(first.parameter_registry().generation_identity() !=
                      initialized.parameter_generation_identity(),
                  "first frozen step did not advance freshness");
  expect_preserved_fingerprint_fresh_generation(
      first.parameter_registry(), second.parameter_registry(),
      "continued frozen fingerprint changed",
      "continued frozen step did not advance freshness");
  support::expect(second.optimizer_state().cohort_ages().update_count() == 2U,
                  "continued state count changed");
  support::expect(restored_state.optimizer_state().configuration_sha256() ==
                      configuration.configuration_sha256(),
                  "reload rewrote producer configuration");
  support::expect(second.optimizer_state().configuration_sha256() ==
                      target_configuration.configuration_sha256(),
                  "continued step lost target configuration");
  support::expect(restored_state.neuron_reset_generation_ledger()
                          .initialization_event_identity_sha256() ==
                      lineage.sha256(),
                  "reload lost historical initialization");
  // A stale state generation remains stale even though parameter bytes match.
  route_support::require_optimizer_error(
      [&] {
        static_cast<void>(
            device_step(target_configuration, step_content(true),
                        restored.parameter_registry(), restored_gradients,
                        context.current.optimizer_state(), freeze));
      },
      optimizer::OptimizerErrorCode::parameter_generation_mismatch);
}

TEST_CASE("Should bind original transaction content when frozen updates are "
          "replayed") {
  // Given: one fixed source with identical numerical results for every content
  // row.
  const auto configuration = training_configuration();
  auto initialized =
      engine::initialize(configuration, support::initialization(13U));
  const auto state =
      optimizer::create_state(configuration, initialized.parameter_registry());
  const auto gradients = gradients_for(initialized);
  const optimizer::OptimizerFreezeSelection freeze({0U, 1U, 2U, 3U, 4U});
  const auto apply =
      [&](const optimizer::OptimizerStepContentIdentities &content) {
        return device_step(configuration, content,
                           initialized.parameter_registry(), gradients, state,
                           freeze);
      };
  const auto original = apply(step_content(true));
  // When: identical and mutated content identities replay on the device.
  const auto replay = apply(step_content(true));
  support::expect(replay.parameter_registry().generation_identity() ==
                      original.parameter_registry().generation_identity(),
                  "identical transaction replay changed freshness");
  for (unsigned int row = 0U; row < 3U; ++row) {
    CAPTURE(row);
    auto changed = step_content(true);
    if (row == 0U) {
      changed.input_sha256 = std::string(64U, 'd');
    } else if (row == 1U) {
      changed.target_sha256 = std::string(64U, 'e');
    } else {
      changed.freeze_selection_sha256 = std::string(64U, 'f');
    }
    const auto candidate = apply(changed);
    support::expect(candidate.parameter_registry().fingerprint_sha256() ==
                        original.parameter_registry().fingerprint_sha256(),
                    "original content changed frozen parameter fingerprint");
    support::expect(candidate.parameter_registry().generation_identity() !=
                        original.parameter_registry().generation_identity(),
                    "original content identity was omitted from freshness");
  }
  auto absent = step_content(true);
  absent.freeze_selection_sha256.reset();
  // Then: replay agrees, and each authenticated content identity is binding.
  route_support::require_optimizer_error(
      [&] { static_cast<void>(apply(absent)); },
      optimizer::OptimizerErrorCode::invalid_state);
  auto malformed = step_content(true);
  malformed.input_sha256 = std::string(64U, 'A');
  route_support::require_optimizer_error(
      [&] { static_cast<void>(apply(malformed)); },
      optimizer::OptimizerErrorCode::invalid_state);
}

TEST_CASE(
    "Should preserve an entirely frozen q8 block when peer blocks update") {
  // Given: a q8 input matrix, complete gradients, and its first four cohorts
  // frozen.
  const auto initialization = support::initialization(16U);
  const auto configuration = training_configuration(
      configuration::OptimizerVariant::hybrid_blockwise_adamw8bit, true);
  auto initialized = engine::initialize(configuration, initialization);
  const optimizer::OptimizerState state =
      optimizer::create_state(configuration, initialized.parameter_registry());
  const engine::GradientRegistry gradients = wide_gradients_for(initialized);
  const auto &before = std::get<optimizer::Q8MomentStorage>(
      state.parameter_states().front().first_moment());

  // When: other cohorts update while the complete first q8 block stays frozen.
  const optimizer::OptimizerStepCandidate candidate = device_step(
      configuration, step_content(true), initialized.parameter_registry(),
      gradients, state, optimizer::OptimizerFreezeSelection({0U, 1U, 2U, 3U}));
  const auto &after = std::get<optimizer::Q8MomentStorage>(
      candidate.optimizer_state().parameter_states().front().first_moment());

  // Then: that block's codes, scale, logical age, and parameter rows are exact.
  support::expect(
      std::ranges::equal(before.moment_code().first(256U),
                         after.moment_code().first(256U)) &&
          std::bit_cast<std::uint32_t>(before.moment_scale().front()) ==
              std::bit_cast<std::uint32_t>(after.moment_scale().front()) &&
          candidate.optimizer_state().cohort_ages().first_beta_product()[0U] ==
              1.0F &&
          candidate.optimizer_state().cohort_ages().first_beta_product()[4U] <
              1.0F &&
          std::ranges::equal(initialized.parameter_registry()
                                 .entries()
                                 .front()
                                 .tensor()
                                 .values()
                                 .first(256U),
                             candidate.parameter_registry()
                                 .entries()
                                 .front()
                                 .tensor()
                                 .values()
                                 .first(256U)),
      "entirely frozen q8 block changed during peer updates");
}

} // namespace
