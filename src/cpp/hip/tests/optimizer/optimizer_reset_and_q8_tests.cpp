#include "doctest/doctest.h"

#include "optimizer_state_test_support.hpp"

using namespace kamerton::hip::optimizer::optimizer_state_test_support;

namespace {

void should_load_history_without_replay_when_reset_event_is_authenticated(
    const optimizer::OptimizerResetCandidate &reset) {
  // Given: the exact event produced by the existing reset path, not a hand-made
  // fixture.
  const auto bytes = reset.event_payload();
  const auto loaded = optimizer::load_reset_event(
      bytes, optimizer::PayloadIdentity(bytes.size(), reset.event_sha256()));
  // When: optimizer::detail::encode_reset_event exercises the stated case
  // inputs. Then: decoding retains every byte and the historical generation,
  // without reset work.
  CHECK(
      std::ranges::equal(optimizer::detail::encode_reset_event(loaded), bytes));
  CHECK(loaded.post_parameter_generation() ==
        reset.event().post_parameter_generation());
  CHECK_THROWS_AS(static_cast<void>(optimizer::load_reset_event(
                      bytes, optimizer::PayloadIdentity(
                                 bytes.size(), std::string(64U, '0')))),
                  optimizer::OptimizerError);
  CHECK_THROWS_AS(static_cast<void>(optimizer::load_reset_event(
                      bytes, optimizer::PayloadIdentity(bytes.size() + 1U,
                                                        reset.event_sha256()))),
                  optimizer::OptimizerError);
  std::string original;
  for (const auto byte : bytes) {
    original.push_back(static_cast<char>(std::to_integer<unsigned char>(byte)));
  }
  // Generation identifiers have no universal formula. An authenticated
  // producer's identifier is retained; the caller joins it to report lineage.
  auto independent = original;
  const auto generation = loaded.post_parameter_generation().value();
  independent.replace(independent.find(generation), generation.size(),
                      std::string(64U, '1'));
  const auto independent_bytes = std::as_bytes(std::span(independent));
  const auto independent_event = optimizer::load_reset_event(
      independent_bytes,
      optimizer::PayloadIdentity(
          independent_bytes.size(),
          kamerton::cryptography::sha256_hex(independent_bytes)));
  CHECK(independent_event.post_parameter_generation().value() ==
        std::string(64U, '1'));
  CHECK(std::ranges::equal(
      optimizer::detail::encode_reset_event(independent_event),
      independent_bytes));
  // A matching outer checksum must not bless malformed fields.
  const std::array mutations{
      std::pair{std::string("\"schema\":\""),
                std::string("\"unknown\":0,\"schema\":\"")},
      std::pair{std::string("\"block_number\":\"0\""),
                std::string("\"block_number\":\"00\"")},
      std::pair{std::string("\"neuron_reset_generation\":1"),
                std::string("\"neuron_reset_generation\":0")},
      std::pair{::kamerton::configuration::optimizer_reset_prng_semantics_id(),
                std::string("unknown_reset_semantics_v1")},
      std::pair{std::string("\"parameter_seed\":\"0x"),
                std::string("\"parameter_seed\":\"0X")},
  };
  for (const auto &[before, after] : mutations) {
    auto mutated = original;
    const auto position = mutated.find(before);
    REQUIRE(position != std::string::npos);
    mutated.replace(position, before.size(), after);
    const auto changed = std::as_bytes(std::span(mutated));
    CHECK_THROWS_AS(
        static_cast<void>(optimizer::load_reset_event(
            changed,
            optimizer::PayloadIdentity(
                changed.size(), kamerton::cryptography::sha256_hex(changed)))),
        optimizer::OptimizerError);
  }
  for (const auto &changed_text :
       {original + "\n", original.substr(0U, original.size() - 1U)}) {
    const auto changed = std::as_bytes(std::span(changed_text));
    CHECK_THROWS_AS(
        static_cast<void>(optimizer::load_reset_event(
            changed,
            optimizer::PayloadIdentity(
                changed.size(), kamerton::cryptography::sha256_hex(changed)))),
        optimizer::OptimizerError);
  }
}

[[nodiscard]] optimizer::OptimizerResetRequest make_single_reset_request(
    const configuration::AdmittedConfiguration &configuration,
    const engine::ParameterRegistry &parameters,
    const optimizer::OptimizerStateAndLedger &current,
    const configuration::AuthenticatedInitializationRecord &lineage) {
  const auto dump = optimizer::dump_state(configuration, parameters, current);
  return reset_request(configuration, parameters, dump, lineage,
                       {optimizer::OptimizerResetCoordinate{
                           .block_number = 0U, .intermediate_index = 0U}});
}

TEST_CASE("Should reset one complete cohort when authenticated material is "
          "supplied") {
  // Given: one aged nonzero-moment state, authenticated root ledger, and exact
  // consumer-owned material provider.
  auto context = make_fresh_optimizer_context(14U);
  const auto &configuration = context.configuration;
  const optimizer::OptimizerStepCandidate updated = make_aged_host_candidate(
      configuration, step_content(), context.initialized.parameter_registry(),
      context.current.optimizer_state());
  const optimizer::OptimizerStateAndLedger current(
      updated.optimizer_state(),
      optimizer::NeuronResetGenerationLedger::root(context.lineage.sha256()));
  const optimizer::OptimizerResetRequest request = make_single_reset_request(
      configuration, updated.parameter_registry(), current, context.lineage);
  const ExactResetMaterialProvider provider;

  // When: reset_state builds one complete private candidate and event.
  const optimizer::OptimizerResetCandidate reset = optimizer::reset_state(
      configuration, context.lineage, updated.parameter_registry(), current,
      request, provider);
  should_load_history_without_replay_when_reset_event_is_authenticated(reset);

  // Then: all three slices, moments, ages, ledger, and event agree.
  support::expect(reset.parameter_registry()
                              .find("blocks.00000000.up_projection.weight")
                              ->tensor()
                              .values()
                              .front() == 2.0F &&
                      reset.parameter_registry()
                              .find("blocks.00000000.gate_projection.weight")
                              ->tensor()
                              .values()
                              .front() == 3.0F &&
                      reset.parameter_registry()
                              .find("blocks.00000000.down_projection.weight")
                              ->tensor()
                              .values()
                              .front() == 4.0F,
                  "reset parameter slices changed");
  support::expect(
      reset.optimizer_state().cohort_ages().update_count() == 1U &&
          reset.optimizer_state().cohort_ages().first_beta_product()[2U] ==
              1.0F &&
          reset.optimizer_state().cohort_ages().second_beta_product()[2U] ==
              1.0F &&
          provider.call_count() == 1U &&
          reset.state_and_ledger()
                  .neuron_reset_generation_ledger()
                  .entries()
                  .front()
                  .neuron_reset_generation() == 1U &&
          reset.event().selected_slices().size() == 1U &&
          reset.event()
                  .selected_slices()
                  .front()
                  .selection()
                  .update_cohort_ordinal == 2U &&
          reset.event().selected_slices().front().up_projection_row_sha256() ==
              "53a9fc67b95dfce24f6d82d06768d512bf4392d2d9415cd3ff9e1f597230547"
              "2" &&
          reset.event()
                  .selected_slices()
                  .front()
                  .gate_projection_row_sha256() ==
              "2af704acc1f2fa4348d8f76f2bd249123b4b2136587eb2e8b3aecdc21f0ec20"
              "2" &&
          reset.event()
                  .selected_slices()
                  .front()
                  .down_projection_column_sha256() ==
              "b5859cf6e9c37458ef771eef95319851ac841794065ca2920dfebad86e59972"
              "e" &&
          reset.event().pre_parameter_generation() ==
              updated.parameter_registry().generation_identity() &&
          reset.event().post_parameter_generation() ==
              reset.parameter_registry().generation_identity() &&
          reset.event().pre_generation_ledger_sha256() ==
              request.authorities().generation_ledger_sha256() &&
          reset.event().post_generation_ledger_sha256() ==
              reset.generation_ledger_sha256() &&
          kamerton::cryptography::sha256_hex(reset.event_payload()) ==
              reset.event_sha256(),
      "reset age or event binding changed");
  for (const std::string_view name :
       {"blocks.00000000.up_projection.weight",
        "blocks.00000000.gate_projection.weight",
        "blocks.00000000.down_projection.weight"}) {
    const std::size_t index =
        static_cast<std::size_t>(reset.parameter_registry().find(name) -
                                 reset.parameter_registry().entries().data());
    support::expect(
        std::ranges::all_of(fp32_moment(reset.optimizer_state()
                                            .parameter_states()[index]
                                            .first_moment()),
                            [](float value) {
                              return std::bit_cast<std::uint32_t>(value) == 0U;
                            }) &&
            std::ranges::all_of(fp32_moment(reset.optimizer_state()
                                                .parameter_states()[index]
                                                .second_moment()),
                                [](float value) {
                                  return std::bit_cast<std::uint32_t>(value) ==
                                         0U;
                                }),
        "reset moment slice is not positive zero");
  }
}

TEST_CASE(
    "Should derive fresh reset lineage when selected parameter bytes repeat") {
  // Given: applying the same exact material twice leaves the second parameter
  // bytes unchanged.
  const auto context = make_fresh_optimizer_context(14U);
  const auto &configuration = context.configuration;
  const ExactResetMaterialProvider provider;
  const auto first = optimizer::reset_state(
      configuration, context.lineage, context.initialized.parameter_registry(),
      context.current,
      make_single_reset_request(configuration,
                                context.initialized.parameter_registry(),
                                context.current, context.lineage),
      provider);
  // When: the second reset advances the ledger using byte-identical material.
  const auto second = optimizer::reset_state(
      configuration, context.lineage, first.parameter_registry(),
      first.state_and_ledger(),
      make_single_reset_request(configuration, first.parameter_registry(),
                                first.state_and_ledger(), context.lineage),
      provider);
  // Then: content stays fixed; reset generation binds the complete omitted-key
  // event projection.
  expect_preserved_fingerprint_fresh_generation(
      first.parameter_registry(), second.parameter_registry(),
      "repeated reset changed parameter fingerprint",
      "repeated reset did not advance freshness");
  support::expect(second.optimizer_state().parameter_generation_identity() ==
                      second.parameter_registry().generation_identity(),
                  "reset state generation differs from parameter generation");
  support::expect(second.state_and_ledger()
                          .neuron_reset_generation_ledger()
                          .entries()
                          .front()
                          .neuron_reset_generation() == 2U,
                  "repeated reset did not advance selected ledger");
  std::string projection;
  for (const auto byte : second.event_payload()) {
    projection.push_back(static_cast<char>(byte));
  }
  const std::string member =
      ",\"post_parameter_generation_id\":\"" +
      second.parameter_registry().generation_identity().value() + "\"";
  const auto position = projection.find(member);
  REQUIRE(position != std::string::npos);
  projection.erase(position, member.size());
  const auto preimage =
      support::bytes("kamerton:cpp_hip:reset-generation:1\n" + projection);
  support::expect(kamerton::cryptography::sha256_hex(preimage) ==
                      second.parameter_registry().generation_identity().value(),
                  "reset generation does not hash omitted-key projection");
  const auto parameters = engine::dump_state(
      configuration.model_configuration(), second.parameter_registry());
  auto restored =
      engine::initialize(configuration, support::initialization(88U));
  engine::load_state(restored, parameters.bytes(), parameters.artifact());
  const auto persisted = optimizer::dump_state(
      configuration, second.parameter_registry(), second.state_and_ledger());
  const auto loaded = optimizer::load_state(
      configuration, restored.parameter_registry(), persisted.payloads(),
      persisted.descriptor_identity());
  support::expect(loaded.optimizer_state().parameter_generation_identity() ==
                      second.event().post_parameter_generation(),
                  "reset reload lost freshness");
  support::expect(
      loaded.neuron_reset_generation_ledger() ==
          second.state_and_ledger().neuron_reset_generation_ledger(),
      "reset reload changed ledger");
}

TEST_CASE("Should refuse reset before provider when generation is exhausted") {
  // Given: one authenticated ledger already at the PRNG-001 generation ceiling.
  const auto context = make_fresh_optimizer_context(17U);
  const optimizer::OptimizerStateAndLedger exhausted_current(
      context.current.optimizer_state(),
      optimizer::NeuronResetGenerationLedger(
          context.lineage.sha256(),
          {optimizer::NeuronResetGenerationEntry(
              0U, 0U, optimizer::maximum_neuron_reset_generation)}));
  const optimizer::OptimizerResetRequest request = make_single_reset_request(
      context.configuration, context.initialized.parameter_registry(),
      exhausted_current, context.lineage);
  const ExactResetMaterialProvider provider;

  // When: optimizer::reset_state exercises the stated case inputs.
  // Then: ledger advancement refuses before the provider is called.
  require_optimizer_error(
      [&] {
        static_cast<void>(
            optimizer::reset_state(context.configuration, context.lineage,
                                   context.initialized.parameter_registry(),
                                   exhausted_current, request, provider));
      },
      optimizer::OptimizerErrorCode::invalid_reset_request);
  support::expect(provider.call_count() == 0U,
                  "exhausted reset called the material provider");
}

TEST_CASE("Should refuse reset when provider corrupts its request echo") {
  // Given: valid state and a provider echoing a different request authority.
  const auto context = make_fresh_optimizer_context(18U);
  const optimizer::OptimizerResetRequest request = make_single_reset_request(
      context.configuration, context.initialized.parameter_registry(),
      context.current, context.lineage);
  const ExactResetMaterialProvider provider(false, true);

  // When: optimizer::reset_state exercises the stated case inputs.
  // Then: authentication uses its pre-provider snapshot and refuses.
  require_optimizer_error(
      [&] {
        static_cast<void>(
            optimizer::reset_state(context.configuration, context.lineage,
                                   context.initialized.parameter_registry(),
                                   context.current, request, provider));
      },
      optimizer::OptimizerErrorCode::invalid_reset_request);
  support::expect(provider.call_count() == 1U,
                  "mutating provider was not called exactly once");
}

TEST_CASE(
    "Should authenticate q8 state when a 4096-element matrix is created") {
  // Given: one hybrid configuration whose input matrix is exactly q8-eligible.
  const auto initialization = support::initialization(15U);
  const auto configuration = training_configuration(
      configuration::OptimizerVariant::hybrid_blockwise_adamw8bit, true);
  const auto initialized = engine::initialize(configuration, initialization);

  // When: fresh hybrid state is created and round-tripped.
  const optimizer::OptimizerState state =
      optimizer::create_state(configuration, initialized.parameter_registry());
  const optimizer::OptimizerStateAndLedger candidate(
      state,
      optimizer::NeuronResetGenerationLedger::root(std::string(64U, '2')));
  const optimizer::OptimizerStateDump dump = optimizer::dump_state(
      configuration, initialized.parameter_registry(), candidate);
  const optimizer::OptimizerStateAndLedger loaded =
      optimizer::load_state(configuration, initialized.parameter_registry(),
                            dump.payloads(), dump.descriptor_identity());

  // Then: exact 4096-boundary moments use authenticated 256-value blocks.
  const auto &first = std::get<optimizer::Q8MomentStorage>(
      loaded.optimizer_state().parameter_states().front().first_moment());
  const auto &second = std::get<optimizer::Q8MomentStorage>(
      loaded.optimizer_state().parameter_states().front().second_moment());
  support::expect(
      first.moment_code().size() == 4096U &&
          first.moment_scale().size() == 16U &&
          std::ranges::all_of(first.moment_code(),
                              [](std::uint8_t code) { return code == 127U; }) &&
          std::ranges::all_of(second.moment_code(),
                              [](std::uint8_t code) { return code == 0U; }),
      "hybrid q8 boundary or zero codes changed");
}

} // namespace
