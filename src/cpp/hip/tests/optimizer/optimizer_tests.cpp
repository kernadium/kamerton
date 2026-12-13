#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include "optimizer_state_test_support.hpp"

using namespace kamerton::hip::optimizer::optimizer_state_test_support;

namespace {

TEST_CASE("Should create exact fresh state when AdamW32 is selected") {
  // Given: one authenticated GRAPH-001 parameter generation and AdamW32.
  const auto configuration = training_configuration();
  const auto initialization = support::initialization(11U);
  const auto initialized = engine::initialize(configuration, initialization);

  // When: the optimizer creates its complete private state.
  const optimizer::OptimizerState state =
      optimizer::create_state(configuration, initialized.parameter_registry());

  // Then: every parameter has two zero moments and every age is exactly fresh.
  support::expect(state.parameter_generation_identity() ==
                          initialized.parameter_generation_identity() &&
                      state.parameter_states().size() == 8U &&
                      state.cohort_ages().first_beta_product().size() == 5U &&
                      state.cohort_ages().update_count() == 0U,
                  "fresh optimizer-state inventory changed");
  for (const optimizer::OptimizerParameterState &parameter :
       state.parameter_states()) {
    support::expect(
        std::ranges::all_of(fp32_moment(parameter.first_moment()),
                            [](float value) {
                              return std::bit_cast<std::uint32_t>(value) == 0U;
                            }) &&
            std::ranges::all_of(fp32_moment(parameter.second_moment()),
                                [](float value) {
                                  return std::bit_cast<std::uint32_t>(value) ==
                                         0U;
                                }),
        "fresh optimizer moment is not positive zero");
  }
  support::expect(
      std::ranges::all_of(state.cohort_ages().first_beta_product(),
                          [](float value) { return value == 1.0F; }) &&
          std::ranges::all_of(state.cohort_ages().second_beta_product(),
                              [](float value) { return value == 1.0F; }),
      "fresh cohort products changed");
}

TEST_CASE(
    "Should bind current reset evidence when the semantic event is encoded") {
  // Given: unchanged authored event/slice data with the approved semantic maps.
  const optimizer::OptimizerResetSelection selection{
      .coordinate = {.block_number = 0U, .intermediate_index = 2U},
      .update_cohort_ordinal = 3U,
      .neuron_reset_generation = 1U,
  };
  std::vector<optimizer::OptimizerResetEventSlice> slices;
  slices.push_back(optimizer::detail::OptimizerResetAccess::event_slice(
      selection, repeated_byte_hex('5'), repeated_byte_hex('6'),
      repeated_byte_hex('7')));
  const optimizer::OptimizerResetEvent event =
      optimizer::detail::OptimizerResetAccess::event(
          optimizer::detail::ResetEventAuthorities{
              .action_identity_sha256 = repeated_byte_hex('1'),
              .initialization_event_identity_sha256 = repeated_byte_hex('2'),
              .policy_identity_sha256 = std::nullopt,
              .parameter_seed = "0x0123456789abcdef",
              .optimizer_variant =
                  configuration::OptimizerVariant::hybrid_blockwise_adamw8bit,
              .pre_parameter_generation =
                  engine::ParameterGenerationIdentity(repeated_byte_hex('3')),
              .post_parameter_generation =
                  engine::ParameterGenerationIdentity(repeated_byte_hex('4')),
              .pre_generation_ledger_sha256 = repeated_byte_hex('8'),
              .post_generation_ledger_sha256 = repeated_byte_hex('9')},
          std::move(slices));
  const std::array<float, 3U> slice_values{1.0F, -0.0F, 0.5F};

  // When: the current canonical event and unchanged reset-slice identities
  // encode.
  const std::vector<std::byte> payload =
      optimizer::detail::encode_reset_event(event);
  const std::string slice_identity = optimizer::detail::slice_sha256(
      "blocks.00000000.up_projection.weight", slice_values);

  // Then: both frozen known answers remain exact.
  support::expect(payload.size() == 2011U,
                  "current reset event extent changed");
  support::expect(
      kamerton::cryptography::sha256_hex(payload) ==
          "013818d4ca32b6264d4c042d72ed8db77eeb7ad15b57353fbf69e9b5f67ae5c4",
      "frozen reset event digest changed");
  support::expect(
      slice_identity ==
          "21208f589b8155f31b76338064c310e06454753bab4aa386bea9c4c00417968c",
      "frozen reset slice digest changed");
}

TEST_CASE("Should preserve canonical bytes when state is dumped and loaded") {
  // Given: one valid optimizer state bound to its parameter generation.
  const auto context = make_fresh_optimizer_context(12U);
  const auto &configuration = context.configuration;
  const auto &initialized = context.initialized;

  // When: dump, authenticated load, and a second dump execute.
  const optimizer::OptimizerStateDump first = optimizer::dump_state(
      configuration, initialized.parameter_registry(), context.current);
  const optimizer::OptimizerStateAndLedger loaded =
      optimizer::load_state(configuration, initialized.parameter_registry(),
                            first.payloads(), first.descriptor_identity());
  const optimizer::OptimizerStateDump second = optimizer::dump_state(
      configuration, initialized.parameter_registry(), loaded);

  // Then: all three members are byte-identical and identity-stable.
  support::expect(
      std::ranges::equal(first.payloads().descriptor_bytes(),
                         second.payloads().descriptor_bytes()) &&
          std::ranges::equal(first.payloads().state_tensorpack_bytes(),
                             second.payloads().state_tensorpack_bytes()) &&
          std::ranges::equal(
              first.payloads().neuron_reset_generation_ledger_bytes(),
              second.payloads().neuron_reset_generation_ledger_bytes()) &&
          first.descriptor_identity() == second.descriptor_identity() &&
          loaded.neuron_reset_generation_ledger() ==
              context.current.neuron_reset_generation_ledger(),
      "optimizer dump-load-dump bytes changed");
  const auto corrupt_payloads = corrupt_state_payloads(first);
  require_optimizer_error(
      [&] {
        static_cast<void>(optimizer::load_state(
            configuration, initialized.parameter_registry(), corrupt_payloads,
            first.descriptor_identity()));
      },
      optimizer::OptimizerErrorCode::tensorpack_refused);
}

} // namespace
