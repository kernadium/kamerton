#include "doctest/doctest.h"

#include "../../source/optimizer/persistence/persistence_internal.hpp"
#include "optimizer_state_test_support.hpp"

using namespace kamerton::hip::optimizer::optimizer_state_test_support;

namespace {

struct LargeOptimizerFixture final {
  configuration::AdmittedConfiguration configuration;
  engine::InitializedEngine initialized;
  optimizer::OptimizerStateDump dump;
};

[[nodiscard]] const LargeOptimizerFixture &large_optimizer_fixture() {
  // Given: a modest one-block model whose two FP32 moments exceed the old
  // small-artifact adapter ceiling, without allocating network-2 repeatedly.
  std::string payload = support::current_training_payload();
  support::replace_once(payload, "\"block_count\":2", "\"block_count\":1");
  support::replace_once(payload, "\"input_width\":64", "\"input_width\":2");
  support::replace_once(payload, "\"model_width\":64", "\"model_width\":512");
  support::replace_once(payload, "\"intermediate_width\":170",
                        "\"intermediate_width\":1370");
  support::replace_once(payload, "\"output_width\":64", "\"output_width\":1");
  static const auto fixture = [&] {
    auto configuration = support::admit_payload(payload);
    const auto initialization = support::initialization(12U);
    auto initialized = engine::initialize(configuration, initialization);
    const auto state = optimizer::create_state(
        configuration, initialized.parameter_registry());
    const optimizer::OptimizerStateAndLedger joined(
        state,
        optimizer::NeuronResetGenerationLedger::root(std::string(64U, 'a')));

    auto first = optimizer::dump_state(
        configuration, initialized.parameter_registry(), joined);
    return LargeOptimizerFixture{std::move(configuration),
                                 std::move(initialized), std::move(first)};
  }();
  return fixture;
}

TEST_CASE("Should round trip optimizer state when model bounded payload "
          "exceeds sixteen MiB") {
  // Given: one cached immutable modest-model checkpoint, not a full network-2
  // state.
  const auto &fixture = large_optimizer_fixture();
  const auto &configuration = fixture.configuration;
  const auto &initialized = fixture.initialized;
  const auto &first = fixture.dump;
  // When: ordinary load and dump use the authenticated model extent.
  const auto loaded =
      optimizer::load_state(configuration, initialized.parameter_registry(),
                            first.payloads(), first.descriptor_identity());
  const auto second = optimizer::dump_state(
      configuration, initialized.parameter_registry(), loaded);

  // Then: large state round trips exactly.
  CHECK(first.payloads().state_tensorpack_bytes().size() > 16U * 1024U * 1024U);
  CHECK(std::ranges::equal(first.payloads().state_tensorpack_bytes(),
                           second.payloads().state_tensorpack_bytes()));
}

TEST_CASE(
    "Should refuse optimizer carrier when its bytes exceed the model bound") {
  // Given: the same model-bound checkpoint configuration.
  const auto &configuration = large_optimizer_fixture().configuration;
  const auto bound = optimizer::maximum_state_tensorpack_bytes(configuration);
  // When: carrier construction receives one byte beyond its model-derived
  // bound.
  // Then: it refuses before state parsing.
  require_optimizer_error(
      [&] {
        static_cast<void>(optimizer::OptimizerStateArtifactPayloads(
            configuration, std::vector<std::byte>{std::byte{1U}},
            std::vector<std::byte>(static_cast<std::size_t>(bound) + 1U),
            std::vector<std::byte>{std::byte{1U}}));
      },
      optimizer::OptimizerErrorCode::artifact_mismatch);
}

TEST_CASE("Should refuse optimizer load when a large model-bound checkpoint is "
          "corrupted") {
  // Given: the same genuine >16MiB checkpoint with one changed payload byte.
  const auto &fixture = large_optimizer_fixture();
  const auto &configuration = fixture.configuration;
  const auto &initialized = fixture.initialized;
  const auto &first = fixture.dump;
  const auto malformed = corrupt_state_payloads(first, &configuration);
  // When: the native loader authenticates the mutated persisted state.
  // Then: it retains its exact corruption refusal.
  require_optimizer_error(
      [&] {
        static_cast<void>(optimizer::load_state(
            configuration, initialized.parameter_registry(), malformed,
            first.descriptor_identity()));
      },
      optimizer::OptimizerErrorCode::tensorpack_refused);
}

TEST_CASE("Should count both q8 code and scale records when deriving optimizer "
          "bounds") {
  // Given: the existing hybrid fixture with q8-eligible 4096-element matrices.
  const auto configuration = training_configuration(
      configuration::OptimizerVariant::hybrid_blockwise_adamw8bit, true);
  const auto initialized =
      engine::initialize(configuration, support::initialization(12U));
  const auto state =
      optimizer::create_state(configuration, initialized.parameter_registry());
  // When: native persistence and its lazy resource bound describe the same
  // inventory.
  const auto payload = optimizer::dump_state_tensorpack(
      configuration, initialized.parameter_registry(), state);
  const auto budget = optimizer::detail::state_resource_budget(
      configuration.model_configuration(),
      *configuration.optimizer_configuration());
  const auto pack = kamerton::tensorpack::read_tensor_pack(
      payload, kamerton::tensorpack::hash_tensor_pack(payload), budget);
  // Then: every code/scale and cohort record is counted, not just two moments
  // per parameter.
  CHECK(budget.maximum_tensor_count == pack.records().size());
  CHECK(std::ranges::any_of(pack.records(), [](const auto &record) {
    return record.name().ends_with(".moment_scale");
  }));
}

} // namespace
