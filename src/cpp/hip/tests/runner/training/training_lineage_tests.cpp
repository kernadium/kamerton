#include "doctest/doctest.h"

#include "../../../source/runner/training/training_internal.hpp"
#include "../../optimizer/optimizer_state_test_support.hpp"
#include "train_device_test_support.hpp"
#include "train_step_test_support.hpp"

namespace {
namespace native = kamerton::hip::optimizer::optimizer_state_test_support;
namespace engine = kamerton::hip::engine;
namespace optimizer = kamerton::hip::optimizer;
namespace runner = kamerton::hip::runner;
namespace detail = runner::detail;
namespace fixtures = runner::train_step_test_support;

[[nodiscard]] std::vector<::kamerton::artifacts::ArtifactPayload>
lineage_inputs(
    const kamerton::configuration::AdmittedConfiguration &configuration,
    const engine::ParameterRegistry &parameters,
    const optimizer::OptimizerStateAndLedger &state,
    const kamerton::configuration::AuthenticatedInitializationRecord
        &initialization) {
  auto dumped = detail::serialize_next_state(configuration, parameters, state);
  std::vector<::kamerton::artifacts::ArtifactPayload> inputs;
  inputs.push_back(runner::process_test_support::tensor_input(
      "parameters", std::move(dumped.parameters)));
  inputs.push_back(runner::process_test_support::tensor_input(
      "optimizer_state_tensorpack", std::move(dumped.state_tensorpack)));
  inputs.push_back(fixtures::json_input("optimizer_state",
                                        fixtures::state_contract,
                                        std::move(dumped.descriptor)));
  inputs.push_back(fixtures::json_input("neuron_reset_ledger",
                                        fixtures::state_contract,
                                        std::move(dumped.ledger)));
  inputs.push_back(fixtures::json_input("initialization_record",
                                        initialization.contract_id,
                                        initialization.canonical_bytes()));
  return inputs;
}

TEST_CASE("Should preserve historical reset authority when a later optimizer "
          "generation is admitted from its snapshot") {
  // Given: the explicit source-state and input fixtures declared for this case.

  const auto configuration = native::training_configuration();
  const auto seed = native::support::initialization(14U);
  auto owner = engine::initialize(configuration, seed);
  const auto initial =
      native::initialization_record(configuration, seed, owner);
  const optimizer::OptimizerStateAndLedger root(
      optimizer::create_state(configuration, owner.parameter_registry()),
      optimizer::NeuronResetGenerationLedger::root(initial.sha256()));
  auto inputs =
      lineage_inputs(configuration, owner.parameter_registry(), root, initial);
  CHECK(detail::admit_snapshot_training_state(
            configuration, owner.parameter_registry(), inputs)
            .optimizer_state()
            .cohort_ages()
            .update_count() == 0U);
  const auto dumped =
      optimizer::dump_state(configuration, owner.parameter_registry(), root);
  const auto request = native::reset_request(
      configuration, owner.parameter_registry(), dumped, initial,
      {optimizer::OptimizerResetCoordinate{.block_number = 0U,
                                           .intermediate_index = 0U}});
  const native::ExactResetMaterialProvider provider;
  const auto reset =
      // When: optimizer::reset_state exercises the stated case inputs.
      optimizer::reset_state(configuration, initial, owner.parameter_registry(),
                             root, request, provider);
  const auto reset_parameters = engine::dump_state(
      configuration.model_configuration(), reset.parameter_registry());
  engine::load_state(owner, reset_parameters.bytes(),
                     reset_parameters.artifact());
  const auto gradients = native::gradients_for(owner);
  const auto updated = fixtures::apply_device_optimizer_step(
      configuration, native::step_content(), owner.parameter_registry(),
      gradients, reset.optimizer_state(),
      optimizer::OptimizerFreezeSelection({}));
  const optimizer::OptimizerStateAndLedger later(
      updated.optimizer_state(),
      reset.state_and_ledger().neuron_reset_generation_ledger());
  inputs = lineage_inputs(configuration, updated.parameter_registry(), later,
                          initial);
  // Then: the checks verify preserve historical reset authority.
  CHECK_THROWS_AS(static_cast<void>(detail::admit_snapshot_training_state(
                      configuration, updated.parameter_registry(), inputs)),
                  detail::TrainingStateIdentityError);
  inputs.push_back(
      fixtures::json_input("last_reset_event", fixtures::state_contract,
                           fixtures::copy_bytes(reset.event_payload())));
  CHECK(updated.parameter_registry().generation_identity() !=
        reset.event().post_parameter_generation());
  CHECK(detail::admit_snapshot_training_state(
            configuration, updated.parameter_registry(), inputs)
            .optimizer_state()
            .cohort_ages()
            .update_count() == 1U);
  CHECK(provider.call_count() == 1U);
  // A valid checksum cannot substitute lineage or optimizer-owned selections.
  for (const auto &before :
       {initial.parameter_seed_identity(), reset.generation_ledger_sha256(),
        std::string("\"neuron_reset_generation\":1"),
        std::string("\"update_cohort_ordinal\":\"") +
            std::to_string(reset.event()
                               .selected_slices()
                               .front()
                               .selection()
                               .update_cohort_ordinal)}) {
    std::string changed;
    for (const auto byte : reset.event_payload()) {
      changed.push_back(
          static_cast<char>(std::to_integer<unsigned char>(byte)));
    }
    auto after = before;
    after.back() = after.back() == '1' ? '2' : '1';
    native::support::replace_once(changed, before, after);
    inputs.back() =
        fixtures::json_input("last_reset_event", fixtures::state_contract,
                             runner::test_support::bytes(changed));
    CHECK_THROWS_AS(static_cast<void>(detail::admit_snapshot_training_state(
                        configuration, updated.parameter_registry(), inputs)),
                    detail::TrainingStateIdentityError);
  }
}

TEST_CASE(
    "Should retain the new generation when all optimizer cohorts are frozen") {
  // Given: the explicit source-state and input fixtures declared for this case.

  // When: native::training_configuration exercises the stated case inputs.
  const auto configuration = native::training_configuration();
  const auto seed = native::support::initialization(14U);
  auto owner = engine::initialize(configuration, seed);
  const auto initial =
      native::initialization_record(configuration, seed, owner);
  const auto root =
      optimizer::create_state(configuration, owner.parameter_registry());
  const auto gradients = native::gradients_for(owner);
  std::vector<std::uint64_t> frozen;
  for (std::size_t index = 0U; index < optimizer::update_cohort_count(
                                           configuration.model_configuration());
       ++index) {
    frozen.push_back(index);
  }
  const auto updated = fixtures::apply_device_optimizer_step(
      configuration, native::step_content(true), owner.parameter_registry(),
      gradients, root, optimizer::OptimizerFreezeSelection(std::move(frozen)));
  const optimizer::OptimizerStateAndLedger later(
      updated.optimizer_state(),
      optimizer::NeuronResetGenerationLedger::root(initial.sha256()));
  const auto inputs = lineage_inputs(
      configuration, updated.parameter_registry(), later, initial);
  // Then: the checks verify retain the new generation.
  CHECK(updated.parameter_registry().fingerprint_sha256() ==
        owner.parameter_registry().fingerprint_sha256());
  CHECK(updated.parameter_registry().generation_identity() !=
        owner.parameter_registry().generation_identity());
  CHECK(detail::admit_snapshot_training_state(
            configuration, updated.parameter_registry(), inputs)
            .optimizer_state()
            .cohort_ages()
            .update_count() == 1U);
  CHECK_THROWS_AS(static_cast<void>(detail::admit_snapshot_training_state(
                      configuration, owner.parameter_registry(), inputs)),
                  detail::TrainingStateIdentityError);
}

} // namespace
