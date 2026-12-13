#include "doctest/doctest.h"

#include "../../source/optimizer/device/device_reset.hpp"
#include "../../source/optimizer/device/device_step.hpp"
#include "../../source/runner/reset/reset_internal.hpp"
#include "../optimizer/optimizer_state_test_support.hpp"
#include "training/receipt_port_test_support.hpp"
#include "training/train_step_test_support.hpp"

namespace {
namespace optimizer = kamerton::hip::optimizer;
namespace engine = kamerton::hip::engine;
namespace runner = kamerton::hip::runner;
namespace support = optimizer::optimizer_state_test_support;
namespace training = runner::train_step_test_support;
using runner::receipt_port_test_support::ReceiptPort;

TEST_CASE("Should authenticate reset publication on host when a typed port "
          "returns complete device receipts") {
  for (const std::string_view variant :
       {"adamw32", "hybrid_blockwise_adamw8bit"}) {
    // Given: real authenticated material and an existing host reset oracle;
    // the fake port only serves its completed outputs, never computes math.
    const auto configuration = engine::test_support::admit_payload(
        training::configuration_json({.bf16 = true,
                                      .loss = "mean_squared_error",
                                      .optimizer = variant,
                                      .width = 64U},
                                     true));
    const auto initialization = engine::test_support::initialization(31U);
    const auto owner = engine::initialize(configuration, initialization);
    const auto lineage =
        support::initialization_record(configuration, initialization, owner);
    const optimizer::OptimizerStateAndLedger source(
        optimizer::create_state(configuration, owner.parameter_registry()),
        optimizer::NeuronResetGenerationLedger::root(lineage.sha256()));
    const auto dumped = optimizer::dump_state(
        configuration, owner.parameter_registry(), source);
    const auto request = support::reset_request(
        configuration, owner.parameter_registry(), dumped, lineage,
        {optimizer::OptimizerResetCoordinate{.block_number = 0U,
                                             .intermediate_index = 2U}});
    const runner::detail::EngineResetMaterial material(
        configuration, lineage,
        owner.parameter_registry().generation_identity().value());
    const auto expected = optimizer::reset_state(configuration, lineage,
                                                 owner.parameter_registry(),
                                                 source, request, material);
    ReceiptPort device;
    device.prepare_reset(expected.parameter_registry(),
                         expected.state_and_ledger().optimizer_state());
    // When: the production device orchestrator authenticates and publishes.
    const auto actual = optimizer::reset_state_on_device(
        configuration, lineage, owner.parameter_registry(), source, request,
        material, device);
    // Then: the full state, generation and event agree, and every typed receipt
    // was consumed; a nonfinite receipt refuses before publication.
    CHECK(device.consumed == device.receipts.size());
    CHECK(actual.parameter_registry().fingerprint_sha256() ==
          expected.parameter_registry().fingerprint_sha256());
    CHECK(std::ranges::equal(actual.event_payload(), expected.event_payload()));
    const auto state_bytes = [&](const auto &candidate) {
      return optimizer::dump_state_tensorpack(
          configuration, candidate.parameter_registry(),
          candidate.state_and_ledger().optimizer_state());
    };
    CHECK(state_bytes(actual) == state_bytes(expected));
    device.consumed = 0U;
    device.reject_status = true;
    CHECK_THROWS_AS(static_cast<void>(optimizer::reset_state_on_device(
                        configuration, lineage, owner.parameter_registry(),
                        source, request, material, device)),
                    optimizer::OptimizerError);
    const auto retained = optimizer::dump_state(
        configuration, owner.parameter_registry(), source);
    CHECK(std::ranges::equal(retained.payloads().descriptor_bytes(),
                             dumped.payloads().descriptor_bytes()));
  }
}

TEST_CASE("Should validate private sequence publication on host when the typed "
          "candidate is complete") {
  // Given: a finite next-generation candidate represented by opaque test-port
  // storage.
  const auto configuration = support::training_configuration();
  auto owner = engine::initialize(configuration,
                                  engine::test_support::initialization(32U));
  const auto source =
      optimizer::create_state(configuration, owner.parameter_registry());
  const auto expected = support::make_aged_host_candidate(
      configuration, support::step_content(), owner.parameter_registry(),
      source, 0.125F, true);
  ReceiptPort device;
  optimizer::DeviceOptimizerStepCandidate candidate{
      .parameters = {},
      .state = optimizer::admit_state_on_device(
          configuration, expected.parameter_registry(),
          expected.optimizer_state(), device)};
  for (const auto &entry : expected.parameter_registry().entries()) {
    candidate.parameters.push_back(device.view(entry.tensor().values()));
  }
  // When: the real publication path validates the complete private candidate.
  const auto published = optimizer::publish_device_sequence(
      configuration, owner.parameter_registry(), source, candidate,
      expected.parameter_registry().generation_identity(), 1U, device);
  // Then: state and generation match; stale lineage and count mismatches
  // refuse.
  CHECK(published.parameter_registry().fingerprint_sha256() ==
        expected.parameter_registry().fingerprint_sha256());
  CHECK(published.parameter_registry().generation_identity() ==
        expected.parameter_registry().generation_identity());
  CHECK(optimizer::dump_state_tensorpack(configuration,
                                         published.parameter_registry(),
                                         published.optimizer_state()) ==
        optimizer::dump_state_tensorpack(configuration,
                                         expected.parameter_registry(),
                                         expected.optimizer_state()));
  CHECK_THROWS_AS(
      static_cast<void>(optimizer::publish_device_sequence(
          configuration, owner.parameter_registry(), source, candidate,
          owner.parameter_registry().generation_identity(), 1U, device)),
      optimizer::OptimizerError);
  CHECK_THROWS_AS(
      static_cast<void>(optimizer::publish_device_sequence(
          configuration, owner.parameter_registry(), source, candidate,
          expected.parameter_registry().generation_identity(), 2U, device)),
      optimizer::OptimizerError);
}

} // namespace
