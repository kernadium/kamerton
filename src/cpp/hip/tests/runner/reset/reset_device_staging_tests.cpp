#include "doctest/doctest.h"

#include "../../../source/backend/optimizer_device/optimizer_device_port.hpp"
#include "../../../source/runner/application/application_internal.hpp"
#include "../../../source/runner/runner_internal.hpp"
#include "../graph_process_test_support.hpp"
#include "../training/training_continuation_test_support.hpp"
#include "kamerton/hip/optimizer/optimizer.hpp"
#include "kamerton/hip/runner/application.hpp"
#include "reset_test_support.hpp"

namespace {
namespace runner = kamerton::hip::runner;
namespace detail = runner::detail;
namespace reset = runner::reset_test_support;
namespace training = runner::train_step_test_support;
namespace graph = runner::graph_process_test_support;
namespace native = kamerton::hip::engine::test_support;
namespace engine = kamerton::hip::engine;
namespace optimizer = kamerton::hip::optimizer;

reset::ResetFixture staged_fixture(std::string_view optimizer) {
  const std::array coordinates{
      reset::Coordinate{.block_number = 0U, .intermediate_index = 2U}};
  return reset::reset_fixture({.bf16 = true,
                               .loss = "mean_squared_error",
                               .optimizer = optimizer,
                               .width = 64U},
                              reset::selection_json(coordinates));
}

::kamerton::contracts::protocol::RunnerRequest
staged_request(const reset::ResetFixture &fixture) {
  return ::kamerton::contracts::protocol::parse_request(
      runner::test_support::bytes(
          graph::on_device(reset::reset_request(fixture, true))));
}

TEST_CASE("Should authenticate completed reset artifacts when the ordinary "
          "writer composes their report") {
  // Given: a completed GPU transaction using the same reset artifact owner.
  const auto fixture = staged_fixture("adamw32");
  const auto request = ::kamerton::contracts::protocol::parse_request(
      runner::test_support::bytes(reset::reset_request(fixture, true)));
  const auto completed = detail::execute_reset_neurons_request(
      request, detail::admit_configuration(request), fixture.inputs);
  // When: completed artifacts enter the ordinary report composition boundary.
  const auto result = runner::completed_reset_result(request, completed);
  const auto ordinary = runner::execute_request(request, fixture.inputs);
  // Then: reports are identical, while incomplete output sets cannot escape.
  CHECK(std::ranges::equal(result.report_bytes(), ordinary.report_bytes()));
  REQUIRE(result.outputs().size() == 5U);
  auto incomplete = completed;
  incomplete.outputs.pop_back();
  runner::test_support::expect_runner_error(
      [&] {
        try {
          static_cast<void>(
              runner::completed_reset_result(request, std::move(incomplete)));
        } catch (const runner::RunnerError &error) {
          CHECK(detail::runner_error_exit_code(error.code()) == 1U);
          throw;
        }
      },
      runner::RunnerErrorCode::output_set_mismatch);
}

TEST_CASE("Should bind all five reset outputs when the ordinary device request "
          "transaction executes") {
  // Given: initial FP32 AdamW32 and q8-eligible states with selected slices.
  for (const std::string_view optimizer :
       {"adamw32", "hybrid_blockwise_adamw8bit"}) {
    const auto fixture = staged_fixture(optimizer);
    const auto request = staged_request(fixture);
    const auto configuration =
        native::admit_payload(std::string(request.configuration_json()));
    using Port = kamerton::hip::backend::HipOptimizerDevicePort;
    const auto programs = Port::process_program_executions();
    // When: the real executable publishes the ordinary device transaction.
    const auto published = runner::training_continuation_test_support::run(
        graph::on_device(reset::reset_request(fixture, true)), fixture.inputs);
    detail::authenticate_report(request, published);
    const auto result = runner::completed_reset_result(
        request, detail::execute_reset_neurons_request(request, configuration,
                                                       fixture.inputs));
    detail::authenticate_report(request, result);
    // Then: actual device programs emit mutually authenticated state/history.
    REQUIRE(result.outputs().size() == 5U);
    CHECK(Port::process_program_executions() > programs);
    const auto &parameters =
        training::named(result.outputs(), "next_parameters");
    const auto &event_payload =
        training::named(result.outputs(), "neuron_reset_event");
    const auto event = optimizer::load_reset_event(
        event_payload.bytes(),
        optimizer::PayloadIdentity(event_payload.bytes().size(),
                                   event_payload.reference().sha256()));
    CHECK(event.action_identity_sha256() == request.sha256());
    auto owner = engine::load_parameters(configuration, parameters.bytes(),
                                         parameters.reference().sha256());
    engine::load_state(owner, parameters.bytes(),
                       engine::EngineStateArtifact(
                           parameters.bytes().size(),
                           parameters.reference().sha256(),
                           event.post_parameter_generation(),
                           owner.parameter_registry().fingerprint_sha256()));
    const auto &descriptor =
        training::named(result.outputs(), "next_optimizer_state");
    const auto &moments =
        training::named(result.outputs(), "next_optimizer_state_tensorpack");
    const auto &ledger =
        training::named(result.outputs(), "next_neuron_reset_ledger");
    const auto state = optimizer::load_state(
        configuration, owner.parameter_registry(),
        optimizer::OptimizerStateArtifactPayloads(
            training::copy_bytes(descriptor.bytes()),
            training::copy_bytes(moments.bytes()),
            training::copy_bytes(ledger.bytes())),
        optimizer::PayloadIdentity(descriptor.bytes().size(),
                                   descriptor.reference().sha256()));
    CHECK(state.optimizer_state().cohort_ages().update_count() == 0U);
    CHECK(event.post_generation_ledger_sha256() == ledger.reference().sha256());
    CHECK(state.neuron_reset_generation_ledger()
              .entries()
              .front()
              .neuron_reset_generation() == 1U);
    CHECK(std::ranges::equal(result.report_bytes(), published.report_bytes()));
    for (const auto &output : result.outputs()) {
      CHECK(std::ranges::equal(
          output.bytes(),
          training::named(published.outputs(), output.reference().name())
              .bytes()));
    }
  }
}

} // namespace
