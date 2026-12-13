#include "doctest/doctest.h"

#include "../../../source/backend/optimizer_device/optimizer_device_port.hpp"
#include "../graph_process_test_support.hpp"
#include "../report_surgery.hpp"
#include "../training/train_test_support.hpp"
#include "kamerton/hip/runner/application.hpp"

namespace {
namespace runner = kamerton::hip::runner;
namespace train = runner::train_test_support;
namespace graph = runner::graph_process_test_support;
namespace detail = runner::detail;
namespace surgery = runner::report_surgery;

void require_atomic_sequence(bool device) {
  // Given: a valid first batch followed by a checksum-bound malformed target.
  auto fixture = train::train_fixture({.bf16 = true,
                                       .loss = "mean_squared_error",
                                       .optimizer = "adamw32",
                                       .width = 16U},
                                      2U);
  fixture.steps.back() = runner::process_test_support::tensor_input(
      train::step_role(1U, "target"), std::vector<std::byte>{std::byte{0}});
  const auto inputs = train::request_inputs(fixture);
  const auto text = train::train_request(fixture, true, inputs);
  const auto request = ::kamerton::contracts::protocol::parse_request(
      runner::test_support::bytes(device ? graph::on_device(text) : text));
  using Port = kamerton::hip::backend::HipOptimizerDevicePort;
  const auto programs = Port::process_program_executions();
  // When: the first device update completes but the second batch cannot run.
  if (device) {
    // The internal operation and public route must both reject a later batch
    // without exposing the already computed private candidate.
    kamerton::hip::engine::test_support::expect_engine_error(
        [&] {
          static_cast<void>(detail::execute_train_request(
              request, detail::admit_configuration(request), inputs));
        },
        kamerton::hip::engine::EngineErrorCode::tensorpack_refused,
        "a malformed later batch escaped the private sequence");
  }
  const auto result = runner::execute_request(request, inputs);
  // Then: neither state nor private step evidence escapes the failed request.
  if (device) {
    CHECK(Port::process_program_executions() > programs);
  }
  CHECK(result.exit_code() == 4U);
  CHECK(result.outputs().empty());
  const auto report = detail::parse_protocol_json(result.report_bytes());
  const auto &provenance = surgery::member(report, "provenance");
  CHECK(std::get<detail::JsonValue::Array>(
            surgery::member(provenance, "train_steps").storage)
            .empty());
  CHECK(detail::is_null(surgery::member(provenance, "update_evidence")));
}

TEST_CASE(
    "Should publish no private sequence when a later native training batch "
    "is malformed") {
  // Given: valid initial batch, malformed successor, no publication.
  // When: require_atomic_sequence exercises the stated case inputs.
  // Then: valid initial batch, malformed successor, no publication.
  require_atomic_sequence(false);
}

TEST_CASE("Should publish no private sequence when a later HIP training batch "
          "is malformed") {
  // Given: the same transaction boundary on the actual device route.
  // When: require_atomic_sequence exercises the stated case inputs.
  // Then: the same transaction boundary on the actual device route.
  require_atomic_sequence(true);
}

} // namespace
