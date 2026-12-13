#include "doctest/doctest.h"

#include <algorithm>
#include <array>
#include <filesystem>
#include <string>

#include "../../source/runner/capability/capability_route.hpp"
#include "../../source/runner/runner_internal.hpp"
#include "capability/capability_process_test_support.hpp"
#include "graph_process_test_support.hpp"
#include "kamerton/artifacts/filesystem.hpp"
#include "kamerton/hip/runner/application.hpp"
#include "process_test_support.hpp"
#include "reset/reset_test_support.hpp"
#include "runner_test_support.hpp"
#include "training/train_step_test_support.hpp"

namespace {
namespace runner = kamerton::hip::runner;
namespace detail = runner::detail;
namespace native = kamerton::hip::engine::test_support;
namespace process = runner::process_test_support;
namespace graph = runner::graph_process_test_support;
namespace reset = runner::reset_test_support;
namespace training = runner::train_step_test_support;
namespace support = runner::test_support;
namespace cap = runner::capability_process_test_support;
using native::expect;
using process::maximum_artifact_bytes;
using process::published;

TEST_CASE("Should refuse the rocm_hip route with byte-identical native and "
          "process reports when the executable lacks HIP") {
  for (const auto &route : cap::device_route_cases()) {
    CAPTURE(route.verb);
    // Given: one gfx1151 request to an executable built without HIP.
    const auto request = ::kamerton::contracts::protocol::parse_request(
        support::bytes(route.request));
    const auto directory = process::case_directory("host-only-device");
    graph::retain_request(directory, route.request, route.inputs);
    // When: the process and the native path each execute it.
    const int exit = process::run_executable(directory, route.verb);
    const auto native_result = runner::execute_request(request, route.inputs);
    // Then: the process outcome is the refusal, and the native report is
    // byte-identical to the published one.
    cap::expect_route_outcome(route, directory, exit);
    expect(std::ranges::equal(native_result.report_bytes(),
                              published(directory, "report.json")),
           "native and process reports differ without HIP");
  }
}

TEST_CASE("Should refuse the gfx1151 backward route when the executable lacks "
          "the HIP device route") {
  // Given: a host-only build and an otherwise ordinary gfx1151 request.
  const auto inputs = graph::inputs_for(true, "mean_squared_error");
  const auto request = graph::on_device(
      graph::backward_request(true, "mean_squared_error", inputs));
  // When: the ordinary executable admits it.
  const auto directory = process::case_directory("gpu-backward");
  graph::retain_request(directory, request, inputs);
  const int exit_code = process::run_executable(directory, "backward");
  // Then: it honestly refuses (exit 5) under the device route's target
  // predicate, which it cannot observe, and never computes on the host.
  expect(exit_code == 5, "host-only device backward exit differs");
  const auto document =
      detail::parse_protocol_json(::kamerton::artifacts::read_bounded_file(
          directory / "outputs/report.json", maximum_artifact_bytes));
  const auto &refusal = detail::require_object(
      detail::required(detail::require_object(document, "report"), "refusal",
                       "report"),
      "refusal");
  expect(detail::require_string(
             detail::required(refusal, "capability_predicate_id", "refusal"),
             "predicate") ==
                 "cpp_hip.rocm_hip.hipblaslt.target_identity_observed" &&
             !std::filesystem::exists(directory / "outputs/gradient_snapshot"),
         "host-only build substituted the CPU for a device backward");
}

TEST_CASE("Should refuse device reset without host substitution when the "
          "executable lacks HIP") {
  // Given: an admitted GPU request in the host-only build.
  const std::array coordinates{
      reset::Coordinate{.block_number = 0U, .intermediate_index = 2U}};
  const auto fixture = reset::reset_fixture({.bf16 = true,
                                             .loss = "mean_squared_error",
                                             .optimizer = "adamw32",
                                             .width = 64U},
                                            reset::selection_json(coordinates));
  const auto request = ::kamerton::contracts::protocol::parse_request(
      support::bytes(graph::on_device(reset::reset_request(fixture, true))));
  // When: the public application reaches device capability admission.
  const auto result = runner::execute_request(request, fixture.inputs);
  // Then: it emits capability refusal, never a host-computed state.
  CHECK(result.exit_code() == 5U);
  CHECK(result.outputs().empty());
  detail::authenticate_report(request, result);
}

TEST_CASE("Should refuse the host reset when an internal call carries a device "
          "configuration") {
  // Given: a gfx1151 request reaching the internal reset route in a host-only
  // build; capability admission must refuse rather than substitute host math.
  const training::TrainingCase row{.bf16 = true,
                                   .loss = "mean_squared_error",
                                   .optimizer = "adamw32",
                                   .width = 2U};
  const std::array coordinates{
      reset::Coordinate{.block_number = 0U, .intermediate_index = 0U}};
  auto fixture = reset::reset_fixture(row, reset::selection_json(coordinates));
  const auto text_request = reset::reset_request(fixture, true);
  const auto request = ::kamerton::contracts::protocol::parse_request(
      support::bytes(text_request));
  const auto configuration = detail::admit_configuration(request);
  // When: the internal reset executor receives the device configuration.
  // Then: the reset refuses before any material or state is produced.
  CHECK_THROWS_AS(static_cast<void>(detail::execute_reset_neurons_request(
                      request, configuration, fixture.inputs)),
                  detail::CapabilityRefusalError);
}

} // namespace
