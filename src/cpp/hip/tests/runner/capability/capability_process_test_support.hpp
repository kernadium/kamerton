#pragma once

#include <array>
#include <cstddef>
#include <filesystem>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../../../source/runner/capability/capability_route.hpp"
#include "../../../source/runner/runner_internal.hpp"
#include "../../engine/engine_test_support.hpp"
#include "../graph_process_test_support.hpp"
#include "../process_test_support.hpp"
#include "../reset/reset_test_support.hpp"
#include "../runner_test_support.hpp"
#include "../training/train_step_test_support.hpp"
#include "../training/train_test_support.hpp"
#include "capability_test_support.hpp"
#include "kamerton/hip/runner/publication.hpp"

namespace kamerton::hip::runner::capability_process_test_support {

namespace runner = kamerton::hip::runner;
namespace detail = runner::detail;
namespace native = kamerton::hip::engine::test_support;
namespace process = runner::process_test_support;
namespace graph = runner::graph_process_test_support;
namespace training = runner::train_step_test_support;
namespace support = runner::test_support;
namespace capability = runner::capability_test_support;

/** One ordinary rocm_hip request of each refusal-relevant verb, with the
 * artifacts its child reads. */
struct RouteCase final {
  std::string_view verb;
  std::string request;
  std::vector<::kamerton::artifacts::ArtifactPayload> inputs;
};

[[nodiscard]] inline std::vector<RouteCase> device_route_cases() {
  const auto exact = graph::exact_graph_fixture("mean_squared_error");
  const auto forward = graph::on_device(graph::graph_request(
      "mean_squared_error", exact.inputs, exact.graph_configuration));
  auto fixture = training::training_fixture({.bf16 = true,
                                             .loss = "mean_squared_error",
                                             .optimizer = "adamw32",
                                             .width = 16U},
                                            7U);
  std::vector<RouteCase> cases;
  const auto sequence = runner::train_test_support::one_step_fixture(fixture);
  const auto train_inputs =
      runner::train_test_support::request_inputs(sequence);
  cases.push_back(
      {.verb = "train",
       .request = graph::on_device(runner::train_test_support::train_request(
           sequence, true, train_inputs)),
       .inputs = train_inputs});
  cases.push_back(
      {.verb = "capabilities",
       .request = support::request_json("capabilities", false, false, "{}",
                                        graph::device_execution()),
       .inputs = {}});
  cases.push_back(
      {.verb = "forward", .request = forward, .inputs = exact.inputs});
  cases.push_back({.verb = "backward",
                   .request = graph::as_backward(forward, "mean_squared_error"),
                   .inputs = exact.inputs});
  cases.push_back(
      {.verb = "train-step",
       .request = graph::on_device(training::train_step_request(fixture, true)),
       .inputs = std::move(fixture.inputs)});
  const std::array coordinates{runner::reset_test_support::Coordinate{
      .block_number = 0U, .intermediate_index = 0U}};
  auto reset = runner::reset_test_support::reset_fixture(
      {.bf16 = true,
       .loss = "mean_squared_error",
       .optimizer = "adamw32",
       .width = 16U},
      runner::reset_test_support::selection_json(coordinates));
  cases.push_back({.verb = "reset-neurons",
                   .request = graph::on_device(
                       runner::reset_test_support::reset_request(reset, true)),
                   .inputs = std::move(reset.inputs)});
  return cases;
}

/** The native writer's bytes for the device route's target refusal. */
[[nodiscard]] inline std::vector<std::byte> native_target_refusal(
    const ::kamerton::contracts::protocol::RunnerRequest &request) {
  const auto refusal = detail::device_route_refusal(
      detail::DeviceRouteObservation{}, capability::execution_of(request));
  if (!refusal.has_value()) {
    throw std::runtime_error("an unobserved device must refuse");
  }
  const auto result = runner::refusal_result(request, *refusal);
  return {result.report_bytes().begin(), result.report_bytes().end()};
}

/** Every implemented device route requires the same observed target. */
inline void expect_route_outcome(const RouteCase &route,
                                 const std::filesystem::path &directory,
                                 int exit) {
  const auto request = ::kamerton::contracts::protocol::parse_request(
      support::bytes(route.request));
  const auto report_bytes = process::published(directory, "report.json");
  native::expect(exit == 5, "a device-route request without its device did not "
                            "refuse with exit 5");
  native::expect(report_bytes == native_target_refusal(request),
                 "the process refusal differs from the native refusal bytes");
  native::expect(
      std::distance(std::filesystem::directory_iterator(directory / "outputs"),
                    std::filesystem::directory_iterator{}) == 1,
      "a refused device-route request published an output");
}

} // namespace kamerton::hip::runner::capability_process_test_support
