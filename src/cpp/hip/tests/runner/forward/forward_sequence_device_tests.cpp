#include "doctest/doctest.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "../../../../test/forward_sequence_test_support.hpp"
#include "forward_sequence_test_helpers.hpp"

namespace {
using namespace kamerton::hip::runner::forward_sequence_test_helpers;

TEST_CASE("Should publish an actual HIP forward prefix when the maximum is "
          "unbounded without materializing it") {
  // Given: a two-step forward sequence paired with a session-maximum control.
  namespace protocol = kamerton::contracts::protocol;
  const std::array<std::string_view, 2U> roles{"step_00000000_input",
                                               "step_00000001_input"};
  auto inputs = sequence_inputs(roles);
  const auto control = std::ranges::find(
      inputs, std::string(detail::forward_control_role),
      [](const auto &payload) { return payload.reference().name(); });
  REQUIRE(control != inputs.end());
  *control = control_input(2147483647U);
  const auto request =
      protocol::parse_request(support::bytes(request_json(true, "", inputs)));
  const auto admitted = native::admit_payload(configuration(true, ""));
  const auto weights = engine::load_parameters(
      admitted, inputs.front().bytes(), inputs.front().reference().sha256());
  // The maximum only bounds commands; admission retains the two actual K
  // inputs.
  const auto prepared = detail::prepare_forward_sequence(
      request, admitted, inputs, weights,
      protocol::ForwardSequenceMode::session_maximum);
  // When: a single-step prefix executes and an overrun attempt is checked.
  const auto result =
      kamerton::test::run_single_step_prefix_session<runner::RunnerError>(
          *prepared, 2147483647U);
  // Then: only the single executed step output is published, matches a
  // single-step GPU process bit-for-bit, and extensions fail.
  REQUIRE(result.outputs.size() == 1U);
  const auto output = pack::read_tensor_pack(
      result.outputs.front().bytes(),
      result.outputs.front().reference().sha256(), budget);
  REQUIRE(output.records().size() == 1U);
  const std::array<std::uint64_t, 2U> output_shape{1U, 2U};
  expect_finite_tensor_record(output.records().front(), "output",
                              data::ElementDataType::bfloat16, output_shape,
                              "forward sequence prefix output is malformed");
  const std::array<float, graph::default_input_width> first{
      0.0F, 0.5F, -0.25F, 0.125F, -0.5F, 0.25F, 0.75F, -0.125F};
  const std::vector<::kamerton::artifacts::ArtifactPayload> single_inputs{
      inputs.front(),
      tensor_input("input",
                   pack::write_tensor_pack(
                       std::array{record<float>(
                           "input", first, {1U, graph::default_input_width})},
                       budget)),
  };
  const auto single_directory = case_directory("prefix-single");
  retain_request(single_directory, request_json(true, "", single_inputs),
                 single_inputs);
  REQUIRE(run_executable(single_directory) == 0);
  CHECK(std::ranges::equal(
      result.outputs.front().bytes(),
      ::kamerton::artifacts::read_bounded_file(
          single_directory / "outputs/output", budget.maximum_file_bytes)));
  CHECK_THROWS_AS(prepared->run(1U), runner::RunnerError);
  CHECK_THROWS_AS(static_cast<void>(prepared->finish_completed_prefix()),
                  runner::RunnerError);
  const auto overrun = detail::prepare_forward_sequence(
      request, admitted, inputs, weights,
      protocol::ForwardSequenceMode::session_maximum);
  overrun->run(1U);
  CHECK_THROWS_AS(overrun->run(2147483647U), runner::RunnerError);
  CHECK_THROWS_AS(static_cast<void>(overrun->finish_completed_prefix()),
                  runner::RunnerError);
}

TEST_CASE("Should publish the actual last output when an ordinary process "
          "executes a partial forward cycle") {
  // Given: Four distinct authenticated packs, not four cached predictions.
  const auto original = inputs_for(true, "");
  const std::array<std::array<float, graph::default_input_width>, 4U> cycle{
      {{0.125F, -0.75F, 0.25F, -0.5F, 0.5F, -0.125F, 0.75F, -0.25F},
       {0.375F, 0.25F, -0.5F, 0.125F, -0.75F, 0.5F, -0.25F, 0.625F},
       {-0.625F, 0.5F, 0.125F, -0.375F, 0.25F, -0.75F, 0.5F, -0.125F},
       {0.875F, -0.25F, -0.125F, 0.5F, -0.375F, 0.25F, -0.5F, 0.75F}}};
  for (const std::size_t count : {7U, 10U}) {
    CAPTURE(count);
    std::vector<::kamerton::artifacts::ArtifactPayload> inputs{
        original.front(), control_input(static_cast<std::uint32_t>(count))};
    for (std::size_t ordinal = 0U; ordinal < cycle.size(); ++ordinal) {
      const std::array records{record<float>("input",
                                             cycle[ordinal % cycle.size()],
                                             {1U, graph::default_input_width})};
      inputs.push_back(
          tensor_input(runner::train_test_support::step_role(ordinal, "input"),
                       pack::write_tensor_pack(records, budget)));
    }
    const auto request = request_json(true, "", inputs);
    const auto directory = case_directory();
    retain_request(directory, request, inputs);
    const std::vector<::kamerton::artifacts::ArtifactPayload> tail_inputs{
        original.front(),
        tensor_input("input",
                     pack::write_tensor_pack(
                         std::array{record<float>(
                             "input", cycle[(count - 1U) % cycle.size()],
                             {1U, graph::default_input_width})},
                         budget)),
    };
    const auto tail_directory = case_directory("cycle-tail");
    retain_request(tail_directory, request_json(true, "", tail_inputs),
                   tail_inputs);
    // When: The real ordinary executable handles every ordered forward role
    // and an independent single-step executable evaluates the exact tail input.
    CHECK(run_executable(directory) == 0);
    CHECK(run_executable(tail_directory) == 0);
    // Then: The final pack matches the single-step GPU tail bit-for-bit, with
    // no optimizer/cache/loss authority.
    const auto output_bytes = ::kamerton::artifacts::read_bounded_file(
        directory / "outputs/output", budget.maximum_file_bytes);
    const auto tail_bytes = ::kamerton::artifacts::read_bounded_file(
        tail_directory / "outputs/output", budget.maximum_file_bytes);
    CHECK(output_bytes == tail_bytes);
    const auto output = pack::read_tensor_pack(
        output_bytes, pack::hash_tensor_pack(output_bytes), budget);
    REQUIRE(output.records().size() == 1U);
    const std::array<std::uint64_t, 2U> output_shape{1U, 2U};
    expect_finite_tensor_record(output.records().front(), "output",
                                data::ElementDataType::bfloat16, output_shape,
                                "partial forward cycle output is malformed");
    const auto report = native::text(::kamerton::artifacts::read_bounded_file(
        directory / "outputs/report.json", 65536U));
    CHECK(report.contains("\"snapshots\":[]"));
    CHECK(report.contains("\"train_steps\":[]"));
    CHECK_FALSE(
        std::filesystem::exists(directory / "outputs/activation_cache"));
    CHECK_FALSE(std::filesystem::exists(directory / "outputs/loss"));
  }
}

} // namespace
