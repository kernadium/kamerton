#include "doctest/doctest.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "../../../source/backend/optimizer_device/optimizer_device_port.hpp"
#include "../../../source/runner/application/application_internal.hpp"
#include "../../../source/runner/training/train_internal.hpp"
#include "kamerton/contracts/protocol/train_sequence.hpp"
#include "train_process_test_support.hpp"

using namespace kamerton::hip::runner::train_process_test_support;

namespace {
namespace protocol = kamerton::contracts::protocol;
namespace backend = kamerton::hip::backend;

struct DiagnosticDownloadDelta final {
  std::uint64_t transfers;
  std::uint64_t bytes;
};

template <typename Operation>
[[nodiscard]] DiagnosticDownloadDelta
measure_diagnostic_downloads(Operation &&operation) {
  constexpr auto diag = static_cast<std::size_t>(
      backend::DeviceTransferKind::diagnostic_download);
  const auto before =
      backend::HipOptimizerDevicePort::thread_graph_transfer_ledger();
  std::forward<Operation>(operation)();
  const auto after =
      backend::HipOptimizerDevicePort::thread_graph_transfer_ledger();
  return {
      .transfers =
          after.transfer_count.at(diag) - before.transfer_count.at(diag),
      .bytes = after.byte_count.at(diag) - before.byte_count.at(diag),
  };
}

[[nodiscard]] kamerton::artifacts::ArtifactPayload
train_control(std::uint32_t step_count) {
  const std::string text =
      R"({"schema":"kamerton.train-sequence-control/v1","step_count":)" +
      std::to_string(step_count) + "}";
  const auto raw = support::bytes(text);
  return process::json_input("train_sequence_control",
                             "kamerton:engine_protocol:1.0",
                             std::vector<std::byte>(raw.begin(), raw.end()));
}

[[nodiscard]] train::TrainFixture
unrolled_cyclic_fixture(const train::TrainFixture &cyclic,
                        std::size_t total_steps) {
  train::TrainFixture unrolled = cyclic;
  const std::size_t pair_count = cyclic.steps.size() / 2U;
  unrolled.steps.clear();
  for (std::size_t step = 0U; step < total_steps; ++step) {
    const std::size_t pair = step % pair_count;
    const auto &in_bytes = cyclic.steps.at(2U * pair).bytes();
    const auto &tgt_bytes = cyclic.steps.at((2U * pair) + 1U).bytes();
    unrolled.steps.push_back(process::tensor_input(
        train::step_role(step, "input"),
        std::vector<std::byte>(in_bytes.begin(), in_bytes.end())));
    unrolled.steps.push_back(process::tensor_input(
        train::step_role(step, "target"),
        std::vector<std::byte>(tgt_bytes.begin(), tgt_bytes.end())));
  }
  return unrolled;
}

TEST_CASE(
    "Should match unrolled ordinary train bit-for-bit when cyclic train "
    "session finishes on pair zero or a nonzero pair across both losses") {
  struct Schedule final {
    std::uint32_t first_run;
    std::uint32_t second_run;
    std::string_view expected_ordinal;
    std::string_view expected_input_role;
    std::string_view expected_target_role;
  };
  constexpr std::array schedules{
      Schedule{.first_run = 2U,
               .second_run = 3U,
               .expected_ordinal = "00000000",
               .expected_input_role = "step_00000000_input",
               .expected_target_role = "step_00000000_target"},
      Schedule{.first_run = 1U,
               .second_run = 3U,
               .expected_ordinal = "00000001",
               .expected_input_role = "step_00000001_input",
               .expected_target_role = "step_00000001_target"},
  };
  for (const std::string_view loss_name :
       {"mean_squared_error", "softmax_cross_entropy"}) {
    for (const auto &schedule : schedules) {
      const std::size_t total_steps =
          static_cast<std::size_t>(schedule.first_run) + schedule.second_run;
      CAPTURE(loss_name);
      CAPTURE(total_steps);
      // Given: K=2 distinct BF16 pairs at hipBLASLt-admitted width 16 with
      // upper bound L=7, compared against an unrolled ordinary train of the
      // same wrapped sequence ending on pair 0 (5 steps) or pair 1 (4 steps).
      const training::TrainingCase row{.bf16 = true,
                                       .loss = loss_name,
                                       .optimizer = "adamw32",
                                       .width = 16U};
      const auto cyclic_fixture = train::train_fixture(row, 2U);
      auto cyclic_inputs = train::request_inputs(cyclic_fixture);
      cyclic_inputs.push_back(train_control(7U));
      const auto cyclic_request = protocol::parse_request(support::bytes(
          train::train_request(cyclic_fixture, true, cyclic_inputs)));
      const auto admitted = json::admit_configuration(cyclic_request);

      const auto unrolled_fixture =
          unrolled_cyclic_fixture(cyclic_fixture, total_steps);
      const auto unrolled_inputs = train::request_inputs(unrolled_fixture);
      const auto unrolled_request = protocol::parse_request(support::bytes(
          train::train_request(unrolled_fixture, true, unrolled_inputs)));
      auto unrolled_prepared =
          json::prepare_train(unrolled_request, admitted, unrolled_inputs,
                              kamerton::runner::TrainSchedule::fixed_session());
      const auto unrolled_run_diag = measure_diagnostic_downloads([&] {
        CHECK(unrolled_prepared->run(static_cast<std::uint32_t>(total_steps)) ==
              total_steps);
      });
      std::optional<json::TrainArtifacts> unrolled_artifacts_opt;
      const auto unrolled_finish_diag = measure_diagnostic_downloads(
          [&] { unrolled_artifacts_opt.emplace(unrolled_prepared->finish()); });
      const auto &unrolled_artifacts = *unrolled_artifacts_opt;

      // When: PreparedTrain runs two cyclic chunks and finishes early (< L=7)
      // using the single-parsed AdmittedCyclicSchedule.
      const auto admitted_schedule =
          kamerton::runner::admit_cyclic_train_schedule(
              cyclic_request, [&](const protocol::ArtifactReference &) {
                return cyclic_inputs.back();
              });
      const auto cyclic_schedule =
          kamerton::runner::TrainSchedule::cyclic_session(admitted_schedule);
      auto prepared = json::prepare_train(cyclic_request, admitted,
                                          cyclic_inputs, cyclic_schedule);
      CHECK(prepared->work_limit() == 7U);
      CHECK_THROWS_WITH_AS(
          static_cast<void>(prepared->finish()),
          "train publication requires a valid live completed prefix",
          runner::RunnerError);
      const auto cyclic_run_diag = measure_diagnostic_downloads([&] {
        CHECK(prepared->run(schedule.first_run) == schedule.first_run);
        CHECK(prepared->run(schedule.second_run) == total_steps);
      });
      CHECK_THROWS_WITH_AS(static_cast<void>(prepared->run(4U)),
                           "train requires a live nonempty remaining prefix",
                           runner::RunnerError);
      std::optional<json::TrainArtifacts> cyclic_artifacts_opt;
      const auto cyclic_finish_diag = measure_diagnostic_downloads(
          [&] { cyclic_artifacts_opt.emplace(prepared->finish()); });
      const auto &cyclic_artifacts = *cyclic_artifacts_opt;
      CHECK_THROWS_WITH_AS(
          static_cast<void>(prepared->finish()),
          "train publication requires a valid live completed prefix",
          runner::RunnerError);

      // Then: cyclic RUN skips every per-step scalar loss readback (exact
      // diagnostic_download delta vs unrolled RUN == total_steps *
      // sizeof(float)), unrolled FINISH does zero diagnostic downloads, and
      // cyclic FINISH performs the single scalar loss download.
      CHECK(unrolled_run_diag.transfers ==
            cyclic_run_diag.transfers + total_steps);
      CHECK(unrolled_run_diag.bytes ==
            cyclic_run_diag.bytes + (total_steps * sizeof(float)));
      CHECK(unrolled_finish_diag.transfers == 0U);
      CHECK(unrolled_finish_diag.bytes == 0U);
      CHECK(cyclic_finish_diag.transfers == 1U);
      CHECK(cyclic_finish_diag.bytes == sizeof(float));

      // Then: all four final-state artifacts match bit-for-bit, train_steps has
      // one final-step record bound to the exact wrapped pair (0 or 1), and the
      // report authenticates.
      REQUIRE(cyclic_artifacts.outputs.size() == 4U);
      REQUIRE(unrolled_artifacts.outputs.size() == 4U);
      for (std::size_t index = 0U; index < 4U; ++index) {
        CHECK(std::ranges::equal(cyclic_artifacts.outputs[index].bytes(),
                                 unrolled_artifacts.outputs[index].bytes()));
      }
      REQUIRE(cyclic_artifacts.train_steps.size() == 1U);
      const auto &final_step = cyclic_artifacts.train_steps.front();
      const auto &unrolled_last = unrolled_artifacts.train_steps.back();
      CHECK(text(member(final_step, "step_ordinal")) ==
            schedule.expected_ordinal);
      CHECK(text(member(member(final_step, "input_artifact_identity"),
                        "name")) == schedule.expected_input_role);
      CHECK(text(member(member(final_step, "target_artifact_identity"),
                        "name")) == schedule.expected_target_role);
      CHECK(text(member(final_step, "incoming_parameter_generation_id")) ==
            text(member(unrolled_last, "incoming_parameter_generation_id")));
      CHECK(text(member(final_step, "outgoing_parameter_generation_id")) ==
            text(member(unrolled_last, "outgoing_parameter_generation_id")));
      CHECK(std::get<json::JsonNumber>(member(final_step, "loss").storage)
                .lexeme ==
            std::get<json::JsonNumber>(member(unrolled_last, "loss").storage)
                .lexeme);

      const auto report_result = runner::completed_train_result(
          cyclic_request,
          {
              .outputs = cyclic_artifacts.outputs,
              .update_evidence =
                  kamerton::configuration::detail::clone_json_value(
                      cyclic_artifacts.update_evidence),
              .source_configuration_sha256 =
                  cyclic_artifacts.source_configuration_sha256,
              .train_steps =
                  [&] {
                    json::JsonValue::Array cloned;
                    cloned.push_back(
                        kamerton::configuration::detail::clone_json_value(
                            cyclic_artifacts.train_steps.front()));
                    return cloned;
                  }(),
          });
      CHECK(report_result.exit_code() == 0U);
      CHECK_NOTHROW(json::authenticate_report(cyclic_request, report_result));
    }
  }
}

} // namespace
