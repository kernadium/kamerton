#include "doctest/doctest.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "../current_configuration_test_support.hpp"
#include "kamerton/configuration/configuration.hpp"
#include "kamerton/contracts/protocol/json.hpp"
#include "kamerton/contracts/protocol/request.hpp"
#include "kamerton/runner/runner_error.hpp"
#include "kamerton/runner/train_session_cursor.hpp"

namespace {
namespace json = kamerton::contracts::protocol::detail;
namespace protocol = kamerton::contracts::protocol;

[[nodiscard]] std::span<const std::byte>
as_bytes(std::string_view text) noexcept {
  return std::as_bytes(std::span(text));
}

[[nodiscard]] protocol::ArtifactReference
tensor_step_ref(std::string name, std::string path, std::string byte_count,
                char digest_char) {
  return {std::move(name),
          "kamerton:tensorpack:1.0",
          "application/vnd.kamerton.tensorpack.v1",
          std::move(path),
          std::move(byte_count),
          std::string(64U, digest_char)};
}

[[nodiscard]] std::vector<protocol::ArtifactReference> cyclic_cursor_inputs() {
  return {
      {"train_sequence_control",
       std::string(protocol::engine_protocol_contract_id), "application/json",
       "inputs/train_sequence_control", "64", std::string(64U, '1')},
      tensor_step_ref("step_00000000_input", "inputs/step_0_in", "16", '2'),
      tensor_step_ref("step_00000000_target", "inputs/step_0_tgt", "16", '3'),
      tensor_step_ref("step_00000001_input", "inputs/step_1_in", "16", '4'),
      tensor_step_ref("step_00000001_target", "inputs/step_1_tgt", "16", '5'),
  };
}

} // namespace

TEST_CASE("Should track modulo-K step selection headroom and final-step "
          "metadata when shared cyclic train cursor advances") {
  // Given: a K=2, L=5 cursor starting at update_count 10 and an overflowing
  // initial update_count configuration.
  CHECK_THROWS_WITH_AS(static_cast<void>(kamerton::runner::TrainSessionCursor({
                           .pair_count = 2U,
                           .step_limit = 5U,
                           .initial_update_count =
                               std::numeric_limits<std::uint64_t>::max() - 4U,
                       })),
                       "train step limit overflows UINT64 update count",
                       kamerton::runner::RunnerError);
  kamerton::runner::TrainSessionCursor cursor(
      {.pair_count = 2U, .step_limit = 5U, .initial_update_count = 10U});
  // When: the cursor checks finishability before work, guards RUN bounds, and
  // records four wrapped steps ending on non-zero pair 1.
  CHECK_THROWS_WITH_AS(
      cursor.require_finishable(),
      "train publication requires a valid live completed prefix",
      kamerton::runner::RunnerError);
  CHECK_THROWS_WITH_AS(cursor.require_run_count(0U),
                       "train requires a live nonempty remaining prefix",
                       kamerton::runner::RunnerError);
  CHECK_THROWS_WITH_AS(cursor.require_run_count(6U),
                       "train requires a live nonempty remaining prefix",
                       kamerton::runner::RunnerError);
  const std::array<std::size_t, 4U> expected_pairs{0U, 1U, 0U, 1U};
  for (std::size_t step = 0U; step < expected_pairs.size(); ++step) {
    CHECK(cursor.next_pair_index() == expected_pairs[step]);
    const auto incoming = "gen_" + std::to_string(step);
    const auto outgoing = "gen_" + std::to_string(step + 1U);
    cursor.record_completed_step({.pair_index = expected_pairs[step],
                                  .incoming_generation = incoming,
                                  .outgoing_generation = outgoing});
  }
  // Then: completed, remaining, final pair 1, and O(1) last-step generations
  // match the wrapped trajectory, and out-of-order steps throw logic_error.
  CHECK(cursor.completed() == 4U);
  CHECK(cursor.remaining() == 1U);
  CHECK_NOTHROW(cursor.require_finishable());
  CHECK(cursor.final_pair_index() == 1U);
  CHECK(kamerton::runner::TrainSessionCursor::final_pair_index_for(
            {.completed = 4U, .pair_count = 2U}) == 1U);
  const auto refs = cyclic_cursor_inputs();
  struct WrappedStep final {
    std::string_view ordinal;
    std::string_view input_role;
    std::string_view target_role;
  };
  const std::array<WrappedStep, 2U> wrapped_steps{{
      {"00000000", "step_00000000_input", "step_00000000_target"},
      {"00000001", "step_00000001_input", "step_00000001_target"},
  }};
  const auto wrapped_record = cursor.make_final_step_record(
      0.25F,
      [&](std::size_t index) -> const WrappedStep & {
        return wrapped_steps[index];
      },
      [&](std::string_view role) -> const protocol::ArtifactReference & {
        const auto found =
            std::ranges::find(refs, role, &protocol::ArtifactReference::name);
        REQUIRE(found != refs.end());
        return *found;
      });
  const auto &wrapped_obj = json::require_object(wrapped_record, "wrapped");
  CHECK(json::require_string(
            json::required(wrapped_obj, "step_ordinal", "wrapped"),
            "ordinal") == "00000001");
  CHECK(json::require_string(json::required(wrapped_obj,
                                            "incoming_parameter_generation_id",
                                            "wrapped"),
                             "in") == "gen_3");
  CHECK(json::require_string(json::required(wrapped_obj,
                                            "outgoing_parameter_generation_id",
                                            "wrapped"),
                             "out") == "gen_4");
  CHECK_THROWS_WITH_AS(cursor.require_run_count(2U),
                       "train requires a live nonempty remaining prefix",
                       kamerton::runner::RunnerError);
  CHECK_THROWS_AS(
      cursor.record_completed_step({.pair_index = 1U,
                                    .incoming_generation = "gen_4",
                                    .outgoing_generation = "gen_5"}),
      std::logic_error);
  CHECK_NOTHROW(cursor.verify_final_update_count(14U));
  CHECK_THROWS_WITH_AS(cursor.verify_final_update_count(13U),
                       "train update count must advance once per step",
                       std::logic_error);
  CHECK_NOTHROW(cursor.require_run_count(1U));
  CHECK_NOTHROW(cursor.require_finishable());
  cursor.retire();
  CHECK_THROWS_WITH_AS(cursor.require_run_count(1U),
                       "train requires a live nonempty remaining prefix",
                       kamerton::runner::RunnerError);
  CHECK_THROWS_WITH_AS(
      cursor.require_finishable(),
      "train publication requires a valid live completed prefix",
      kamerton::runner::RunnerError);

  // Fixed-horizon session cursor: enforces UINT64 headroom and complete prefix.
  CHECK_THROWS_WITH_AS(
      static_cast<void>(kamerton::runner::TrainSessionCursor::for_schedule(
          kamerton::runner::TrainSchedule::fixed_session(),
          {
              .fixed_step_count = 3U,
              .initial_update_count =
                  std::numeric_limits<std::uint64_t>::max() - 2U,
          })),
      "train step limit overflows UINT64 update count",
      kamerton::runner::RunnerError);
  auto fixed = kamerton::runner::TrainSessionCursor::for_schedule(
      kamerton::runner::TrainSchedule::fixed_session(),
      {.fixed_step_count = 2U, .initial_update_count = 5U});
  CHECK_FALSE(fixed.is_cyclic());
  CHECK_THROWS_WITH_AS(fixed.require_finishable(),
                       "train publication requires its complete live prefix",
                       kamerton::runner::RunnerError);
  fixed.advance_fixed_steps(1U);
  CHECK_THROWS_WITH_AS(fixed.require_finishable(),
                       "train publication requires its complete live prefix",
                       kamerton::runner::RunnerError);
  fixed.advance_fixed_steps(1U);
  CHECK_NOTHROW(fixed.require_finishable());
  fixed.mark_finished();
  CHECK_THROWS_WITH_AS(fixed.require_finishable(),
                       "train publication requires its complete live prefix",
                       kamerton::runner::RunnerError);
}

TEST_CASE("Should admit shared cyclic schedule, step record, and pre-load "
          "byte-sum bound when shared runner helpers execute") {
  // Given: a K=2 cyclic train request, matching control bytes, and an admitted
  // training configuration.
  CHECK_THROWS_WITH_AS(kamerton::runner::require_train_sequence_control_session(
                           kamerton::runner::TrainInvocationMode::one_shot),
                       "train_sequence_control is permitted only in ordinary "
                       "train sessions",
                       kamerton::runner::RunnerError);
  CHECK_NOTHROW(kamerton::runner::require_train_sequence_control_session(
      kamerton::runner::TrainInvocationMode::session));
  CHECK_FALSE(kamerton::runner::TrainSchedule::one_shot().is_session());
  CHECK(kamerton::runner::TrainSchedule::fixed_session().is_session());
  CHECK_FALSE(kamerton::runner::TrainSchedule::fixed_session().is_cyclic());
  const auto model =
      kamerton::configuration::ModelConfiguration(2, 2, 2, 1, 2, true, 1.0e-6);
  const auto admitted_cfg =
      kamerton::configuration::test_support::graph_configuration(
          model, 1, kamerton::configuration::LossIdentity::mean_squared_error,
          kamerton::configuration::NumericDataType::fp32);
  const auto inputs = cyclic_cursor_inputs();
  const auto make_request = [](std::span<const protocol::ArtifactReference>
                                   refs) {
    std::string inputs_json = "[";
    for (std::size_t idx = 0U; idx < refs.size(); ++idx) {
      const auto &ref = refs[idx];
      if (idx > 0U) {
        inputs_json += ",";
      }
      inputs_json += "{\"byte_count\":\"" + ref.byte_count() +
                     "\",\"contract_id\":\"" + ref.contract_id() +
                     "\",\"media_type\":\"" + ref.media_type() +
                     "\",\"name\":\"" + ref.name() + "\",\"path\":\"" +
                     ref.path() + "\",\"sha256\":\"" + ref.sha256() + "\"}";
    }
    inputs_json += "]";
    const std::string request_json =
        R"({"allow_substitution":false,"configuration":{},"contract_id":"kamerton:engine_protocol:1.0","expected_outputs":[],"inputs":)" +
        inputs_json +
        R"(,"output_directory":"outputs","request_id":"shared_cyclic_helpers","requested_execution":{"accumulation_dtype":"fp32","backend_id":"none","compute_dtype":"fp32","configuration_id":"none","device_id":"none","engine_id":"none","master_dtype":"fp32","materialization_permission":"forbid","provider_id":"none","storage_dtype":"fp32","target_id":"none"},"verb":"train"})";
    return protocol::parse_request(as_bytes(request_json));
  };
  const auto request = make_request(inputs);
  constexpr std::string_view control =
      R"({"schema":"kamerton.train-sequence-control/v1","step_count":5})";
  struct BytesView final {
    std::span<const std::byte> data;
    [[nodiscard]] std::span<const std::byte> bytes() const noexcept {
      return data;
    }
  };
  // When: the shared schedule, byte-sum bound, and final step-record helpers
  // run on the request.
  const auto schedule = kamerton::runner::admit_cyclic_train_schedule(
      request, [&](const protocol::ArtifactReference &) {
        return BytesView{as_bytes(control)};
      });
  // Grammar-first guarantee: repeated pairs must refuse before load_control.
  auto repeated_inputs = inputs;
  repeated_inputs[3U] =
      tensor_step_ref("step_00000001_input", "inputs/step_1_in", "16", '2');
  repeated_inputs[4U] =
      tensor_step_ref("step_00000001_target", "inputs/step_1_tgt", "16", '3');
  bool loaded_on_bad_grammar = false;
  CHECK_THROWS_WITH_AS(
      static_cast<void>(kamerton::runner::admit_cyclic_train_schedule(
          make_request(repeated_inputs),
          [&](const protocol::ArtifactReference &) {
            loaded_on_bad_grammar = true;
            return BytesView{as_bytes(control)};
          })),
      "train sequence requires distinct (input, target) pair identities",
      kamerton::runner::RunnerError);
  CHECK_FALSE(loaded_on_bad_grammar);
  const auto byte_sum = kamerton::runner::cyclic_train_input_byte_sum(
      request, admitted_cfg,
      {.pair_count = schedule.pair_count(), .base_host_bytes = 128U});
  auto cursor = kamerton::runner::TrainSessionCursor::for_schedule(
      kamerton::runner::TrainSchedule::cyclic_session(schedule),
      {.fixed_step_count = 2U, .initial_update_count = 3U});
  const std::string g0(64U, 'a');
  const std::string g1(64U, 'b');
  cursor.require_run_count(1U);
  cursor.record_completed_step(
      {.pair_index = 0U, .incoming_generation = g0, .outgoing_generation = g1});
  struct TestStep final {
    std::string_view ordinal;
    std::string_view input_role;
    std::string_view target_role;
  };
  const TestStep step0{
      .ordinal = "00000000",
      .input_role = "step_00000000_input",
      .target_role = "step_00000000_target",
  };
  const auto record = cursor.make_final_step_record(
      0.5F, [&](std::size_t) -> const TestStep & { return step0; },
      [&](std::string_view role) -> const protocol::ArtifactReference & {
        const auto found = std::ranges::find(
            request.inputs(), role, &protocol::ArtifactReference::name);
        REQUIRE(found != request.inputs().end());
        return *found;
      });
  // Then: schedule bounds, exact/tight byte bounds, overflowing byte_count, and
  // final step record agree with PROTOCOL-001.
  CHECK(schedule.pair_count() == 2U);
  CHECK(schedule.step_limit() == 5U);
  CHECK(byte_sum == 128U + 64U + 32U);
  CHECK_NOTHROW(kamerton::runner::require_cyclic_train_byte_bound(
      request, admitted_cfg,
      {.pair_count = schedule.pair_count(), .base_host_bytes = 128U},
      byte_sum));
  CHECK_THROWS_WITH_AS(
      kamerton::runner::require_cyclic_train_byte_bound(
          request, admitted_cfg,
          {.pair_count = schedule.pair_count(), .base_host_bytes = 128U},
          byte_sum - 1U),
      "ordinary cyclic train input pairs exceed the host resource bound",
      kamerton::runner::RunnerError);
  auto overflow_inputs = inputs;
  overflow_inputs[1U] =
      tensor_step_ref("step_00000000_input", "inputs/step_0_in",
                      "99999999999999999999999999", '2');
  CHECK_THROWS_WITH_AS(
      kamerton::runner::require_cyclic_train_byte_bound(
          make_request(overflow_inputs), admitted_cfg,
          {.pair_count = schedule.pair_count(), .base_host_bytes = 128U},
          std::numeric_limits<std::uint64_t>::max()),
      "ordinary cyclic train input pairs exceed the host resource bound",
      kamerton::runner::RunnerError);
  const auto &rec_obj = json::require_object(record, "record");
  CHECK(json::require_string(json::required(rec_obj, "step_ordinal", "record"),
                             "ordinal") == "00000000");
  CHECK(
      json::require_string(
          json::required(rec_obj, "outgoing_parameter_generation_id", "record"),
          "out") == g1);
}

TEST_CASE("Should refuse mismatched final update count and retire owner when "
          "PreparedTrainOwner finishes") {
  // Given: a minimal PreparedTrainOwner whose publish hook returns a chosen
  // final_update_count for cyclic and fixed schedules.
  class StubPreparedTrainOwner final
      : public kamerton::runner::PreparedTrainOwner<int> {
  public:
    StubPreparedTrainOwner(kamerton::runner::TrainSessionCursor cursor,
                           std::uint64_t reported_update_count)
        : cursor_(std::move(cursor)),
          reported_update_count_(reported_update_count) {}

  protected:
    [[nodiscard]] kamerton::runner::TrainSessionCursor &
    cursor() noexcept override {
      return cursor_;
    }

    [[nodiscard]] const kamerton::runner::TrainSessionCursor &
    cursor() const noexcept override {
      return cursor_;
    }

    void run_fixed_steps(kamerton::runner::FixedStepRange) override {}

    void run_cyclic_steps(std::uint32_t count) override {
      for (std::uint32_t step = 0U; step < count; ++step) {
        cursor_.record_completed_step({
            .pair_index = cursor_.next_pair_index(),
            .incoming_generation = "gen_in",
            .outgoing_generation = "gen_out",
        });
      }
    }

    [[nodiscard]] FinishedTrainResult finish_and_publish() override {
      return {
          .result = 42,
          .final_update_count = reported_update_count_,
      };
    }

  private:
    kamerton::runner::TrainSessionCursor cursor_;
    std::uint64_t reported_update_count_ = 0U;
  };

  StubPreparedTrainOwner cyclic_mismatch(
      kamerton::runner::TrainSessionCursor(
          {.pair_count = 2U, .step_limit = 3U, .initial_update_count = 10U}),
      10U);
  StubPreparedTrainOwner fixed_mismatch(
      kamerton::runner::TrainSessionCursor::for_schedule(
          kamerton::runner::TrainSchedule::fixed_session(),
          {.fixed_step_count = 2U, .initial_update_count = 7U}),
      8U);
  StubPreparedTrainOwner fixed_match(
      kamerton::runner::TrainSessionCursor::for_schedule(
          kamerton::runner::TrainSchedule::fixed_session(),
          {.fixed_step_count = 2U, .initial_update_count = 7U}),
      9U);

  // When: cyclic and fixed owners finish with a mismatched update count, while
  // the matching fixed owner finishes normally.
  CHECK(cyclic_mismatch.work_limit() == 3U);
  CHECK(cyclic_mismatch.run(1U) == 1U);
  CHECK(fixed_mismatch.run(2U) == 2U);

  // Then: finish() throws logic_error and retires both mismatched owners, while
  // the matching owner publishes once and refuses duplicate finish().
  CHECK_THROWS_WITH_AS(static_cast<void>(cyclic_mismatch.finish()),
                       "train update count must advance once per step",
                       std::logic_error);
  CHECK_THROWS_WITH_AS(static_cast<void>(cyclic_mismatch.run(1U)),
                       "train requires a live nonempty remaining prefix",
                       kamerton::runner::RunnerError);
  CHECK_THROWS_WITH_AS(
      static_cast<void>(cyclic_mismatch.finish()),
      "train publication requires a valid live completed prefix",
      kamerton::runner::RunnerError);

  CHECK_THROWS_WITH_AS(static_cast<void>(fixed_mismatch.finish()),
                       "train update count must advance once per step",
                       std::logic_error);
  CHECK_THROWS_WITH_AS(static_cast<void>(fixed_mismatch.finish()),
                       "train publication requires its complete live prefix",
                       kamerton::runner::RunnerError);

  CHECK(fixed_match.finish_all() == 42);
  CHECK_THROWS_WITH_AS(static_cast<void>(fixed_match.finish()),
                       "train publication requires its complete live prefix",
                       kamerton::runner::RunnerError);
}
