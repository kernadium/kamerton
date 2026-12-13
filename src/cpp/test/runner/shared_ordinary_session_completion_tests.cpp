#include "doctest/doctest.h"

#include <array>
#include <csignal>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <unistd.h>

#include "../protocol_json_test_support.hpp"
#include "kamerton/artifacts/publication.hpp"
#include "kamerton/contracts/protocol/content_identity.hpp"
#include "kamerton/contracts/protocol/json.hpp"
#include "kamerton/runner/ordinary_session.hpp"
#include "kamerton/runner/protocol_command.hpp"
#include "kamerton/runner/train_session_cursor.hpp"
#include "shared_ordinary_session_gated_owners.hpp"

namespace {
namespace session = kamerton::runner::ordinary_session;
namespace protocol = kamerton::contracts::protocol;
namespace json = protocol::detail;
namespace support = kamerton::test::ordinary_session_support;

struct GatedForwardOwner final
    : public kamerton::runner::PreparedForwardSequenceOwner<
          std::string, std::uint64_t, kamerton::runner::RunnerError,
          kamerton::runner::RunnerErrorCode::invalid_operation_shape> {
  GatedForwardOwner(std::uint32_t limit, support::ChildCompletionGate gate,
                    std::uint32_t gate_on_step,
                    support::GatedStepBehavior behavior)
      : PreparedForwardSequenceOwner(limit), gate_(gate),
        gate_on_step_(gate_on_step), behavior_(behavior) {}

protected:
  [[nodiscard]] std::uint64_t run_step(std::uint64_t step_index) override {
    const std::uint64_t result = (step_index + 1U) * 101U;
    if (step_index == gate_on_step_) {
      auto handle =
          std::make_unique<support::DeferredCompletionHandle<std::uint64_t>>(
              gate_, [result](char token) -> std::uint64_t {
                if (token != 'R') {
                  throw session::SessionError(3U,
                                              "simulated completion failure");
                }
                return result;
              });
      if (behavior_.detach_wait) {
        detached_.push_back(std::move(handle));
        return result;
      }
      const auto value = handle->wait_until_complete();
      if (behavior_.extra_hold) {
        static_cast<void>(gate_.wait_for_release());
      }
      return value;
    }
    return result;
  }

  [[nodiscard]] std::string
  publish_final_output(const std::uint64_t &final_output) override {
    return R"({"mode":"forward","status":"success","value":)" +
           std::to_string(final_output) + "}";
  }

private:
  support::ChildCompletionGate gate_;
  std::uint32_t gate_on_step_ = 0U;
  support::GatedStepBehavior behavior_;
  std::vector<std::unique_ptr<support::DeferredCompletionHandle<std::uint64_t>>>
      detached_;
};

[[nodiscard]] std::string
make_request_json(std::string_view verb, bool cyclic,
                  const support::SourceBindingFixture &fixture,
                  std::uint32_t limit) {
  json::JsonValue::Array inputs;
  if (verb == "train") {
    support::append_synthetic_step_pair(inputs, 0U, '1', '2');
    support::append_synthetic_step_pair(inputs, 1U, '3', '4');
    if (cyclic) {
      const std::string control_text =
          R"({"schema":"kamerton.train-sequence-control/v1","step_count":)" +
          std::to_string(limit) + "}";
      const auto raw = support::bytes_of(control_text);
      const kamerton::artifacts::ArtifactPayload control(
          protocol::OutputDeclaration(
              "train_sequence_control", "kamerton:engine_protocol:1.0",
              "application/json", "inputs/train_sequence_control"),
          std::vector<std::byte>(raw.begin(), raw.end()));
      fixture.write("inputs/train_sequence_control", control.bytes());
      inputs.push_back(protocol::artifact_reference_json(
          {control.reference().name(), control.reference().contract_id(),
           control.reference().media_type(), control.reference().path(),
           control.reference().byte_count(), control.reference().sha256()}));
    }
  }
  auto doc = json::parse_protocol_json(support::bytes_of(
      R"({"allow_substitution":false,"configuration":{},"contract_id":"kamerton:engine_protocol:1.0","expected_outputs":[],"inputs":[],"output_directory":"outputs","request_id":"shared_completion_control","requested_execution":{"accumulation_dtype":"fp32","backend_id":"none","compute_dtype":"fp32","configuration_id":"none","device_id":"none","engine_id":"none","master_dtype":"fp32","materialization_permission":"forbid","provider_id":"none","storage_dtype":"fp32","target_id":"none"},"verb":"train"})"));
  kamerton::test::mutable_field(doc, "verb").storage = std::string(verb);
  kamerton::test::mutable_field(doc, "inputs").storage = std::move(inputs);
  return support::bytes_to_string(json::canonicalize_protocol_json(doc));
}

struct SharedModeCase final {
  std::string_view label;
  std::string_view verb;
  bool cyclic;
  std::uint32_t work_limit;
  std::uint32_t run_count;
};

struct SharedRunOptions final {
  bool hold_at_gate = true;
  char release_token = 'R';
  support::GatedStepBehavior behavior{};
  std::optional<int> extra_hold_timeout_ms = std::nullopt;
};

[[nodiscard]] std::pair<support::GatedTranscriptOutcome, std::vector<std::byte>>
execute_shared_case(const SharedModeCase &mode,
                    const SharedRunOptions &options) {
  support::SourceBindingFixture fixture("kamerton-shared-completion");
  const auto ref_json =
      support::bytes_to_string(fixture.retain(fixture.carrier()));
  const auto req_json =
      make_request_json(mode.verb, mode.cyclic, fixture, mode.work_limit);
  const std::string open_json =
      R"({"kind":"open","request":)" + req_json +
      R"(,"sequence":0,"session_id":"0123456789abcdef0123456789abcdef","session_work_limit":)" +
      std::to_string(mode.work_limit) + "}";
  auto outcome = support::run_gated_session_transcript(
      {
          .root = fixture.root(),
          .source_ref_json = ref_json,
          .open_json = open_json,
          .run_work_count = mode.run_count,
          .release_token = options.release_token,
          .hold_at_gate = options.hold_at_gate,
          .hold_ms = 80,
          .extra_hold_timeout_ms = options.extra_hold_timeout_ms,
      },
      [&](support::ChildCompletionGate gate) {
        using SharedTrain = kamerton::runner::PreparedTrainOwner<std::string>;
        session::SessionPreparedWork<GatedForwardOwner, SharedTrain> work;
        const std::array<std::string_view, 4U> args{
            mode.verb, "--session", "--report", "outputs/report.json"};
        return session::run_session_process(
            args,
            session::SessionProcessCallbacks{
                .source = fixture.compiled(),
                .prepare =
                    [&](const protocol::RunnerRequest &request,
                        const kamerton::artifacts::PublicationPlan &,
                        const std::filesystem::path &,
                        kamerton::runner::TrainSchedule schedule) {
                      if (request.verb() == "forward") {
                        work.forward = std::make_unique<GatedForwardOwner>(
                            mode.work_limit, gate, mode.run_count - 1U,
                            options.behavior);
                      } else {
                        auto thrower = [](const std::string &msg) {
                          throw session::SessionError(3U, msg);
                        };
                        auto builder = [](bool cyclic, std::uint64_t updates) {
                          return R"({"mode":")" +
                                 std::string(cyclic ? "cyclic_train"
                                                    : "fixed_train") +
                                 R"(","status":"success","updates":)" +
                                 std::to_string(updates) + "}";
                        };
                        work.train =
                            std::make_unique<support::GatedTrainOwnerAdapter<
                                std::string, decltype(thrower),
                                decltype(builder)>>(
                                support::GatedTrainOwnerConfig{
                                    .schedule = schedule,
                                    .fixed_steps = mode.work_limit,
                                    .gate_on_count = mode.run_count,
                                    .gate = gate,
                                    .behavior = options.behavior,
                                },
                                thrower, builder);
                      }
                      return work.work_limit();
                    },
                .run = [&](const protocol::RunnerRequest &,
                           const kamerton::artifacts::PublicationPlan &,
                           std::uint32_t count) { return work.run(count); },
                .finish =
                    [&](const protocol::RunnerRequest &,
                        const kamerton::artifacts::PublicationPlan &) {
                      work.finish([&](const std::string &report) {
                        fixture.write("outputs/report.json",
                                      support::bytes_of(report));
                      });
                    },
                .publish_control_failure =
                    [&](const protocol::RunnerRequest &,
                        const kamerton::artifacts::PublicationPlan &,
                        std::uint8_t exit_code, std::string_view reason_code,
                        std::string_view message) {
                      fixture.write(
                          "outputs/report.json",
                          support::bytes_of(
                              R"({"exit_code":)" + std::to_string(exit_code) +
                              R"(,"message":")" + std::string(message) +
                              R"(","reason_code":")" +
                              std::string(reason_code) +
                              R"(","status":"failed"})"));
                    },
            });
      });
  const auto report =
      support::read_binary_file(fixture.root() / "outputs/report.json");
  return {std::move(outcome), report};
}

} // namespace

TEST_CASE("Should reject signal-terminated and mismatched children when "
          "decoding session wait status") {
  // Given: forked children exiting normally or terminating by POSIX signals.
  auto fork_and_run = [](auto action) -> pid_t {
    REQUIRE(std::fflush(stdout) == 0);
    REQUIRE(std::fflush(stderr) == 0);
    const pid_t child = ::fork();
    REQUIRE(child >= 0);
    if (child == 0) {
      action();
      ::_exit(99);
    }
    return child;
  };
  // When: wait statuses are decoded for normal exits, signal deaths, and bad
  // PIDs.
  const int zero_exit =
      support::reap_child_exit_code(fork_and_run([] { ::_exit(0); }));
  const int usage_exit =
      support::reap_child_exit_code(fork_and_run([] { ::_exit(2); }));

  // Then: normal exits decode cleanly while signals and PID mismatches throw.
  CHECK(zero_exit == 0);
  CHECK(usage_exit == 2);

  const std::string alarm_expected =
      "terminated by signal " + std::to_string(SIGALRM);
  CHECK_THROWS_WITH_AS(
      static_cast<void>(support::reap_child_exit_code(
          fork_and_run([] { static_cast<void>(::raise(SIGALRM)); }))),
      doctest::Contains(alarm_expected.c_str()), std::runtime_error);
  const std::string kill_expected =
      "terminated by signal " + std::to_string(SIGKILL);
  CHECK_THROWS_WITH_AS(
      static_cast<void>(support::reap_child_exit_code(
          fork_and_run([] { static_cast<void>(::raise(SIGKILL)); }))),
      doctest::Contains(kill_expected.c_str()), std::runtime_error);

  CHECK_THROWS_WITH_AS(
      static_cast<void>(support::decode_child_wait_status(0, 0, 0)),
      doctest::Contains("waitpid mismatch"), std::runtime_error);
  CHECK_THROWS_WITH_AS(
      static_cast<void>(support::decode_child_wait_status(-1, -1, 0)),
      doctest::Contains("waitpid mismatch"), std::runtime_error);
  CHECK_THROWS_WITH_AS(
      static_cast<void>(support::decode_child_wait_status(100, -1, 0)),
      doctest::Contains("waitpid mismatch"), std::runtime_error);
  CHECK_THROWS_WITH_AS(
      static_cast<void>(support::decode_child_wait_status(100, 101, 0)),
      doctest::Contains("waitpid mismatch"), std::runtime_error);
}

TEST_CASE("Should withhold RUN ACK and reject detached waits or extra holds "
          "when shared session pipes run") {
  // Given: forward prefix, fixed-horizon train, and cyclic train sessions over
  // real OS pipes with an asynchronous completion barrier.
  const std::array cases{
      SharedModeCase{"forward_prefix", "forward", false, 3U, 1U},
      SharedModeCase{"fixed_train", "train", false, 2U, 2U},
      SharedModeCase{"cyclic_train_prefix", "train", true, 5U, 2U},
  };
  for (const auto &entry : cases) {
    CAPTURE(entry.label);
    // When: each mode runs gated, unheld, failed-while-held, and with a
    // detached completion wait mutation.
    const auto [gated, gated_report] = execute_shared_case(
        entry, {.hold_at_gate = true, .release_token = 'R'});
    const auto [unheld, unheld_report] = execute_shared_case(
        entry, {.hold_at_gate = false, .release_token = 'R'});
    const auto [failed, failed_report] = execute_shared_case(
        entry, {.hold_at_gate = true, .release_token = 'F'});
    const auto [detached, detached_report] =
        execute_shared_case(entry, {.hold_at_gate = true,
                                    .release_token = 'R',
                                    .behavior = {.detach_wait = true}});

    // Then: RUN ACK waits for release with exact report parity, detached waits
    // fail with premature ACK, and completion failures emit no ACK.
    CHECK_NOTHROW(
        support::verify_delayed_completion_control(gated, entry.run_count));
    CHECK(unheld.exit_code == 0);
    CHECK(gated_report == unheld_report);

    CHECK(detached.ack_premature);
    CHECK_THROWS_WITH_AS(
        support::verify_delayed_completion_control(detached, entry.run_count),
        doctest::Contains("premature RUN ACK"), std::runtime_error);
    CHECK(detached_report == unheld_report);

    CHECK_FALSE(failed.ack_premature);
    CHECK(failed.trailing_stdout.empty());
    CHECK(failed.exit_code == 3);
    CHECK(
        support::bytes_to_string(failed_report).contains("completion failure"));
  }

  // Extra-hold negative control: an unexpected second hold fails cleanly within
  // the bounded frame-read deadline instead of deadlocking the verifier.
  CHECK_THROWS_WITH_AS(static_cast<void>(execute_shared_case(
                           cases[1U], {.hold_at_gate = true,
                                       .release_token = 'R',
                                       .behavior = {.extra_hold = true},
                                       .extra_hold_timeout_ms = 150})),
                       doctest::Contains("[completed] timed out waiting for "
                                         "session protocol frame from child"),
                       std::runtime_error);
}
