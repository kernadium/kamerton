#pragma once

#include "doctest/doctest.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "kamerton/artifacts/publication.hpp"
#include "kamerton/contracts/protocol/request.hpp"
#include "kamerton/runner/ordinary_session.hpp"
#include "kamerton/runner/train_session_cursor.hpp"
#include "shared_ordinary_session_barrier_support.hpp"

namespace kamerton::test::ordinary_session_support {

struct GatedStepBehavior final {
  bool detach_wait = false;
  bool extra_hold = false;
};

struct GatedTrainOwnerConfig final {
  kamerton::runner::TrainSchedule schedule;
  std::uint32_t fixed_steps = 0U;
  std::uint32_t gate_on_count = 0U;
  ChildCompletionGate gate{-1, -1};
  GatedStepBehavior behavior{};
  std::string_view fixed_failure_message = "simulated fixed completion failure";
  std::string_view cyclic_failure_message =
      "simulated cyclic completion failure";
};

/** Reusable gated PreparedTrainOwner shared by family-level and engine-level
 * delayed-completion session controls (synchronized wait, detached-wait
 * mutation, failure-while-held, and extra-hold timeout). */
template <typename Result, typename ThrowFailure, typename BuildResult>
class GatedTrainOwnerAdapter final
    : public kamerton::runner::PreparedTrainOwner<Result> {
public:
  using FinishedTrainResult = typename kamerton::runner::PreparedTrainOwner<
      Result>::FinishedTrainResult;

  GatedTrainOwnerAdapter(GatedTrainOwnerConfig config,
                         ThrowFailure throw_failure, BuildResult build_result)
      : cursor_(kamerton::runner::TrainSessionCursor::for_schedule(
            config.schedule, {.fixed_step_count = config.fixed_steps,
                              .initial_update_count = 0U})),
        gate_(config.gate), gate_on_count_(config.gate_on_count),
        behavior_(config.behavior),
        fixed_failure_(config.fixed_failure_message),
        cyclic_failure_(config.cyclic_failure_message),
        throw_failure_(std::move(throw_failure)),
        build_result_(std::move(build_result)) {}

protected:
  [[nodiscard]] kamerton::runner::TrainSessionCursor &
  cursor() noexcept override {
    return cursor_;
  }
  [[nodiscard]] const kamerton::runner::TrainSessionCursor &
  cursor() const noexcept override {
    return cursor_;
  }

  void complete_step_barrier(std::string_view failure_message) {
    auto handle = std::make_unique<DeferredCompletionHandle<int>>(
        gate_, [this, msg = std::string(failure_message)](char token) -> int {
          if (token != 'R') {
            throw_failure_(msg);
          }
          return 0;
        });
    if (behavior_.detach_wait) {
      detached_.push_back(std::move(handle));
      return;
    }
    static_cast<void>(handle->wait_until_complete());
    if (behavior_.extra_hold) {
      static_cast<void>(gate_.wait_for_release());
    }
  }

  void run_fixed_steps(kamerton::runner::FixedStepRange range) override {
    for (std::uint32_t i = 0U; i < range.count; ++i) {
      if (range.offset + i + 1U == gate_on_count_) {
        complete_step_barrier(fixed_failure_);
      }
      ++updates_;
    }
  }

  void run_cyclic_steps(std::uint32_t count) override {
    for (std::uint32_t i = 0U; i < count; ++i) {
      const auto pair = cursor_.next_pair_index();
      if (cursor_.completed() + 1U == gate_on_count_) {
        complete_step_barrier(cyclic_failure_);
      }
      ++updates_;
      cursor_.record_completed_step({
          .pair_index = pair,
          .incoming_generation = std::string(64U, 'a'),
          .outgoing_generation = std::string(64U, 'b'),
      });
    }
  }

  [[nodiscard]] FinishedTrainResult finish_and_publish() override {
    return {
        .result = build_result_(cursor_.is_cyclic(), updates_),
        .final_update_count = updates_,
    };
  }

private:
  kamerton::runner::TrainSessionCursor cursor_;
  ChildCompletionGate gate_;
  std::uint32_t gate_on_count_ = 0U;
  GatedStepBehavior behavior_;
  std::string_view fixed_failure_;
  std::string_view cyclic_failure_;
  ThrowFailure throw_failure_;
  BuildResult build_result_;
  std::uint64_t updates_ = 0U;
  std::vector<std::unique_ptr<DeferredCompletionHandle<int>>> detached_;
};

struct GuardedSessionOptions final {
  std::string_view verb;
  session::CompiledSource source;
  session::SessionProcessMessages messages{};
  std::string_view failure_message = "ordinary engine operation failed";
};

template <auto PublishResult, auto FailureResult>
inline void publish_control_failure_report(
    const protocol::RunnerRequest &request,
    const artifacts::PublicationPlan &plan, std::uint8_t exit_code,
    std::string_view reason_code, std::string_view message) {
  auto failure =
      FailureResult(request, {
                                 .exit_code = exit_code,
                                 .reason_code = std::string(reason_code),
                                 .message = std::string(message),
                                 .reached_route = std::nullopt,
                             });
  PublishResult(plan, failure);
}

/** Drive session::run_session_process with an engine's real
 * guard_session_operation + SessionPreparedWork + failure publisher callbacks.
 */
template <auto GuardRequest, auto PublishResult, auto FailureResult,
          typename ForwardOwner, typename TrainOwner, typename PrepareFn,
          typename FinishFn>
[[nodiscard]] inline int run_guarded_session_process(
    const GuardedSessionOptions &options,
    session::SessionPreparedWork<ForwardOwner, TrainOwner> &work,
    PrepareFn &&prepare_fn, FinishFn &&finish_fn) {
  const std::array<std::string_view, 4U> args{
      options.verb, "--session", "--report", "outputs/report.json"};
  return session::run_session_process(
      args,
      session::SessionProcessCallbacks{
          .source = options.source,
          .messages = options.messages,
          .prepare =
              [&](const protocol::RunnerRequest &request,
                  const artifacts::PublicationPlan &plan,
                  const std::filesystem::path &,
                  kamerton::runner::TrainSchedule schedule) {
                session::guard_session_operation<GuardRequest, PublishResult>(
                    request, plan, options.failure_message,
                    [&] { prepare_fn(request, schedule); });
                return work.work_limit();
              },
          .run =
              [&](const protocol::RunnerRequest &request,
                  const artifacts::PublicationPlan &plan, std::uint32_t count) {
                std::uint64_t completed = 0U;
                session::guard_session_operation<GuardRequest, PublishResult>(
                    request, plan, options.failure_message,
                    [&] { completed = work.run(count); });
                return completed;
              },
          .finish =
              [&](const protocol::RunnerRequest &request,
                  const artifacts::PublicationPlan &plan) {
                session::guard_session_operation<GuardRequest, PublishResult>(
                    request, plan, options.failure_message,
                    [&] { finish_fn(request, plan); });
              },
          .publish_control_failure =
              publish_control_failure_report<PublishResult, FailureResult>,
      });
}

struct GatedSessionMode final {
  std::string_view label;
  std::string_view verb;
  bool cyclic = false;
  std::uint32_t limit = 1U;
  std::uint32_t run_count = 1U;
  std::string_view failure_reason;
};

struct GatedSessionControlOptions final {
  bool hold_at_gate = true;
  char release_token = 'R';
  bool detach_wait = false;
};

struct GatedSessionArtifactSnapshot final {
  GatedTranscriptOutcome outcome;
  std::vector<std::byte> report_bytes;
  std::vector<std::vector<std::byte>> output_bytes;
};

template <typename ChildEntry>
[[nodiscard]] inline GatedSessionArtifactSnapshot run_gated_session_snapshot(
    SourceBindingFixture &binding, std::string_view request_json,
    const GatedSessionMode &mode, const GatedSessionControlOptions &options,
    std::span<const std::string> output_paths, ChildEntry &&child_entry) {
  const auto &root = binding.root();
  const auto source_ref_json =
      bytes_to_string(binding.retain(binding.carrier()));
  const std::string open_json =
      R"({"kind":"open","request":)" + std::string(request_json) +
      R"(,"sequence":0,"session_id":"0123456789abcdef0123456789abcdef","session_work_limit":)" +
      std::to_string(mode.limit) + "}";
  auto outcome = run_gated_session_transcript(
      {
          .root = root,
          .source_ref_json = source_ref_json,
          .open_json = open_json,
          .run_work_count = mode.run_count,
          .release_token = options.release_token,
          .hold_at_gate = options.hold_at_gate,
          .hold_ms = 80,
      },
      std::forward<ChildEntry>(child_entry));
  GatedSessionArtifactSnapshot snapshot{
      .outcome = std::move(outcome),
      .report_bytes = read_binary_file(root / "outputs/report.json"),
      .output_bytes = {},
  };
  if (options.release_token == 'R') {
    snapshot.output_bytes.reserve(output_paths.size());
    for (const auto &rel : output_paths) {
      snapshot.output_bytes.push_back(read_binary_file(root / rel));
    }
  }
  return snapshot;
}

/** Execute the four-scenario delayed-completion control matrix (held, unheld
 * parity, failure-while-held, and detached-wait premature-ACK mutation). */
template <typename RunCase>
inline void
verify_gated_session_control_matrix(std::uint32_t expected_work,
                                    std::string_view expected_failure_reason,
                                    RunCase &&run_case) {
  const auto gated = run_case(
      GatedSessionControlOptions{.hold_at_gate = true, .release_token = 'R'});
  const auto unheld = run_case(
      GatedSessionControlOptions{.hold_at_gate = false, .release_token = 'R'});
  const auto failed = run_case(
      GatedSessionControlOptions{.hold_at_gate = true, .release_token = 'F'});
  const auto detached = run_case(GatedSessionControlOptions{
      .hold_at_gate = true, .release_token = 'R', .detach_wait = true});

  CHECK_NOTHROW(
      verify_delayed_completion_control(gated.outcome, expected_work));
  CHECK(unheld.outcome.exit_code == 0);
  CHECK(gated.report_bytes == unheld.report_bytes);
  CHECK(gated.output_bytes == unheld.output_bytes);

  CHECK(detached.outcome.ack_premature);
  CHECK_THROWS_WITH_AS(
      verify_delayed_completion_control(detached.outcome, expected_work),
      doctest::Contains("premature RUN ACK"), std::runtime_error);

  CHECK_FALSE(failed.outcome.ack_premature);
  CHECK(failed.outcome.trailing_stdout.empty());
  CHECK(failed.outcome.exit_code == 3);
  CHECK(bytes_to_string(failed.report_bytes).contains(expected_failure_reason));
}

/** Shared OS-pipe completion-hook state installed beneath shipping HIP stream
 * synchronization and Kokkos execution-space fence primitives in real-adapter
 * device session controls. Calls direct_wait before detaching or throwing so
 * asynchronous device DMA never touches released stack buffers. */
class GatedHookState final {
public:
  using Handle = DeferredCompletionHandle<char>;

  GatedHookState(ChildCompletionGate gate, std::uint64_t target_hit,
                 bool detach_wait) noexcept
      : gate_(gate), target_hit_(target_hit), detach_wait_(detach_wait) {}

  ~GatedHookState() = default;
  GatedHookState(const GatedHookState &) = delete;
  GatedHookState &operator=(const GatedHookState &) = delete;
  GatedHookState(GatedHookState &&) = delete;
  GatedHookState &operator=(GatedHookState &&) = delete;

  template <typename DirectWait, typename ThrowFailure>
  void on_matching_wait(DirectWait &&direct_wait,
                        ThrowFailure &&throw_failure) {
    ++hits_;
    if (hits_ != target_hit_) {
      std::forward<DirectWait>(direct_wait)();
      return;
    }
    if (detach_wait_) {
      std::forward<DirectWait>(direct_wait)();
      detached_.push_back(std::make_unique<Handle>(
          gate_, [](char token) -> char { return token; }));
      return;
    }
    Handle pending(gate_, [](char token) -> char { return token; });
    const char token = pending.wait_until_complete();
    std::forward<DirectWait>(direct_wait)();
    if (token != 'R') {
      std::forward<ThrowFailure>(throw_failure)();
    }
  }

private:
  ChildCompletionGate gate_;
  std::uint64_t target_hit_ = 1U;
  std::uint64_t hits_ = 0U;
  bool detach_wait_ = false;
  std::vector<std::unique_ptr<Handle>> detached_;
};

/** RAII guard that binds a Policy::Context to Policy::slot() using
 * &Policy::wait and restores nullptr on scope exit. */
template <typename Policy> class ScopedCompletionSlotGate final {
public:
  using Context = typename Policy::Context;

  template <typename... Args>
  explicit ScopedCompletionSlotGate(Args &&...args)
      : context_(std::forward<Args>(args)...) {
    active_context().store(&context_, std::memory_order_release);
    Policy::slot().store(&Policy::wait, std::memory_order_release);
  }

  ~ScopedCompletionSlotGate() {
    Policy::slot().store(nullptr, std::memory_order_release);
    active_context().store(nullptr, std::memory_order_release);
  }

  ScopedCompletionSlotGate(const ScopedCompletionSlotGate &) = delete;
  ScopedCompletionSlotGate &
  operator=(const ScopedCompletionSlotGate &) = delete;
  ScopedCompletionSlotGate(ScopedCompletionSlotGate &&) = delete;
  ScopedCompletionSlotGate &operator=(ScopedCompletionSlotGate &&) = delete;

  [[nodiscard]] static std::atomic<Context *> &active_context() noexcept {
    static std::atomic<Context *> instance{nullptr};
    return instance;
  }

private:
  Context context_;
};

} // namespace kamerton::test::ordinary_session_support
