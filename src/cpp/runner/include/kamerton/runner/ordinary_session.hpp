#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "kamerton/artifacts/publication.hpp"
#include "kamerton/contracts/protocol/json.hpp"
#include "kamerton/runner/runner_error.hpp"
#include "kamerton/runner/train_session_cursor.hpp"

namespace kamerton::runner::ordinary_session {

using JsonValue = contracts::protocol::detail::JsonValue;
// Contract: ordinary request metadata ceiling; a frame never authorizes more.
inline constexpr std::uint32_t maximum_frame_bytes = 16U * 1024U * 1024U;

/** Existing process taxonomy: malformed controls are usage; failed transport
 * or completed-work witnesses are I/O. No capability decision lives here. */
class SessionError final : public std::runtime_error {
public:
  SessionError(std::uint8_t exit_code, std::string_view message,
               bool report_committed = false);
  [[nodiscard]] std::uint8_t exit_code() const noexcept;
  [[nodiscard]] bool report_committed() const noexcept;

private:
  std::uint8_t exit_code_;
  bool report_committed_;
};

/** A transport neither creates numerical work nor interprets reports. read
 * returns zero only at EOF; write consumes the entire supplied span or throws.
 */
class SessionChannel {
public:
  SessionChannel() = default;
  virtual ~SessionChannel() = default;
  SessionChannel(const SessionChannel &) = delete;
  SessionChannel &operator=(const SessionChannel &) = delete;
  SessionChannel(SessionChannel &&) noexcept = default;
  SessionChannel &operator=(SessionChannel &&) noexcept = default;
  [[nodiscard]] virtual std::size_t read(std::span<std::byte> destination) = 0;
  virtual void write(std::span<const std::byte> bytes) = 0;
};

/** Captures the protocol descriptors before moving library stdout to stderr.
 * Construct before any engine/runtime preparation. Owns duplicated descriptors
 * only; it never restores stdout or closes the parent's original streams. */
class ProcessSessionChannel final : public SessionChannel {
public:
  ProcessSessionChannel();
  ~ProcessSessionChannel() override;
  ProcessSessionChannel(const ProcessSessionChannel &) = delete;
  ProcessSessionChannel &operator=(const ProcessSessionChannel &) = delete;
  ProcessSessionChannel(ProcessSessionChannel &&) = delete;
  ProcessSessionChannel &operator=(ProcessSessionChannel &&) = delete;
  [[nodiscard]] std::size_t read(std::span<std::byte> destination) override;
  void write(std::span<const std::byte> bytes) override;

private:
  int input_ = -1;
  int output_ = -1;
};

struct Open final {
  std::vector<std::byte> request_bytes;
  std::string session_id;
  std::uint32_t work_limit;
};

enum class CommandKind : std::uint8_t { empty, run, finish };

struct Command final {
  CommandKind kind = CommandKind::empty;
  std::uint64_t sequence = 0U;
  std::uint32_t work_count = 0U;
};

[[nodiscard]] std::vector<std::byte> read_frame(SessionChannel &channel);
void write_frame(SessionChannel &channel, const JsonValue &value);
[[nodiscard]] Open parse_open(std::span<const std::byte> bytes);
[[nodiscard]] Command parse_command(std::span<const std::byte> bytes);

namespace detail {
[[nodiscard]] JsonValue canonical_object(std::span<const std::byte> bytes);
[[nodiscard]] std::uint64_t
integer(const contracts::protocol::detail::JsonObject &object,
        std::string_view name);
void exact_fields(const contracts::protocol::detail::JsonObject &object,
                  std::span<const std::string_view> fields);
[[nodiscard]] const std::string &
text(const contracts::protocol::detail::JsonObject &object,
     std::string_view name);
} // namespace detail

struct CompiledSource final {
  bool committed;
  std::string_view tree;
  std::span<const std::string_view> roots;
};

/** Full seven-field source carrier, authenticated from its fixed private
 * source-binding.json file and joined to build-embedded source facts plus
 * the source-owned consumed-version declarations. Caller environment supplies
 * only an artifact locator, never source authority. */
[[nodiscard]] JsonValue
authenticate_source_binding(const std::filesystem::path &request_directory,
                            std::span<const std::byte> reference_bytes,
                            const CompiledSource &source);
[[nodiscard]] JsonValue
committed_report_reference(const std::filesystem::path &request_directory,
                           const std::filesystem::path &report_path);

struct PreparedIdentity final {
  std::string initial_request_sha256;
  JsonValue source_binding;
  // Set only by an engine after ordinary forward or cyclic-train admission,
  // never by OPEN.
  bool allows_early_finish = false;
};

/** Engine-owned callbacks authenticate the ordinary request/source, retain
 * the actual model state, execute and synchronize every RUN, then commit the
 * ordinary final report. run returns the owner's actual cumulative completion
 * count, never the requested count. finish returns its committed report
 * reference, not a proposed destination. No engine math/state is shared. */
struct Callbacks final {
  std::function<PreparedIdentity(const Open &)> prepare;
  std::function<std::uint64_t(std::uint32_t)> run;
  std::function<JsonValue()> finish;
};

/** One family OPEN/READY/EMPTY/RUN/FINISH loop. Errors propagate to the
 * engine-owned ordinary failure publisher; no ACK follows failed work, and
 * only an admitted forward or cyclic-train owner may finish a positive
 * completed prefix; fixed-horizon training retains exact completion. FINISH
 * requires controller half-close. */
void serve(SessionChannel &channel, const Callbacks &callbacks);

struct SessionProcessMessages final {
  std::string_view verb_mismatch =
      "command and embedded ordinary request verbs differ";
  std::string_view missing_source_reference =
      "session requires its private source artifact reference";
  std::string_view work_limit_mismatch =
      "OPEN work limit differs from its ordinary request prefix";
};

struct SessionProcessCallbacks final {
  CompiledSource source;
  SessionProcessMessages messages{};
  std::function<std::uint32_t(const contracts::protocol::RunnerRequest &request,
                              const artifacts::PublicationPlan &plan,
                              const std::filesystem::path &directory,
                              TrainSchedule train_schedule)>
      prepare;
  std::function<std::uint64_t(const contracts::protocol::RunnerRequest &request,
                              const artifacts::PublicationPlan &plan,
                              std::uint32_t work_count)>
      run;
  std::function<void(const contracts::protocol::RunnerRequest &request,
                     const artifacts::PublicationPlan &plan)>
      finish;
  std::function<void(const contracts::protocol::RunnerRequest &request,
                     const artifacts::PublicationPlan &plan,
                     std::uint8_t exit_code, std::string_view reason_code,
                     std::string_view message)>
      publish_control_failure;
};

/** Host one `--session`/`--report` forward or train process: validate CLI
 * flags, duplicate protocol descriptors before engine/runtime startup,
 * authenticate OPEN and source-binding custody, drive serve(...) and publish
 * ordinary_session_control_failed when a control violation precedes commit. */
[[nodiscard]] int
run_session_process(std::span<const std::string_view> arguments,
                    const SessionProcessCallbacks &callbacks);

/** Run one engine session callback under the engine's ordinary request guard,
 * committing its failure report and converting it to a committed SessionError
 * when the engine operation fails. */
template <auto GuardRequest, auto PublishResult, typename Plan,
          typename Operation>
void guard_session_operation(const contracts::protocol::RunnerRequest &request,
                             const Plan &plan, std::string_view failure_message,
                             Operation &&operation) {
  auto failed = GuardRequest(request, std::forward<Operation>(operation));
  if (failed.has_value()) {
    PublishResult(plan, *failed);
    throw SessionError(failed->exit_code(), failure_message, true);
  }
}

/** Retain the active forward-sequence or training session owner and dispatch
 * work/completion uniformly without engine-local branching boilerplate. */
template <typename PreparedForward, typename PreparedTrain>
struct SessionPreparedWork final {
  std::unique_ptr<PreparedForward> forward;
  std::unique_ptr<PreparedTrain> train;

  [[nodiscard]] std::uint32_t work_limit() const {
    if (forward) {
      return forward->work_limit();
    }
    return train->work_limit();
  }

  [[nodiscard]] std::uint64_t run(std::uint32_t count) const {
    if (forward) {
      forward->run(count);
      return forward->completed_work();
    }
    return train->run(count);
  }

  template <typename OnForward, typename OnTrain>
  void finish(const OnForward &on_forward, const OnTrain &on_train) const {
    if (forward) {
      on_forward(forward->finish_completed_prefix());
    } else {
      on_train(train->finish());
    }
  }

  template <typename OnResult> void finish(const OnResult &on_result) const {
    finish(on_result, on_result);
  }
};

} // namespace kamerton::runner::ordinary_session
