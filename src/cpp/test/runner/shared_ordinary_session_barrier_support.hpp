#pragma once

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <future>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

#include <poll.h>
#include <sys/wait.h>
#include <unistd.h>

#include "shared_ordinary_session_test_support.hpp"

namespace kamerton::test::ordinary_session_support {

/** RAII wrapper for a single POSIX file descriptor owned by a test controller.
 */
class PipeFd final {
public:
  PipeFd() = default;
  explicit PipeFd(int descriptor) noexcept : fd_(descriptor) {}
  ~PipeFd() { close(); }
  PipeFd(const PipeFd &) = delete;
  PipeFd &operator=(const PipeFd &) = delete;
  PipeFd(PipeFd &&other) noexcept : fd_(std::exchange(other.fd_, -1)) {}
  PipeFd &operator=(PipeFd &&other) noexcept {
    if (this != &other) {
      close();
      fd_ = std::exchange(other.fd_, -1);
    }
    return *this;
  }

  void close() noexcept {
    if (fd_ >= 0) {
      static_cast<void>(::close(fd_));
      fd_ = -1;
    }
  }

  [[nodiscard]] int get() const noexcept { return fd_; }

private:
  int fd_ = -1;
};

[[nodiscard]] inline std::vector<std::byte>
read_binary_file(const std::filesystem::path &path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    throw std::runtime_error("could not read binary file: " + path.string());
  }
  const std::string text((std::istreambuf_iterator<char>(file)),
                         std::istreambuf_iterator<char>());
  const auto raw = bytes_of(text);
  return std::vector<std::byte>(raw.begin(), raw.end());
}

[[nodiscard]] inline int
remaining_milliseconds(std::chrono::steady_clock::time_point deadline) {
  const auto now = std::chrono::steady_clock::now();
  if (now >= deadline) {
    return 0;
  }
  return static_cast<int>(
      std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now)
          .count());
}

[[nodiscard]] inline int poll_readable(int descriptor, int timeout_ms) {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  for (;;) {
    std::array<pollfd, 1U> descriptors{
        pollfd{.fd = descriptor, .events = POLLIN, .revents = 0}};
    const int ready =
        ::poll(descriptors.data(), static_cast<nfds_t>(descriptors.size()),
               remaining_milliseconds(deadline));
    if (ready < 0 && errno == EINTR) {
      continue;
    }
    if (ready < 0) {
      throw std::runtime_error("poll failed on session test pipe");
    }
    return ready;
  }
}

/** Child-side synchronization gate using two OS pipes (entered -> parent,
 * parent -> release). An inactive gate (negative descriptors) returns `'R'`
 * immediately so unheld parity runs share identical child code. */
class ChildCompletionGate final {
public:
  ChildCompletionGate(int entered_write_fd, int release_read_fd) noexcept
      : entered_write_fd_(entered_write_fd), release_read_fd_(release_read_fd) {
  }

  [[nodiscard]] bool active() const noexcept {
    return entered_write_fd_ >= 0 && release_read_fd_ >= 0;
  }

  [[nodiscard]] char wait_for_release() const {
    if (!active()) {
      return 'R';
    }
    const std::array<std::byte, 1U> marker{static_cast<std::byte>('E')};
    write_pipe_bytes(entered_write_fd_, marker);
    std::array<std::byte, 1U> token{};
    if (read_pipe_chunk(release_read_fd_, token) == 0U) {
      return '\0';
    }
    return static_cast<char>(std::to_integer<unsigned char>(token.front()));
  }

private:
  int entered_write_fd_ = -1;
  int release_read_fd_ = -1;
};

/** Models an in-flight asynchronous completion operation backed by a worker
 * thread blocked on ChildCompletionGate. Synchronized completion awaits
 * wait_until_complete(); detaching/bypassing that wait leaves the completion
 * event pending on the OS pipe while returning early (the detached-wait
 * mutation control). The destructor always joins the worker cleanly. */
template <typename Result> class DeferredCompletionHandle final {
public:
  template <typename Produce>
  DeferredCompletionHandle(ChildCompletionGate gate, Produce &&produce) {
    std::promise<Result> promise;
    future_ = promise.get_future();
    worker_ = std::thread([gate, produce = std::forward<Produce>(produce),
                           promise = std::move(promise)]() mutable {
      try {
        const char token = gate.wait_for_release();
        promise.set_value(produce(token));
      } catch (...) {
        promise.set_exception(std::current_exception());
      }
    });
  }

  ~DeferredCompletionHandle() {
    if (worker_.joinable()) {
      worker_.join();
    }
  }

  DeferredCompletionHandle(const DeferredCompletionHandle &) = delete;
  DeferredCompletionHandle &
  operator=(const DeferredCompletionHandle &) = delete;
  DeferredCompletionHandle(DeferredCompletionHandle &&) = delete;
  DeferredCompletionHandle &operator=(DeferredCompletionHandle &&) = delete;

  [[nodiscard]] Result wait_until_complete() {
    if (worker_.joinable()) {
      worker_.join();
    }
    return future_.get();
  }

private:
  std::future<Result> future_;
  std::thread worker_;
};

/** Parent-side SessionChannel with bounded read deadlines so an unexpected
 * extra hold fails cleanly within timeout instead of deadlocking forever. */
class DescriptorSessionChannel final : public session::SessionChannel {
public:
  DescriptorSessionChannel(int read_fd, int write_fd,
                           int read_timeout_ms = 15000) noexcept
      : read_fd_(read_fd), write_fd_(write_fd),
        read_timeout_ms_(read_timeout_ms) {}

  [[nodiscard]] std::size_t read(std::span<std::byte> destination) override {
    if (poll_readable(read_fd_, read_timeout_ms_) == 0) {
      throw std::runtime_error(
          "timed out waiting for session protocol frame from child");
    }
    return read_pipe_chunk(read_fd_, destination);
  }

  void write(std::span<const std::byte> source) override {
    write_pipe_bytes(write_fd_, source);
  }

private:
  int read_fd_ = -1;
  int write_fd_ = -1;
  int read_timeout_ms_ = 15000;
};

/** Interactive parent handle to a forked session process with an OS-pipe
 * completion barrier and bounded frame reads. Unwinding cleanup kills and
 * reaps any stranded child so timeouts or failed assertions never hang. */
class InteractivePipeSession final {
public:
  InteractivePipeSession(pid_t child, PipeFd to_child_write,
                         PipeFd from_child_read, PipeFd entered_read,
                         PipeFd release_write) noexcept
      : child_(child), to_child_write_(std::move(to_child_write)),
        from_child_read_(std::move(from_child_read)),
        entered_read_(std::move(entered_read)),
        release_write_(std::move(release_write)) {}

  ~InteractivePipeSession() {
    if (child_ > 0) {
      close_all_pipes();
      static_cast<void>(::kill(child_, SIGKILL));
      int status = 0;
      while (::waitpid(child_, &status, 0) < 0 && errno == EINTR) {
      }
      child_ = -1;
    }
  }

  InteractivePipeSession(const InteractivePipeSession &) = delete;
  InteractivePipeSession &operator=(const InteractivePipeSession &) = delete;
  InteractivePipeSession(InteractivePipeSession &&other) noexcept
      : child_(std::exchange(other.child_, -1)),
        to_child_write_(std::move(other.to_child_write_)),
        from_child_read_(std::move(other.from_child_read_)),
        entered_read_(std::move(other.entered_read_)),
        release_write_(std::move(other.release_write_)) {}
  InteractivePipeSession &operator=(InteractivePipeSession &&) = delete;

  void send_control(std::string_view json_text) const {
    DescriptorSessionChannel channel(from_child_read_.get(),
                                     to_child_write_.get());
    session::write_frame(channel,
                         json::parse_protocol_json(bytes_of(json_text)));
  }

  [[nodiscard]] json::JsonValue read_frame_json(int timeout_ms = 15000) const {
    DescriptorSessionChannel channel(from_child_read_.get(),
                                     to_child_write_.get(), timeout_ms);
    return json::parse_protocol_json(session::read_frame(channel));
  }

  void wait_until_child_enters_gate(int timeout_ms = 15000) const {
    if (poll_readable(entered_read_.get(), timeout_ms) <= 0) {
      throw std::runtime_error(
          "timed out waiting for child to enter completion gate");
    }
    std::array<std::byte, 1U> marker{};
    if (read_pipe_chunk(entered_read_.get(), marker) != 1U ||
        static_cast<char>(std::to_integer<unsigned char>(marker.front())) !=
            'E') {
      throw std::runtime_error("invalid completion gate entry marker");
    }
  }

  [[nodiscard]] bool stdout_has_data(int timeout_ms) const {
    return poll_readable(from_child_read_.get(), timeout_ms) > 0;
  }

  void release_gate(char token = 'R') const {
    const std::array<std::byte, 1U> data{static_cast<std::byte>(token)};
    write_pipe_bytes(release_write_.get(), data);
  }

  void close_stdin() noexcept { to_child_write_.close(); }

  [[nodiscard]] std::vector<std::byte>
  drain_remaining_stdout(int timeout_ms = 15000) const {
    std::vector<std::byte> out;
    std::array<std::byte, 256U> buffer{};
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(timeout_ms);
    for (;;) {
      if (poll_readable(from_child_read_.get(),
                        remaining_milliseconds(deadline)) == 0) {
        throw std::runtime_error("timed out waiting for child stdout EOF");
      }
      const auto count = read_pipe_chunk(from_child_read_.get(), buffer);
      if (count == 0U) {
        return out;
      }
      const auto chunk = std::span(buffer).first(count);
      out.insert(out.end(), chunk.begin(), chunk.end());
    }
  }

  [[nodiscard]] int wait_and_reap() {
    close_all_pipes();
    return reap_child_exit_code(std::exchange(child_, -1));
  }

private:
  void close_all_pipes() noexcept {
    to_child_write_.close();
    release_write_.close();
    entered_read_.close();
    from_child_read_.close();
  }

  pid_t child_ = -1;
  PipeFd to_child_write_;
  PipeFd from_child_read_;
  PipeFd entered_read_;
  PipeFd release_write_;
};

template <typename ChildEntry>
[[nodiscard]] inline InteractivePipeSession
spawn_gated_session(const std::filesystem::path &root,
                    std::string_view source_ref_json, bool gate_enabled,
                    ChildEntry &&child_entry) {
  const auto stdio_pipes = open_stdio_pipes();
  std::array<int, 2U> entered{-1, -1}, release{-1, -1};
  if (gate_enabled &&
      (::pipe(entered.data()) != 0 || ::pipe(release.data()) != 0)) {
    throw std::runtime_error("could not open interactive barrier pipes");
  }
  const pid_t child = ::fork();
  if (child < 0) {
    throw std::runtime_error("could not fork interactive session test child");
  }
  if (child == 0) {
    if (gate_enabled) {
      static_cast<void>(::close(entered[0U]));
      static_cast<void>(::close(release[1U]));
    }
    redirect_child_stdio(stdio_pipes);
    const std::string ref_copy(source_ref_json);
    if (::chdir(root.c_str()) != 0 ||
        ::setenv("KAMERTON_SOURCE_BINDING_REFERENCE", ref_copy.c_str(), 1) !=
            0) {
      ::_exit(98);
    }
    const ChildCompletionGate gate(gate_enabled ? entered[1U] : -1,
                                   gate_enabled ? release[0U] : -1);
    const int rc = child_entry(gate);
    if (gate_enabled) {
      static_cast<void>(::close(entered[1U]));
      static_cast<void>(::close(release[0U]));
    }
    ::_exit(rc);
  }
  static_cast<void>(::close(stdio_pipes.to_child[0U]));
  static_cast<void>(::close(stdio_pipes.from_child[1U]));
  if (gate_enabled) {
    static_cast<void>(::close(entered[1U]));
    static_cast<void>(::close(release[0U]));
  }
  return InteractivePipeSession(child, PipeFd(stdio_pipes.to_child[1U]),
                                PipeFd(stdio_pipes.from_child[0U]),
                                PipeFd(entered[0U]), PipeFd(release[1U]));
}

struct GatedTranscriptRequest final {
  std::filesystem::path root;
  std::string_view source_ref_json;
  std::string_view open_json;
  std::uint32_t run_work_count = 1U;
  char release_token = 'R';
  bool hold_at_gate = true;
  int hold_ms = 80;
  int frame_timeout_ms = 60000;
  std::optional<int> extra_hold_timeout_ms = std::nullopt;
};

struct GatedTranscriptOutcome final {
  int exit_code = -1;
  bool ack_premature = false;
  std::optional<json::JsonValue> ready_frame;
  std::optional<json::JsonValue> completed_frame;
  std::optional<json::JsonValue> finished_frame;
  std::vector<std::byte> trailing_stdout;
};

/** Verify the delayed-completion control succeeded; throws explicitly if a
 * premature RUN ACK arrived while the completion gate was still held (so
 * detached-wait mutation controls fail deterministically). */
inline void
verify_delayed_completion_control(const GatedTranscriptOutcome &outcome,
                                  std::uint32_t expected_work) {
  if (outcome.ack_premature) {
    throw std::runtime_error(
        "premature RUN ACK arrived while completion gate was held");
  }
  if (outcome.exit_code != 0 || !outcome.trailing_stdout.empty() ||
      !outcome.completed_frame.has_value() ||
      !outcome.finished_frame.has_value()) {
    throw std::runtime_error(
        "delayed session completion did not finish cleanly");
  }
  const auto &completed =
      std::get<json::JsonObject>(outcome.completed_frame->storage);
  const auto &finished =
      std::get<json::JsonObject>(outcome.finished_frame->storage);
  if (session::detail::text(completed, "kind") != "completed" ||
      session::detail::integer(completed, "completed_work") != expected_work ||
      session::detail::integer(completed, "completed_total_work") !=
          expected_work ||
      session::detail::text(finished, "kind") != "finished" ||
      session::detail::integer(finished, "completed_total_work") !=
          expected_work) {
    throw std::runtime_error("delayed session completion frame values differ");
  }
}

/** Drive one real OPEN -> RUN -> FINISH (or failure-while-held) transcript over
 * OS pipes with bounded frame reads, proving RUN ACK stays strictly pending
 * while blocked at the completion gate. */
template <typename ChildEntry>
[[nodiscard]] inline GatedTranscriptOutcome
run_gated_session_transcript(const GatedTranscriptRequest &request,
                             ChildEntry &&child_entry) {
  auto proc = spawn_gated_session(request.root, request.source_ref_json,
                                  request.hold_at_gate,
                                  std::forward<ChildEntry>(child_entry));
  auto read_with_context = [&](std::string_view stage, int timeout_ms) {
    try {
      return proc.read_frame_json(timeout_ms);
    } catch (const std::exception &error) {
      std::string detail = "[" + std::string(stage) + "] " + error.what();
      const auto report_path = request.root / "outputs/report.json";
      if (std::filesystem::exists(report_path)) {
        detail += " [stage=" + std::string(stage) +
                  ", report=" + bytes_to_string(read_binary_file(report_path)) +
                  "]";
      }
      throw std::runtime_error(detail);
    }
  };
  GatedTranscriptOutcome outcome;
  proc.send_control(request.open_json);
  outcome.ready_frame.emplace(
      read_with_context("ready", request.frame_timeout_ms));
  proc.send_control(R"({"kind":"run","sequence":1,"work_count":)" +
                    std::to_string(request.run_work_count) + "}");
  if (request.hold_at_gate) {
    proc.wait_until_child_enters_gate(request.frame_timeout_ms);
    outcome.ack_premature = proc.stdout_has_data(request.hold_ms);
    proc.release_gate(request.release_token);
  }
  if (request.release_token == 'R') {
    if (request.extra_hold_timeout_ms) {
      // Start the short deadline only after the child reaches the extra hold.
      proc.wait_until_child_enters_gate(request.frame_timeout_ms);
    }
    outcome.completed_frame.emplace(read_with_context(
        "completed",
        request.extra_hold_timeout_ms.value_or(request.frame_timeout_ms)));
    proc.send_control(R"({"kind":"finish","sequence":2})");
    proc.close_stdin();
    outcome.finished_frame.emplace(
        read_with_context("finished", request.frame_timeout_ms));
    outcome.trailing_stdout =
        proc.drain_remaining_stdout(request.frame_timeout_ms);
  } else {
    outcome.trailing_stdout =
        proc.drain_remaining_stdout(request.frame_timeout_ms);
    proc.close_stdin();
  }
  outcome.exit_code = proc.wait_and_reap();
  return outcome;
}

} // namespace kamerton::test::ordinary_session_support
