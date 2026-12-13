#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <concepts>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include "kamerton/artifacts/filesystem.hpp"
#include "test_assertion_support.hpp"

namespace kamerton::test::process {

inline void require(bool condition, std::string_view message) {
  ::kamerton::test::expect(condition, message);
}

inline void write_fixture(const std::filesystem::path &path,
                          std::span<const std::byte> bytes) {
  std::ofstream file(path, std::ios::binary | std::ios::noreplace);
  for (const auto value : bytes) {
    file.put(std::to_integer<char>(value));
  }
  file.close();
  require(static_cast<bool>(file), "cannot retain ordinary process fixture");
}

#ifdef KAMERTON_RUNNER_TEST_DIRECTORY
/** Creates a fresh per-PID fixture directory, retrying up to 1024 ordinal
 * names before throwing if every candidate directory already exists. */
[[nodiscard]] inline std::filesystem::path
case_directory(std::string_view prefix = "forward") {
  static std::atomic<unsigned int> ordinal{0U};
  const std::filesystem::path base(KAMERTON_RUNNER_TEST_DIRECTORY);
  std::filesystem::create_directories(base);
  for (unsigned int attempt = 0U; attempt < 1024U; ++attempt) {
    const auto candidate =
        base / (std::string(prefix) + "-" + std::to_string(::getpid()) + "-" +
                std::to_string(ordinal.fetch_add(1U)));
    if (std::filesystem::create_directory(candidate)) {
      return candidate;
    }
  }
  throw std::runtime_error("cannot create isolated process fixture directory");
}
#endif

// A spawned engine must terminate after publication. An unbounded waitpid
// leaves a test binary wedged on a post-publication teardown hang until an
// outer timeout fires, with no row identity. The bound gives comfortable
// headroom for concurrent host/GPU test execution while still bounding hangs.
inline constexpr std::chrono::seconds process_exit_bound{60};
inline constexpr std::chrono::milliseconds process_poll_interval{10};

struct ExitWaitLabels final {
  std::string_view process = "ordinary executable";
  std::string_view artifact = "report";
};

[[nodiscard]] inline int
wait_for_bounded_exit(pid_t child, const std::filesystem::path &directory,
                      std::string_view report = "outputs/report.json",
                      std::chrono::seconds exit_bound = process_exit_bound,
                      ExitWaitLabels labels = {}) {
  const auto deadline = std::chrono::steady_clock::now() + exit_bound;
  int status = 0;
  for (;;) {
    const pid_t waited = ::waitpid(child, &status, WNOHANG);
    if (waited == child) {
      return status;
    }
    require(waited == 0 || errno == EINTR,
            "cannot observe child process exit status");
    if (std::chrono::steady_clock::now() >= deadline) {
      break;
    }
    std::this_thread::sleep_for(process_poll_interval);
  }
  const bool report_published = std::filesystem::exists(directory / report);
  static_cast<void>(::kill(child, SIGKILL));
  pid_t reaped = ::waitpid(child, &status, 0);
  while (reaped < 0 && errno == EINTR) {
    reaped = ::waitpid(child, &status, 0);
  }
  throw std::runtime_error(
      std::string(labels.process) +
      " did not exit within the process bound and was "
      "killed; " +
      std::string(labels.artifact) +
      " published before the bound: " + (report_published ? "yes" : "no"));
}

inline constexpr std::array<std::string_view, 7U> shared_producer_source_roots{
    "src/cpp/test/vendor/doctest/doctest.h",
    "tools/quality/src/kamerton_quality/development/"
    "cpp_producer_metadata.py",
    "tools/test-harness/src/kamerton_smoke/__init__.py",
    "tools/test-harness/src/kamerton_smoke/input_ownership.py",
    "tools/test-harness/src/kamerton_smoke/source_inputs.py",
    "tools/test-harness/src/kamerton_smoke/cpp_source_inputs.py",
    "spec/assets/consumed-versions.json",
};

inline constexpr std::array<std::string_view, 2U>
    excluded_producer_source_directories{
        "src/cpp/test",
        "tools/quality/src/kamerton_quality",
};

inline constexpr std::array<std::string_view, 4U>
    inherited_gpu_visibility_variables{
        "CUDA_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "GPU_DEVICE_ORDINAL",
};

/** Builds the isolated child environment: caller-supplied `NAME=VALUE` entries
 * plus any set parent GPU-visibility masks (including empty values), without
 * duplicating overridden variables or inheriting unrelated parent variables. */
[[nodiscard]] inline std::vector<std::string>
build_child_environment(std::span<const std::string> environment) {
  std::vector<std::string> entries(environment.begin(), environment.end());
  for (const auto name : inherited_gpu_visibility_variables) {
    std::string prefix(name);
    prefix.push_back('=');
    const bool overridden =
        std::ranges::any_of(entries, [&prefix](const std::string &entry) {
          return entry.starts_with(prefix);
        });
    if (overridden) {
      continue;
    }
    if (const char *const value = std::getenv(std::string(name).c_str());
        value != nullptr) {
      entries.push_back(prefix + value);
    }
  }
  return entries;
}

#ifdef KAMERTON_RUNNER_EXECUTABLE
/** Runs the ordinary executable once; `environment` holds NAME=VALUE entries
 * and overrides any matching inherited GPU-visibility mask while unrelated
 * parent environment variables stay stripped. The report path is relative to
 * `directory`. */
[[nodiscard]] inline int
run_executable(const std::filesystem::path &directory,
               std::string_view verb = "forward",
               std::span<const std::string> environment = {},
               std::string_view report = "outputs/report.json",
               std::chrono::seconds exit_bound = process_exit_bound) {
  std::array<std::string, 6U> arguments{KAMERTON_RUNNER_EXECUTABLE,
                                        std::string(verb),
                                        "--request",
                                        (directory / "request.json").string(),
                                        "--report",
                                        (directory / report).string()};
  std::array<char *, 7U> argv{};
  for (std::size_t index = 0U; index < arguments.size(); ++index) {
    argv[index] = arguments[index].data();
  }
  std::vector<std::string> entries = build_child_environment(environment);
  std::vector<char *> environment_pointers;
  for (auto &entry : entries) {
    environment_pointers.push_back(entry.data());
  }
  environment_pointers.push_back(nullptr);
  posix_spawn_file_actions_t actions{};
  require(::posix_spawn_file_actions_init(&actions) == 0,
          "cannot initialize process file actions");
  const auto stdout_path = directory / "stdout";
  int status = ::posix_spawn_file_actions_addopen(
      &actions, STDOUT_FILENO, stdout_path.c_str(), O_WRONLY | O_CREAT | O_EXCL,
      0600);
  pid_t child = 0;
  if (status == 0) {
    status = ::posix_spawn(&child, arguments.front().c_str(), &actions, nullptr,
                           argv.data(), environment_pointers.data());
  }
  static_cast<void>(::posix_spawn_file_actions_destroy(&actions));
  require(status == 0, "cannot launch the ordinary executable");
  status = wait_for_bounded_exit(child, directory, report, exit_bound);
  require(WIFEXITED(status), "ordinary executable did not exit normally");
  require(::kamerton::artifacts::read_bounded_file(stdout_path, 1U).empty(),
          "ordinary executable wrote human stdout");
  return WEXITSTATUS(status);
}
#endif

[[nodiscard]] inline std::vector<std::byte>
published_bytes(const std::filesystem::path &directory, std::string_view name,
                std::uint64_t maximum_bytes = 65536U) {
  return ::kamerton::artifacts::read_bounded_file(directory / "outputs" / name,
                                                  maximum_bytes);
}

template <std::unsigned_integral Index>
inline void write_optimizer_observation(const std::filesystem::path &directory,
                                        std::string_view variant,
                                        Index apply_index,
                                        std::span<const std::byte> parameters,
                                        std::span<const std::byte> state,
                                        std::span<const std::byte> descriptor,
                                        std::span<const std::byte> ledger) {
  const std::string prefix =
      std::string(variant) + "-" + std::to_string(apply_index);
  write_fixture(directory / (prefix + "-parameters.tp"), parameters);
  write_fixture(directory / (prefix + "-state.tp"), state);
  write_fixture(directory / (prefix + "-descriptor.json"), descriptor);
  write_fixture(directory / (prefix + "-ledger.json"), ledger);
}

} // namespace kamerton::test::process
