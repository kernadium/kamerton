#pragma once

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

#include "../test_assertion_support.hpp"
#include "kamerton/artifacts/publication.hpp"
#include "kamerton/contracts/protocol/consumed_versions.hpp"
#include "kamerton/contracts/protocol/content_identity.hpp"
#include "kamerton/contracts/protocol/json.hpp"
#include "kamerton/runner/ordinary_session.hpp"

namespace kamerton::test::ordinary_session_support {

namespace session = kamerton::runner::ordinary_session;
namespace protocol = kamerton::contracts::protocol;
namespace json = protocol::detail;
namespace artifacts = kamerton::artifacts;

[[nodiscard]] inline std::span<const std::byte>
bytes_of(std::string_view text) noexcept {
  return std::as_bytes(std::span(text.data(), text.size()));
}

/** In-memory SessionChannel shared by framing, loop, and forked-pipe tests. */
class MemorySessionChannel final : public session::SessionChannel {
public:
  std::vector<std::byte> input;
  std::vector<std::byte> output;
  std::size_t position = 0U;
  bool refuse_writes = false;

  [[nodiscard]] std::size_t read(std::span<std::byte> destination) override {
    const auto count = std::min(destination.size(), input.size() - position);
    std::copy_n(input.begin() + static_cast<std::ptrdiff_t>(position), count,
                destination.begin());
    position += count;
    return count;
  }

  void write(std::span<const std::byte> source) override {
    if (refuse_writes) {
      throw session::SessionError(4U,
                                  "negative control: response write failed");
    }
    output.insert(output.end(), source.begin(), source.end());
  }

  void control(std::string_view value) {
    MemorySessionChannel encoded;
    session::write_frame(encoded, json::parse_protocol_json(bytes_of(value)));
    input.insert(input.end(), encoded.output.begin(), encoded.output.end());
  }
};

inline void write_new_file(const std::filesystem::path &target,
                           std::span<const std::byte> bytes) {
  std::filesystem::create_directories(target.parent_path());
  std::ofstream file(target, std::ios::binary | std::ios::noreplace);
  for (const auto byte : bytes) {
    file.put(std::to_integer<char>(byte));
  }
  file.close();
  if (!file) {
    throw std::runtime_error("could not retain session metadata fixture");
  }
}

[[nodiscard]] inline std::vector<std::byte>
retain_source_binding_json(const std::filesystem::path &root,
                           const json::JsonValue &source) {
  const artifacts::ArtifactPayload payload(
      protocol::OutputDeclaration(
          "source_binding", std::string(protocol::engine_protocol_contract_id),
          "application/json", "source-binding.json"),
      json::canonicalize_protocol_json(source));
  write_new_file(root / "source-binding.json", payload.bytes());
  json::JsonObject reference;
  reference.names = {"path", "byte_count", "sha256"};
  reference.values.push_back({.storage = std::string("source-binding.json")});
  reference.values.push_back(
      {.storage = json::JsonNumber{
           .lexeme = payload.reference().byte_count(),
           .value = static_cast<double>(payload.bytes().size()),
       }});
  reference.values.push_back({.storage = payload.reference().sha256()});
  return json::canonicalize_protocol_json({.storage = std::move(reference)});
}

[[nodiscard]] inline std::string write_compiled_source_binding_reference(
    const std::filesystem::path &root, std::string_view tree,
    std::span<const std::string_view> roots) {
  auto object = json::consumed_versions();
  object.names.insert(object.names.end(),
                      {"source_commit", "source_tree", "source_object_format",
                       "source_input_paths"});
  object.values.push_back({.storage = nullptr});
  object.values.push_back({.storage = std::string(tree)});
  object.values.push_back(
      {.storage = std::string(tree.size() == 40U ? "sha1" : "sha256")});
  json::JsonValue::Array paths;
  for (const auto path : roots) {
    paths.push_back({.storage = std::string(path)});
  }
  object.values.push_back({.storage = std::move(paths)});
  const auto bytes =
      retain_source_binding_json(root, {.storage = std::move(object)});
  std::string text;
  text.reserve(bytes.size());
  for (const auto byte : bytes) {
    text.push_back(static_cast<char>(std::to_integer<unsigned char>(byte)));
  }
  return text;
}

[[nodiscard]] inline std::string
bytes_to_string(std::span<const std::byte> bytes) {
  std::string text;
  text.reserve(bytes.size());
  for (const auto byte : bytes) {
    text.push_back(static_cast<char>(std::to_integer<unsigned char>(byte)));
  }
  return text;
}

inline void write_pipe_bytes(int descriptor, std::span<const std::byte> data) {
  while (!data.empty()) {
    const auto written = ::write(descriptor, data.data(), data.size());
    if (written < 0 && errno == EINTR) {
      continue;
    }
    if (written <= 0) {
      throw std::runtime_error("could not write isolated protocol test pipe");
    }
    data = data.subspan(static_cast<std::size_t>(written));
  }
}

[[nodiscard]] inline std::size_t read_pipe_chunk(int descriptor,
                                                 std::span<std::byte> buffer) {
  for (;;) {
    const auto count = ::read(descriptor, buffer.data(), buffer.size());
    if (count < 0 && errno == EINTR) {
      continue;
    }
    if (count < 0) {
      throw std::runtime_error("could not read isolated protocol test pipe");
    }
    return static_cast<std::size_t>(count);
  }
}

[[nodiscard]] inline std::vector<std::byte> read_pipe_bytes(int descriptor) {
  std::vector<std::byte> out;
  std::array<std::byte, 256U> buffer{};
  for (;;) {
    const auto count = read_pipe_chunk(descriptor, buffer);
    if (count == 0U) {
      return out;
    }
    const auto chunk = std::span(buffer).first(count);
    out.insert(out.end(), chunk.begin(), chunk.end());
  }
}

inline void append_synthetic_step_pair(json::JsonValue::Array &inputs,
                                       std::size_t index, char in_ch,
                                       char tgt_ch) {
  const auto digits = std::to_string(index);
  const auto prefix = "step_" + std::string(8U - digits.size(), '0') + digits;
  inputs.push_back(protocol::artifact_reference_json(
      {prefix + "_input", "kamerton:tensorpack:1.0",
       "application/vnd.kamerton.tensorpack.v1", "inputs/" + prefix + "_in",
       "16", std::string(64U, in_ch)}));
  inputs.push_back(protocol::artifact_reference_json(
      {prefix + "_target", "kamerton:tensorpack:1.0",
       "application/vnd.kamerton.tensorpack.v1", "inputs/" + prefix + "_tgt",
       "16", std::string(64U, tgt_ch)}));
}

struct StdioPipePair final {
  std::array<int, 2U> to_child{-1, -1};
  std::array<int, 2U> from_child{-1, -1};
};

[[nodiscard]] inline StdioPipePair open_stdio_pipes() {
  StdioPipePair pipes;
  if (::pipe(pipes.to_child.data()) != 0 ||
      ::pipe(pipes.from_child.data()) != 0 || std::fflush(stdout) != 0 ||
      std::fflush(stderr) != 0) {
    throw std::runtime_error("could not open session test pipes");
  }
  return pipes;
}

inline void redirect_child_stdio(const StdioPipePair &pipes) noexcept {
  static_cast<void>(::close(pipes.to_child[1U]));
  static_cast<void>(::close(pipes.from_child[0U]));
  if (::dup2(pipes.to_child[0U], STDIN_FILENO) < 0 ||
      ::dup2(pipes.from_child[1U], STDOUT_FILENO) < 0) {
    ::_exit(99);
  }
  static_cast<void>(::close(pipes.to_child[0U]));
  static_cast<void>(::close(pipes.from_child[1U]));
}

[[nodiscard]] inline int decode_child_wait_status(pid_t expected_child,
                                                  pid_t reaped, int status) {
  if (expected_child <= 0 || reaped != expected_child) {
    throw std::runtime_error("session test child waitpid mismatch");
  }
  if (WIFSIGNALED(status)) {
    throw std::runtime_error("session test child terminated by signal " +
                             std::to_string(WTERMSIG(status)));
  }
  if (!WIFEXITED(status)) {
    throw std::runtime_error("session test child did not exit normally");
  }
  return WEXITSTATUS(status);
}

[[nodiscard]] inline int reap_child_exit_code(pid_t child) {
  int status = 0;
  pid_t reaped = ::waitpid(child, &status, 0);
  while (reaped < 0 && errno == EINTR) {
    reaped = ::waitpid(child, &status, 0);
  }
  return decode_child_wait_status(child, reaped, status);
}

struct PipeSessionOutcome final {
  int exit_code = -1;
  std::vector<std::byte> stdout_bytes;
};

template <typename ChildAction>
[[nodiscard]] inline PipeSessionOutcome
fork_session_pipes(std::span<const std::byte> wire_input,
                   ChildAction &&child_action) {
  const auto pipes = open_stdio_pipes();
  const pid_t child = ::fork();
  if (child < 0) {
    throw std::runtime_error("could not fork session test child");
  }
  if (child == 0) {
    redirect_child_stdio(pipes);
    ::_exit(child_action());
  }
  static_cast<void>(::close(pipes.to_child[0U]));
  static_cast<void>(::close(pipes.from_child[1U]));
  write_pipe_bytes(pipes.to_child[1U], wire_input);
  static_cast<void>(::close(pipes.to_child[1U]));
  auto stdout_bytes = read_pipe_bytes(pipes.from_child[0U]);
  static_cast<void>(::close(pipes.from_child[0U]));
  return {
      .exit_code = reap_child_exit_code(child),
      .stdout_bytes = std::move(stdout_bytes),
  };
}

template <typename ChildEntry>
[[nodiscard]] inline PipeSessionOutcome run_session_over_pipes(
    const std::filesystem::path &root, std::string_view source_ref_json,
    std::span<const std::byte> wire_input, ChildEntry &&child_entry) {
  return fork_session_pipes(wire_input, [&]() -> int {
    const std::string ref_copy(source_ref_json);
    if (::chdir(root.c_str()) != 0 ||
        ::setenv("KAMERTON_SOURCE_BINDING_REFERENCE", ref_copy.c_str(), 1) !=
            0) {
      return 98;
    }
    return child_entry();
  });
}

struct ExecSessionRequest final {
  std::filesystem::path root;
  std::string_view source_ref_json;
  std::span<const std::byte> wire_input;
  std::string_view executable;
  std::span<const std::string_view> arguments;
};

/** Spawn a real executable over stdin/stdout pipes using strictly POSIX
 * async-signal-safe syscalls after fork() (all argv, envp, and path storage is
 * prepared before fork(), safe even after Kokkos/ROCm thread initialization).
 */
[[nodiscard]] inline PipeSessionOutcome
exec_session_over_pipes(const ExecSessionRequest &request) {
  std::vector<std::string> argv_storage;
  argv_storage.reserve(request.arguments.size() + 1U);
  argv_storage.emplace_back(request.executable);
  for (const auto arg : request.arguments) {
    argv_storage.emplace_back(arg);
  }
  std::vector<char *> argv;
  argv.reserve(argv_storage.size() + 1U);
  for (auto &entry : argv_storage) {
    argv.push_back(entry.data());
  }
  argv.push_back(nullptr);

  std::vector<std::string> env_storage;
  if (std::ifstream env_file("/proc/self/environ", std::ios::binary);
      env_file) {
    std::string entry;
    while (std::getline(env_file, entry, '\0')) {
      if (!entry.starts_with("KAMERTON_SOURCE_BINDING_REFERENCE=")) {
        env_storage.push_back(std::move(entry));
      }
    }
  }
  env_storage.push_back("KAMERTON_SOURCE_BINDING_REFERENCE=" +
                        std::string(request.source_ref_json));
  std::vector<char *> envp;
  envp.reserve(env_storage.size() + 1U);
  for (auto &entry : env_storage) {
    envp.push_back(entry.data());
  }
  envp.push_back(nullptr);

  const std::string root_path = request.root.string();
  const std::string exe_path(request.executable);
  const char *const root_cstr = root_path.c_str();
  const char *const exe_cstr = exe_path.c_str();
  char *const *const argv_ptr = argv.data();
  char *const *const envp_ptr = envp.data();
  return fork_session_pipes(request.wire_input, [=]() -> int {
    if (::chdir(root_cstr) != 0) {
      return 98;
    }
    ::execve(exe_cstr, argv_ptr, envp_ptr);
    return 96;
  });
}

/** Temporary directory with authentic compiled source-binding metadata. */
struct SourceBindingFixture final {
  kamerton::test::TemporaryDirectory directory;
  const std::array<std::string_view, 1U> roots{
      "src/cpp/test/session_fixture.cpp"};
  const std::string tree = std::string(40U, 'b');

  explicit SourceBindingFixture(std::string_view prefix = "kamerton-session")
      : directory(prefix) {}

  [[nodiscard]] const std::filesystem::path &root() const noexcept {
    return directory.path();
  }

  [[nodiscard]] json::JsonValue carrier() const {
    auto object = json::consumed_versions();
    object.names.insert(object.names.end(),
                        {"source_commit", "source_tree", "source_object_format",
                         "source_input_paths"});
    object.values.push_back({.storage = nullptr});
    object.values.push_back({.storage = tree});
    object.values.push_back({.storage = std::string("sha1")});
    json::JsonValue::Array paths;
    paths.push_back({.storage = std::string(roots.front())});
    object.values.push_back({.storage = std::move(paths)});
    return {.storage = std::move(object)};
  }

  void write(std::string_view name, std::span<const std::byte> bytes) const {
    write_new_file(root() / name, bytes);
  }

  [[nodiscard]] std::vector<std::byte>
  retain(const json::JsonValue &source) const {
    return retain_source_binding_json(root(), source);
  }

  [[nodiscard]] session::CompiledSource compiled() const {
    return {.committed = true, .tree = tree, .roots = roots};
  }
};

} // namespace kamerton::test::ordinary_session_support
