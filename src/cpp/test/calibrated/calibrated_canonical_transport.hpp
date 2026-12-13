#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <ostream>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include "../current_golden_test_support.hpp"
#include "../process_test_support.hpp"
#include "../protocol_json_test_support.hpp"
#include "calibrated_canonical_bridge.hpp"
#include "kamerton/configuration/configuration.hpp"
#include "kamerton/contracts/protocol/json.hpp"
#include "kamerton/cryptography/sha256.hpp"
#include "kamerton/tensorpack/tensorpack.hpp"

namespace kamerton::calibrated_test_support {

struct CanonicalGraphPhaseRequest final {
  std::string roster_id;
  std::string phase_id;
  std::vector<std::byte> forward_pack;
  std::vector<std::byte> backward_pack;
};

struct CanonicalOptimizerPhaseRequest final {
  std::string roster_id;
  std::string phase_id;
  std::vector<std::byte> parameters;
  std::vector<std::byte> descriptor;
  std::vector<std::byte> state;
  std::vector<std::byte> ledger;
};

struct ScopedTempDirectory final {
  std::filesystem::path path;

  explicit ScopedTempDirectory(std::string_view prefix) {
    static std::atomic<std::uint64_t> counter{0U};
    const auto base = std::filesystem::temp_directory_path();
    for (std::uint64_t attempt = 0U; attempt < 1024U; ++attempt) {
      const auto candidate =
          base / (std::string(prefix) + "-" + std::to_string(::getpid()) + "-" +
                  std::to_string(counter.fetch_add(1U)));
      if (std::filesystem::create_directory(candidate)) {
        path = candidate;
        return;
      }
    }
    throw std::runtime_error("unable to create temporary judge directory");
  }

  ScopedTempDirectory(const ScopedTempDirectory &) = delete;
  ScopedTempDirectory &operator=(const ScopedTempDirectory &) = delete;
  ScopedTempDirectory(ScopedTempDirectory &&) = delete;
  ScopedTempDirectory &operator=(ScopedTempDirectory &&) = delete;

  ~ScopedTempDirectory() {
    if (!path.empty()) {
      std::error_code ignored;
      std::filesystem::remove_all(path, ignored);
    }
  }
};

[[nodiscard]] inline tensorpack::ResourceBudget calibrated_pack_budget() {
  constexpr std::uint64_t limit = 64ULL * 1024ULL * 1024ULL;
  return {.maximum_file_bytes = limit,
          .maximum_tensor_count = 256U,
          .maximum_total_payload_bytes = limit};
}

[[nodiscard]] inline tensorpack::TensorPack
read_tensorpack_bytes(std::span<const std::byte> bytes) {
  return tensorpack::read_tensor_pack(
      bytes, tensorpack::hash_tensor_pack(bytes), calibrated_pack_budget());
}

[[nodiscard]] inline std::vector<std::byte>
write_tensorpack_records(std::span<const tensorpack::TensorRecord> records) {
  return tensorpack::write_tensor_pack(records, calibrated_pack_budget());
}

inline void write_binary_file(const std::filesystem::path &path,
                              std::span<const std::byte> bytes) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) {
    throw std::runtime_error("unable to open output file: " + path.string());
  }
  std::string buffer(bytes.size(), '\0');
  std::ranges::transform(bytes, buffer.begin(), [](std::byte value) {
    return static_cast<char>(std::to_integer<unsigned char>(value));
  });
  out.write(buffer.data(), static_cast<std::streamsize>(buffer.size()));
  out.close();
  if (!out) {
    throw std::runtime_error("failed writing file: " + path.string());
  }
}

[[nodiscard]] inline std::vector<std::byte>
read_binary_file(const std::filesystem::path &path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) {
    throw std::runtime_error("unable to open input file: " + path.string());
  }
  const auto size = in.tellg();
  if (size < 0) {
    throw std::runtime_error("unable to size file: " + path.string());
  }
  std::string buffer(static_cast<std::size_t>(size), '\0');
  in.seekg(0, std::ios::beg);
  if (size > 0) {
    in.read(buffer.data(), size);
  }
  if (!in) {
    throw std::runtime_error("failed reading file: " + path.string());
  }
  std::vector<std::byte> bytes(buffer.size());
  std::ranges::transform(buffer, bytes.begin(), [](char value) {
    return static_cast<std::byte>(static_cast<unsigned char>(value));
  });
  return bytes;
}

[[nodiscard]] inline contracts::protocol::detail::JsonValue
stage_blob(const std::filesystem::path &directory, const std::string &filename,
           std::span<const std::byte> bytes) {
  namespace wire = contracts::protocol::detail;
  const auto target = directory / filename;
  write_binary_file(target, bytes);
  wire::JsonObject object;
  object.names = {"byte_count", "path", "sha256"};
  object.values.push_back({.storage = std::to_string(bytes.size())});
  object.values.push_back({.storage = target.string()});
  object.values.push_back({.storage = cryptography::sha256_hex(bytes)});
  return {.storage = std::move(object)};
}

struct BridgePaths final {
  std::filesystem::path repository;
  std::filesystem::path request;
  std::filesystem::path response;
  std::filesystem::path stderr_log;
};

// Full six-scenario canonical Python TOL-001 judgment finishes in a few seconds
// on CPU; 180 s leaves headroom on a loaded host while failing closed inside
// the 300 s CTest TIMEOUT instead of wedging indefinitely on an unbounded wait.
inline constexpr std::chrono::seconds canonical_judge_exit_bound{180};

[[nodiscard]] inline std::pair<int, std::string>
spawn_canonical_bridge(const BridgePaths &paths) {
  const auto python = paths.repository / ".venv/bin/python";
  if (!std::filesystem::is_regular_file(python)) {
    throw std::runtime_error("repository venv python is absent: " +
                             python.string());
  }
  std::vector<std::string> args = {
      python.string(),
      "-B",
      "-P",
      "-c",
      std::string(canonical_judge_bridge_script),
      paths.repository.string(),
      paths.request.string(),
      paths.response.string(),
  };
  std::vector<char *> argv;
  argv.reserve(args.size() + 1U);
  for (auto &arg : args) {
    argv.push_back(arg.data());
  }
  argv.push_back(nullptr);
  auto env_storage = canonical_python_environment(paths.repository);
  std::vector<char *> envp;
  envp.reserve(env_storage.size() + 1U);
  for (auto &entry : env_storage) {
    envp.push_back(entry.data());
  }
  envp.push_back(nullptr);

  posix_spawn_file_actions_t actions{};
  if (::posix_spawn_file_actions_init(&actions) != 0) {
    throw std::runtime_error("posix_spawn_file_actions_init failed");
  }
  int rc = ::posix_spawn_file_actions_addopen(&actions, STDIN_FILENO,
                                              "/dev/null", O_RDONLY, 0);
  if (rc == 0) {
    rc = ::posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO,
                                            "/dev/null", O_WRONLY, 0);
  }
  if (rc == 0) {
    rc = ::posix_spawn_file_actions_addopen(&actions, STDERR_FILENO,
                                            paths.stderr_log.c_str(),
                                            O_WRONLY | O_CREAT | O_TRUNC, 0600);
  }
  pid_t child = -1;
  if (rc == 0) {
    rc = ::posix_spawn(&child, python.c_str(), &actions, nullptr, argv.data(),
                       envp.data());
  }
  static_cast<void>(::posix_spawn_file_actions_destroy(&actions));
  if (rc != 0) {
    throw std::runtime_error(
        "cannot configure or spawn canonical python judge");
  }
  const int status = ::kamerton::test::process::wait_for_bounded_exit(
      child, paths.response.parent_path(), paths.response.filename().string(),
      canonical_judge_exit_bound,
      {.process = "canonical python judge", .artifact = "response"});
  const auto stderr_bytes = read_binary_file(paths.stderr_log);
  std::string stderr_text(stderr_bytes.size(), '\0');
  for (std::size_t idx = 0U; idx < stderr_bytes.size(); ++idx) {
    stderr_text[idx] =
        static_cast<char>(std::to_integer<unsigned char>(stderr_bytes[idx]));
  }
  const int exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : 128;
  return {exit_code, std::move(stderr_text)};
}

[[nodiscard]] inline std::vector<std::string>
parse_string_array(const contracts::protocol::detail::JsonValue &value,
                   std::string_view role) {
  namespace wire = contracts::protocol::detail;
  std::vector<std::string> items;
  const auto &array = wire::require_array(value, role);
  items.reserve(array.size());
  for (const auto &entry : array) {
    items.push_back(wire::require_string(entry, role));
  }
  return items;
}

inline void parse_judge_response(std::span<const std::byte> bytes,
                                 CanonicalJudgeOutcome &outcome) {
  namespace wire = contracts::protocol::detail;
  const auto doc = wire::parse_protocol_json(bytes);
  const auto &root = wire::require_object(doc, "judge response");
  for (const auto &entry : wire::require_array(
           wire::required(root, "expected_scenarios", "response"),
           "expected_scenarios")) {
    const auto &obj = wire::require_object(entry, "expected_scenario");
    const auto roster =
        wire::require_string(wire::required(obj, "roster_id", "s"), "roster");
    const auto exp_pass = static_cast<std::size_t>(std::stoull(
        wire::require_string(wire::required(obj, "expected_pass", "s"), "p")));
    const auto exp_ne =
        static_cast<std::size_t>(std::stoull(wire::require_string(
            wire::required(obj, "expected_no_evidence", "s"), "ne")));
    outcome.expected_by_scenario.emplace(roster,
                                         ScenarioCounts{.pass = exp_pass,
                                                        .fail = 0U,
                                                        .no_evidence = exp_ne,
                                                        .exact_failures = 0U});
  }
  const auto &groups_json =
      wire::require_array(wire::required(root, "groups", "response"), "groups");
  outcome.groups.reserve(groups_json.size());
  for (const auto &group_val : groups_json) {
    const auto &obj = wire::require_object(group_val, "group");
    CanonicalGroupVerdict group;
    group.kind = wire::require_string(wire::required(obj, "kind", "g"), "k");
    group.roster_id =
        wire::require_string(wire::required(obj, "roster_id", "g"), "r");
    group.phase_id =
        wire::require_string(wire::required(obj, "phase_id", "g"), "p");
    group.direction =
        wire::require_string(wire::required(obj, "direction", "g"), "d");
    group.expected_names = parse_string_array(
        wire::required(obj, "expected_names", "g"), "expected_names");
    group.exact_failure_reason_ids = parse_string_array(
        wire::required(obj, "exact_failure_reason_ids", "g"), "exact_fail");
    const auto &roles_json =
        wire::require_array(wire::required(obj, "roles", "g"), "roles");
    group.roles.reserve(roles_json.size());
    for (const auto &role_val : roles_json) {
      const auto &r = wire::require_object(role_val, "role");
      group.roles.push_back({
          .name = wire::require_string(wire::required(r, "name", "r"), "n"),
          .status = wire::require_string(wire::required(r, "status", "r"), "s"),
          .reason_id =
              wire::require_string(wire::required(r, "reason_id", "r"), "id"),
          .error_norm =
              wire::require_string(wire::required(r, "error_norm", "r"), "e"),
          .effective_limit = wire::require_string(
              wire::required(r, "effective_limit", "r"), "l"),
          .failure_reason_ids = parse_string_array(
              wire::required(r, "failure_reason_ids", "r"), "f"),
      });
    }
    outcome.groups.push_back(std::move(group));
  }
}

namespace detail {

enum class JudgeClosureMode : std::uint8_t {
  partial_batch,
  full_suite,
};

[[nodiscard]] inline CanonicalJudgeOutcome run_canonical_judge_impl(
    const std::filesystem::path &repository,
    std::span<const CanonicalGraphPhaseRequest> graph_phases,
    std::span<const CanonicalOptimizerPhaseRequest> opt_phases,
    JudgeClosureMode closure_mode) {
  namespace wire = contracts::protocol::detail;
  const ScopedTempDirectory workspace("kamerton-cpp-canonical");
  wire::JsonValue::Array items;
  std::size_t ordinal = 0U;
  for (const auto &phase : graph_phases) {
    const auto tag = "g" + std::to_string(ordinal++);
    wire::JsonObject entry;
    entry.names = {"backward", "forward", "kind", "phase_id", "roster_id"};
    entry.values.push_back(
        stage_blob(workspace.path, tag + "-bwd.tpk", phase.backward_pack));
    entry.values.push_back(
        stage_blob(workspace.path, tag + "-fwd.tpk", phase.forward_pack));
    entry.values.push_back({.storage = std::string("graph")});
    entry.values.push_back({.storage = phase.phase_id});
    entry.values.push_back({.storage = phase.roster_id});
    items.push_back({.storage = std::move(entry)});
  }
  for (const auto &phase : opt_phases) {
    const auto tag = "o" + std::to_string(ordinal++);
    wire::JsonObject members;
    members.names = {"descriptor", "ledger", "parameters", "state"};
    members.values.push_back(
        stage_blob(workspace.path, tag + "-desc.json", phase.descriptor));
    members.values.push_back(
        stage_blob(workspace.path, tag + "-ledger.json", phase.ledger));
    members.values.push_back(
        stage_blob(workspace.path, tag + "-params.tpk", phase.parameters));
    members.values.push_back(
        stage_blob(workspace.path, tag + "-state.tpk", phase.state));
    wire::JsonObject entry;
    entry.names = {"kind", "members", "phase_id", "roster_id"};
    entry.values.push_back({.storage = std::string("optimizer")});
    entry.values.push_back({.storage = std::move(members)});
    entry.values.push_back({.storage = phase.phase_id});
    entry.values.push_back({.storage = phase.roster_id});
    items.push_back({.storage = std::move(entry)});
  }
  const auto req_path = workspace.path / "request.json";
  const auto resp_path = workspace.path / "response.json";
  const auto err_path = workspace.path / "stderr.txt";
  wire::JsonObject request_root;
  request_root.names = {"items", "verify_full_suite"};
  request_root.values.push_back({.storage = std::move(items)});
  request_root.values.push_back(
      {.storage = closure_mode == JudgeClosureMode::full_suite});
  write_binary_file(req_path, wire::canonicalize_protocol_json(
                                  {.storage = std::move(request_root)}));
  auto [exit_code, stderr_text] =
      spawn_canonical_bridge({.repository = repository,
                              .request = req_path,
                              .response = resp_path,
                              .stderr_log = err_path});
  CanonicalJudgeOutcome outcome;
  outcome.exit_code = exit_code;
  outcome.stderr_text = std::move(stderr_text);
  if (exit_code == 0) {
    parse_judge_response(read_binary_file(resp_path), outcome);
  }
  return outcome;
}

} // namespace detail

[[nodiscard]] inline CanonicalJudgeOutcome run_canonical_judge_batch(
    const std::filesystem::path &repository,
    std::span<const CanonicalGraphPhaseRequest> graph_phases,
    std::span<const CanonicalOptimizerPhaseRequest> opt_phases) {
  return detail::run_canonical_judge_impl(
      repository, graph_phases, opt_phases,
      detail::JudgeClosureMode::partial_batch);
}

[[nodiscard]] inline CanonicalJudgeOutcome run_canonical_judge_full_suite(
    const std::filesystem::path &repository,
    std::span<const CanonicalGraphPhaseRequest> graph_phases,
    std::span<const CanonicalOptimizerPhaseRequest> opt_phases) {
  return detail::run_canonical_judge_impl(repository, graph_phases, opt_phases,
                                          detail::JudgeClosureMode::full_suite);
}

template <typename CollectScenario>
[[nodiscard]] inline CanonicalJudgeOutcome
judge_all_bf16_scenarios(const std::filesystem::path &repository,
                         const CollectScenario &collect_scenario) {
  std::vector<CanonicalGraphPhaseRequest> graph_requests;
  std::vector<CanonicalOptimizerPhaseRequest> opt_requests;
  for (const auto &scenario : all_bf16_scenarios()) {
    const auto manifest = kamerton::current_golden_test_support::case_manifest(
        repository, scenario.roster_id, "bf16");
    collect_scenario(scenario, manifest, graph_requests, opt_requests);
  }
  return run_canonical_judge_full_suite(repository, graph_requests,
                                        opt_requests);
}

[[nodiscard]] inline configuration::AdmittedConfiguration
bind_execution_configuration(std::span<const std::byte> golden_config_bytes,
                             std::string_view execution_json) {
  namespace wire = contracts::protocol::detail;
  auto doc = wire::parse_protocol_json(golden_config_bytes);
  kamerton::test::mutable_field(doc, "execution_configuration") =
      kamerton::test::parse_protocol_json_text(execution_json);
  const auto bytes = wire::canonicalize_protocol_json(doc);
  return configuration::validate_configuration(
      configuration::parse_configuration(bytes, bytes.size(),
                                         cryptography::sha256_hex(bytes)));
}

[[nodiscard]] inline std::vector<std::uint64_t>
parse_freeze_selection_ordinals(std::span<const std::byte> bytes) {
  namespace wire = contracts::protocol::detail;
  const auto doc = wire::parse_protocol_json(bytes);
  const auto &root = wire::require_object(doc, "freeze_selection");
  const auto &list = wire::require_array(
      wire::required(root, "frozen_cohort_ordinals", "freeze_selection"),
      "frozen_cohort_ordinals");
  std::vector<std::uint64_t> ordinals;
  ordinals.reserve(list.size());
  for (const auto &item : list) {
    const auto &text = wire::require_string(item, "frozen_cohort_ordinal");
    std::uint64_t value = 0U;
    const auto *end = std::to_address(text.end());
    const auto [ptr, ec] =
        std::from_chars(std::to_address(text.begin()), end, value);
    if (ec != std::errc{} || ptr != end) {
      throw std::runtime_error("invalid frozen cohort ordinal");
    }
    ordinals.push_back(value);
  }
  return ordinals;
}

} // namespace kamerton::calibrated_test_support
