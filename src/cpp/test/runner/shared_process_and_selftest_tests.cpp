#include "doctest/doctest.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "../graph_selftest_test_support.hpp"
#include "kamerton/artifacts/error.hpp"
#include "kamerton/contracts/protocol/error.hpp"
#include "kamerton/contracts/protocol/json.hpp"
#include "kamerton/runner/protocol_command.hpp"
#include "kamerton/runner/runner_error.hpp"
#include "kamerton/runner/selftest_execution.hpp"

namespace {

namespace artifacts = kamerton::artifacts;
namespace protocol = kamerton::contracts::protocol;
namespace wire = protocol::detail;
namespace runner = kamerton::runner;
namespace graph_support = kamerton::graph_selftest_test_support;

struct SyntheticResult final {
  std::uint8_t code = 0U;
  [[nodiscard]] std::uint8_t exit_code() const noexcept { return code; }
};

[[nodiscard]] wire::JsonValue execution_json(std::string_view dtype) {
  const std::string text =
      R"({"accumulation_dtype":"fp32","backend_id":"none","compute_dtype":")" +
      std::string(dtype) +
      R"(","configuration_id":"none","device_id":"none","engine_id":"none","master_dtype":"fp32","materialization_permission":"none","provider_id":"none","storage_dtype":")" +
      std::string(dtype) + R"(","target_id":"none"})";
  std::vector<std::byte> raw;
  raw.reserve(text.size());
  for (const char ch : text) {
    raw.push_back(static_cast<std::byte>(static_cast<unsigned char>(ch)));
  }
  return wire::parse_protocol_json(raw);
}

[[nodiscard]] std::filesystem::path
write_request_file(const std::filesystem::path &directory) {
  std::filesystem::create_directories(directory);
  const auto path = directory / "request.json";
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out << R"({"allow_substitution":false,"configuration":{},"contract_id":"kamerton:engine_protocol:1.0","expected_outputs":[],"inputs":[],"output_directory":"outputs","request_id":"unit_proc","requested_execution":{"accumulation_dtype":"fp32","backend_id":"none","compute_dtype":"fp32","configuration_id":"none","device_id":"none","engine_id":"none","master_dtype":"fp32","materialization_permission":"none","provider_id":"none","storage_dtype":"fp32","target_id":"none"},"verb":"selftest"})";
  out.close();
  return path;
}

template <typename ErrorType, typename Action>
void expect_runner_error(const Action &action,
                         runner::RunnerErrorCode expected_code,
                         std::string_view expected_message) {
  bool caught = false;
  try {
    action();
  } catch (const ErrorType &error) {
    caught = true;
    CHECK(error.code() == expected_code);
    CHECK(std::string_view(error.what()) == expected_message);
  }
  CHECK(caught);
}

} // namespace

TEST_CASE("Should dispatch ordinary execution, handle commit rollback, and map "
          "exit codes when run_ordinary_process executes") {
  // Given: a temporary canonical request file beside non-ordinary arguments.
  const auto scratch = std::filesystem::temp_directory_path() /
                       "kamerton_shared_ordinary_process_tests";
  std::filesystem::remove_all(scratch);
  const auto req_path = write_request_file(scratch);
  const auto rep_path = scratch / "outputs" / "report.json";
  const std::string req_str = req_path.string();
  const std::string rep_str = rep_path.string();
  const std::array<std::string_view, 5U> valid_args{
      "selftest", "--request", req_str, "--report", rep_str,
  };
  const std::array<std::string_view, 4U> session_args{
      "train",
      "--session",
      "--report",
      rep_str,
  };
  constexpr std::uint64_t limit = 65536U;
  const auto ok_exec = [](const runner::OrdinaryProcessRequest &) {
    return SyntheticResult{.code = 5U};
  };
  const auto ok_pub = [](const artifacts::PublicationPlan &,
                         const SyntheticResult &,
                         artifacts::ArtifactWriter &) { return 0; };
  const auto make_fail = [](const protocol::RunnerRequest &, std::string_view) {
    return SyntheticResult{.code = 4U};
  };

  // When: run_ordinary_process evaluates valid, non-ordinary, rollback, and
  // failing requests across ProtocolError, ArtifactError, RunnerError, and
  // std::runtime_error.
  const int bad_cli = runner::run_ordinary_process(session_args, limit, ok_exec,
                                                   ok_pub, make_fail);
  const int ok_rc = runner::run_ordinary_process(valid_args, limit, ok_exec,
                                                 ok_pub, make_fail);
  int artifact_rollback_calls = 0;
  const int artifact_commit_rc = runner::run_ordinary_process(
      valid_args, limit, ok_exec,
      [&](const artifacts::PublicationPlan &, const SyntheticResult &,
          artifacts::ArtifactWriter &) {
        if (++artifact_rollback_calls == 1) {
          throw artifacts::ArtifactError(
              artifacts::ArtifactErrorCode::output_commit_failed,
              "simulated artifact commit failure");
        }
        return 0;
      },
      make_fail);
  int runner_rollback_calls = 0;
  const int runner_commit_rc = runner::run_ordinary_process(
      valid_args, limit, ok_exec,
      [&](const artifacts::PublicationPlan &, const SyntheticResult &,
          artifacts::ArtifactWriter &) {
        if (++runner_rollback_calls == 1) {
          throw runner::RunnerError(
              runner::RunnerErrorCode::output_commit_failed,
              "simulated runner commit failure");
        }
        return 0;
      },
      make_fail);
  int non_commit_calls = 0;
  const int non_commit_rc = runner::run_ordinary_process(
      valid_args, limit, ok_exec,
      [&](const artifacts::PublicationPlan &, const SyntheticResult &,
          artifacts::ArtifactWriter &) -> int {
        ++non_commit_calls;
        throw runner::RunnerError(runner::RunnerErrorCode::output_set_mismatch,
                                  "simulated non-commit publish failure");
      },
      make_fail);
  const auto run_throwing = [&](auto thrower) {
    return runner::run_ordinary_process(
        valid_args, limit,
        [&](const runner::OrdinaryProcessRequest &) -> SyntheticResult {
          thrower();
          return SyntheticResult{.code = 0U};
        },
        ok_pub, make_fail);
  };
  const int proto_schema = run_throwing([]() -> void {
    throw protocol::ProtocolError(
        protocol::ProtocolErrorCode::invalid_request_schema, "bad schema");
  });
  const int proto_json = run_throwing([]() -> void {
    throw protocol::ProtocolError(
        protocol::ProtocolErrorCode::invalid_json_format, "bad json");
  });
  const int art_invalid = run_throwing([]() -> void {
    throw artifacts::ArtifactError(
        artifacts::ArtifactErrorCode::invalid_artifact, "bad artifact");
  });
  const int art_mismatch = run_throwing([]() -> void {
    throw artifacts::ArtifactError(
        artifacts::ArtifactErrorCode::output_set_mismatch, "set mismatch");
  });
  const int run_schema = run_throwing([]() -> void {
    throw runner::RunnerError(runner::RunnerErrorCode::invalid_request_schema,
                              "runner schema");
  });
  const int run_artifact = run_throwing([]() -> void {
    throw runner::RunnerError(runner::RunnerErrorCode::invalid_artifact,
                              "runner artifact");
  });
  const int run_other = run_throwing([]() -> void {
    throw runner::RunnerError(runner::RunnerErrorCode::invalid_operation_shape,
                              "runner shape");
  });
  const int std_err =
      run_throwing([]() -> void { throw std::runtime_error("unexpected"); });
  std::filesystem::remove_all(scratch);

  // Then: every exit code and rollback publication matches PROTOCOL-001.
  CHECK(bad_cli == 2);
  CHECK(ok_rc == 5);
  CHECK(artifact_commit_rc == 4);
  CHECK(artifact_rollback_calls == 2);
  CHECK(runner_commit_rc == 4);
  CHECK(runner_rollback_calls == 2);
  CHECK(non_commit_rc == 4);
  CHECK(non_commit_calls == 1);
  CHECK_FALSE(runner::detail::is_output_commit_failure());
  CHECK(runner::detail::ordinary_process_exception_exit_code() == 4);
  CHECK(proto_schema == 2);
  CHECK(proto_json == 4);
  CHECK(art_invalid == 2);
  CHECK(art_mismatch == 4);
  CHECK(run_schema == 2);
  CHECK(run_artifact == 2);
  CHECK(run_other == 4);
  CHECK(std_err == 4);
}

TEST_CASE("Should bind graph selftest sources and refuse mode, count, or "
          "dependency defects when admit_graph_selftest executes") {
  // Given: one retained graph selftest fixture beside matching and mismatched
  // execution modes.
  const auto fixtures =
      graph_support::retained_fixtures(KAMERTON_SHARED_RUNNER_TEST_REPOSITORY);
  REQUIRE_FALSE(fixtures.empty());
  const auto &fixture = fixtures.front();
  const auto decoded = protocol::decode_graph_selftest_template(
      fixture.input.bytes(), fixture.input.reference());
  const auto matching_exec = execution_json(decoded.numeric_mode);
  const auto mismatched_exec =
      execution_json(decoded.numeric_mode == "fp32" ? "bf16" : "fp32");
  const runner::SelftestAdmission admission{
      .authenticate =
          [](const artifacts::SelftestRosterInputs &) {
            return std::string(64U, '0');
          },
      .require_execution = [](const wire::JsonValue &) {},
      .invalid_artifact =
          [](std::string_view reason) {
            throw runner::RunnerError(runner::RunnerErrorCode::invalid_artifact,
                                      reason);
          },
  };

  // When: valid graph dependencies are admitted and defect mutations are
  // submitted.
  const auto admitted = runner::admit_graph_selftest(
      fixture.input.bytes(), fixture.input.reference(), fixture.dependencies,
      matching_exec, admission);
  REQUIRE(fixture.dependencies.size() >= 2U);
  auto short_deps = fixture.dependencies;
  short_deps.pop_back();
  auto missing_dep = fixture.dependencies;
  missing_dep.at(missing_dep.size() - 1U) = missing_dep.at(0U);

  // Then: valid admission borrows non-null dependency payloads and every defect
  // raises the exact RunnerErrorCode and literal message.
  CHECK(admitted.parameters != nullptr);
  CHECK(admitted.input != nullptr);
  CHECK(admitted.target != nullptr);
  CHECK(admitted.configuration.model_configuration().block_count() > 0);
  expect_runner_error<runner::RunnerError>(
      [&] {
        static_cast<void>(runner::admit_graph_selftest(
            fixture.input.bytes(), fixture.input.reference(),
            fixture.dependencies, mismatched_exec, admission));
      },
      runner::RunnerErrorCode::invalid_execution,
      "graph fixture mode differs from selected execution");
  expect_runner_error<runner::RunnerError>(
      [&] {
        static_cast<void>(runner::admit_graph_selftest(
            fixture.input.bytes(), fixture.input.reference(), short_deps,
            matching_exec, admission));
      },
      runner::RunnerErrorCode::invalid_artifact,
      "graph fixture requires its manifest and four sources");
  expect_runner_error<runner::RunnerError>(
      [&] {
        static_cast<void>(runner::admit_graph_selftest(
            fixture.input.bytes(), fixture.input.reference(), missing_dep,
            matching_exec, admission));
      },
      runner::RunnerErrorCode::invalid_artifact,
      "selected graph fixture source is absent");
}
