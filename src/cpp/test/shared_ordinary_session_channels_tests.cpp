#include "doctest/doctest.h"

#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

#include "kamerton/artifacts/publication.hpp"
#include "kamerton/contracts/protocol/content_identity.hpp"
#include "kamerton/contracts/protocol/json.hpp"
#include "kamerton/runner/ordinary_session.hpp"
#include "protocol_json_test_support.hpp"
#include "runner/shared_ordinary_session_test_support.hpp"

namespace {
namespace session = kamerton::runner::ordinary_session;
namespace protocol = kamerton::contracts::protocol;
namespace json = protocol::detail;
using kamerton::test::ordinary_session_support::bytes_of;
using kamerton::test::ordinary_session_support::bytes_to_string;
using kamerton::test::ordinary_session_support::MemorySessionChannel;
using kamerton::test::ordinary_session_support::read_pipe_bytes;
using kamerton::test::ordinary_session_support::reap_child_exit_code;
using kamerton::test::ordinary_session_support::run_session_over_pipes;
using kamerton::test::ordinary_session_support::SourceBindingFixture;

[[nodiscard]] std::string read_pipe(int descriptor) {
  return bytes_to_string(read_pipe_bytes(descriptor));
}

[[nodiscard]] std::string read_file_text(const std::filesystem::path &path) {
  std::ifstream file(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(file),
          std::istreambuf_iterator<char>()};
}

struct SessionProcessResult final {
  int exit_code = -1;
  std::vector<json::JsonValue> frames;
  bool prepare_ran = false;
  std::uint32_t observed_open_limit = 0U;
  std::string report_text;
};

[[nodiscard]] std::string make_session_train_request(
    bool cyclic, const SourceBindingFixture &fixture,
    std::uint32_t declared_step_count, std::string_view control_override = {},
    bool repeated_pair = false, bool write_control_file = true) {
  json::JsonValue::Array inputs;
  kamerton::test::ordinary_session_support::append_synthetic_step_pair(
      inputs, 0U, '1', '2');
  kamerton::test::ordinary_session_support::append_synthetic_step_pair(
      inputs, 1U, repeated_pair ? '1' : '3', repeated_pair ? '2' : '4');
  if (cyclic) {
    const std::string control_text =
        control_override.empty()
            ? (R"({"schema":"kamerton.train-sequence-control/v1","step_count":)" +
               std::to_string(declared_step_count) + "}")
            : std::string(control_override);
    const auto raw = bytes_of(control_text);
    const kamerton::artifacts::ArtifactPayload control(
        protocol::OutputDeclaration(
            "train_sequence_control", "kamerton:engine_protocol:1.0",
            "application/json", "inputs/train_sequence_control"),
        std::vector<std::byte>(raw.begin(), raw.end()));
    if (write_control_file) {
      fixture.write("inputs/train_sequence_control", control.bytes());
    }
    inputs.push_back(protocol::artifact_reference_json(
        {control.reference().name(), control.reference().contract_id(),
         control.reference().media_type(), control.reference().path(),
         control.reference().byte_count(), control.reference().sha256()}));
  }
  auto doc = json::parse_protocol_json(bytes_of(
      R"({"allow_substitution":false,"configuration":{},"contract_id":"kamerton:engine_protocol:1.0","expected_outputs":[],"inputs":[],"output_directory":"outputs","request_id":"session_train_test","requested_execution":{"accumulation_dtype":"fp32","backend_id":"none","compute_dtype":"fp32","configuration_id":"none","device_id":"none","engine_id":"none","master_dtype":"fp32","materialization_permission":"forbid","provider_id":"none","storage_dtype":"fp32","target_id":"none"},"verb":"train"})"));
  kamerton::test::mutable_field(doc, "inputs").storage = std::move(inputs);
  const auto canonical = json::canonicalize_protocol_json(doc);
  std::string out;
  out.reserve(canonical.size());
  for (const auto byte : canonical) {
    out.push_back(static_cast<char>(std::to_integer<unsigned char>(byte)));
  }
  return out;
}

[[nodiscard]] SessionProcessResult run_forked_train_session(
    bool cyclic, std::uint32_t declared_step_count,
    std::uint32_t open_work_limit, std::span<const std::string_view> commands,
    std::string_view control_override = {}, bool repeated_pair = false,
    bool write_control_file = true) {
  SourceBindingFixture fixture("kamerton-session-train-process");
  const auto &root = fixture.root();
  const auto ref_json = bytes_to_string(fixture.retain(fixture.carrier()));
  const auto request_json = make_session_train_request(
      cyclic, fixture, declared_step_count, control_override, repeated_pair,
      write_control_file);
  MemorySessionChannel wire_in;
  wire_in.control(
      R"({"kind":"open","request":)" + request_json +
      R"(,"sequence":0,"session_id":"0123456789abcdef0123456789abcdef","session_work_limit":)" +
      std::to_string(open_work_limit) + "}");
  for (const auto command : commands) {
    wire_in.control(command);
  }
  const auto pipe_outcome =
      run_session_over_pipes(root, ref_json, wire_in.input, [&]() {
        std::uint64_t completed = 0U;
        const std::array<std::string_view, 4U> args{
            "train", "--session", "--report", "outputs/report.json"};
        return session::run_session_process(
            args,
            session::SessionProcessCallbacks{
                .source = fixture.compiled(),
                .prepare =
                    [&](const protocol::RunnerRequest &,
                        const kamerton::artifacts::PublicationPlan &,
                        const std::filesystem::path &,
                        kamerton::runner::TrainSchedule train_schedule) {
                      const auto observed =
                          train_schedule.is_cyclic()
                              ? train_schedule.cyclic_schedule().step_limit()
                              : declared_step_count;
                      fixture.write("prepare-ran",
                                    bytes_of(std::to_string(observed)));
                      return declared_step_count;
                    },
                .run =
                    [&](const protocol::RunnerRequest &,
                        const kamerton::artifacts::PublicationPlan &,
                        std::uint32_t count) {
                      completed += count;
                      return completed;
                    },
                .finish =
                    [&](const protocol::RunnerRequest &,
                        const kamerton::artifacts::PublicationPlan &) {
                      fixture.write("outputs/report.json",
                                    bytes_of(R"({"status":"success"})"));
                    },
                .publish_control_failure =
                    [&](const protocol::RunnerRequest &,
                        const kamerton::artifacts::PublicationPlan &,
                        std::uint8_t exit_code, std::string_view reason_code,
                        std::string_view message) {
                      const std::string text =
                          R"({"exit_code":)" + std::to_string(exit_code) +
                          R"(,"message":")" + std::string(message) +
                          R"(","reason_code":")" + std::string(reason_code) +
                          R"(","status":"failed"})";
                      fixture.write("outputs/report.json", bytes_of(text));
                    },
            });
      });
  MemorySessionChannel wire_out;
  wire_out.input = pipe_outcome.stdout_bytes;
  SessionProcessResult result;
  result.exit_code = pipe_outcome.exit_code;
  while (wire_out.position < wire_out.input.size()) {
    result.frames.push_back(
        json::parse_protocol_json(session::read_frame(wire_out)));
  }
  result.prepare_ran = std::filesystem::exists(root / "prepare-ran");
  if (result.prepare_ran) {
    result.observed_open_limit = static_cast<std::uint32_t>(
        std::stoul(read_file_text(root / "prepare-ran")));
  }
  if (std::filesystem::exists(root / "outputs/report.json")) {
    result.report_text = read_file_text(root / "outputs/report.json");
  }
  return result;
}
} // namespace

TEST_CASE("Should isolate library stdout when the native family pipe channels "
          "are captured") {
  // Given: separate small native pipes for protocol and provider diagnostics.
  std::array<int, 2U> protocol{}, diagnostics{};
  REQUIRE(::pipe(protocol.data()) == 0);
  REQUIRE(::pipe(diagnostics.data()) == 0);
  // The child owns only its own diagnostics, not the test runner's buffered
  // banner. Production still redirects before flushing any native output.
  REQUIRE(std::fflush(stdout) == 0);
  REQUIRE(std::fflush(stderr) == 0);
  const auto child = ::fork();
  REQUIRE(child >= 0);
  if (child == 0) {
    static_cast<void>(::close(protocol[0U]));
    static_cast<void>(::close(diagnostics[0U]));
    if (::dup2(protocol[1U], STDOUT_FILENO) < 0 ||
        ::dup2(diagnostics[1U], STDERR_FILENO) < 0) {
      ::_exit(4);
    }
    static_cast<void>(::close(protocol[1U]));
    static_cast<void>(::close(diagnostics[1U]));
    try {
      // When: the adapter captures channels before an actual native stdout
      // write.
      kamerton::runner::ordinary_session::ProcessSessionChannel channel;
      std::puts("provider diagnostic");
      if (std::fflush(stdout) != 0) {
        ::_exit(4);
      }
      constexpr std::string_view response = "protocol response";
      channel.write(std::as_bytes(std::span(response.data(), response.size())));
    } catch (const std::exception &) {
      ::_exit(4);
    }
    ::_exit(0);
  }
  static_cast<void>(::close(protocol[1U]));
  static_cast<void>(::close(diagnostics[1U]));
  const auto response = read_pipe(protocol[0U]);
  const auto diagnostic = read_pipe(diagnostics[0U]);
  static_cast<void>(::close(protocol[0U]));
  static_cast<void>(::close(diagnostics[0U]));
  // Then: the captured response descriptor has no provider bytes or lost
  // suffix.
  CHECK(reap_child_exit_code(child) == 0);
  CHECK(response == "protocol response");
  CHECK(diagnostic == "provider diagnostic\n");
}

TEST_CASE("Should refuse cyclic train session pre-load when OPEN work limit "
          "differs from train_sequence_control step_count") {
  // Given: a cyclic train request whose train_sequence_control declares
  // step_count=7, with NO tensor or state files on disk, opened with
  // session_work_limit=5.
  const std::array<std::string_view, 0U> commands{};
  // When: run_session_process executes the session handshake in an isolated
  // child process.
  const auto result = run_forked_train_session(true, 7U, 5U, commands);
  // Then: preflight refuses with exit 2 and the exact work-limit mismatch
  // message before callbacks.prepare is ever invoked.
  CHECK(result.exit_code == 2);
  CHECK_FALSE(result.prepare_ran);
  CHECK(result.frames.empty());
  CHECK(result.report_text.contains("ordinary_session_control_failed"));
  CHECK(result.report_text.contains(
      "OPEN work limit differs from its ordinary request prefix"));
}

TEST_CASE("Should admit early FINISH for cyclic train and refuse early FINISH "
          "for fixed-horizon train when run_session_process serves a prefix") {
  // Given: identical RUN(2) + FINISH commands against L=7 cyclic train and
  // fixed-horizon L=3 train sessions.
  const std::array<std::string_view, 2U> commands{
      R"({"kind":"run","sequence":1,"work_count":2})",
      R"({"kind":"finish","sequence":2})",
  };
  // When: run_session_process executes both transcripts through real pipes.
  const auto cyclic = run_forked_train_session(true, 7U, 7U, commands);
  const auto fixed = run_forked_train_session(false, 3U, 3U, commands);
  // Then: cyclic train commits cleanly with completed_total_work=2 and passes
  // the preflight-authenticated cyclic TrainSchedule to prepare, while
  // fixed-horizon train refuses early FINISH with exit 2.
  CHECK(cyclic.exit_code == 0);
  CHECK(cyclic.prepare_ran);
  CHECK(cyclic.observed_open_limit == 7U);
  REQUIRE(cyclic.frames.size() == 3U);
  const auto &finished =
      std::get<json::JsonObject>(cyclic.frames.back().storage);
  CHECK(session::detail::text(finished, "kind") == "finished");
  CHECK(session::detail::integer(finished, "completed_total_work") == 2U);

  CHECK(fixed.exit_code == 2);
  CHECK(fixed.prepare_ran);
  CHECK(fixed.frames.size() == 2U);
  CHECK(fixed.report_text.contains("ordinary_session_control_failed"));
  CHECK(
      fixed.report_text.contains("FINISH precedes the complete declared work"));
}

TEST_CASE("Should refuse malformed cyclic control before prepare when step "
          "tensors are absent") {
  // Given: cyclic requests with malformed train_sequence_control payloads and
  // no tensor files on disk (step_count < K and wrong schema).
  const std::array<std::string_view, 0U> commands{};
  // When: run_session_process prefights each cyclic request.
  const auto below_k = run_forked_train_session(
      true, 1U, 1U, commands,
      R"({"schema":"kamerton.train-sequence-control/v1","step_count":1})");
  const auto wrong_schema = run_forked_train_session(
      true, 7U, 7U, commands,
      R"({"schema":"kamerton.forward-sequence-control/v1","step_count":7})");
  // Then: both refuse pre-load with exit 2 and exact contract messages before
  // prepare is ever invoked.
  CHECK(below_k.exit_code == 2);
  CHECK_FALSE(below_k.prepare_ran);
  CHECK(below_k.frames.empty());
  CHECK(below_k.report_text.contains(
      "train control requires canonical integer K <= step_count <= "
      "2147483647"));

  CHECK(wrong_schema.exit_code == 2);
  CHECK_FALSE(wrong_schema.prepare_ran);
  CHECK(wrong_schema.frames.empty());
  CHECK(
      wrong_schema.report_text.contains("train control schema/count differs"));

  // Grammar-first preflight: bad step pairs plus a missing control file on disk
  // must refuse with exit 2 (grammar), never exit 4 (missing file).
  const auto bad_pairs_missing_control =
      run_forked_train_session(true, 7U, 7U, commands, {}, true, false);
  CHECK(bad_pairs_missing_control.exit_code == 2);
  CHECK_FALSE(bad_pairs_missing_control.prepare_ran);
  CHECK(bad_pairs_missing_control.frames.empty());
  CHECK(bad_pairs_missing_control.report_text.contains(
      "train sequence requires distinct (input, target) pair identities"));
}
