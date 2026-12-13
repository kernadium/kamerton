#include "doctest/doctest.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "../../../../test/runner/shared_ordinary_session_test_support.hpp"
#include "../../../source/runner/ordinary_session_process.hpp"
#include "../../../source/runner/runner_internal.hpp"
#include "../../../source/runner/training/train_internal.hpp"
#include "../process_test_support.hpp"
#include "kamerton/artifacts/filesystem.hpp"
#include "kamerton/hip/runner/process.hpp"
#include "producer_build.hpp"
#include "train_test_support.hpp"

namespace {
namespace protocol = kamerton::contracts::protocol;
namespace engine = kamerton::hip::engine;
namespace runner = kamerton::hip::runner;
namespace detail = kamerton::hip::runner::detail;
namespace process = kamerton::hip::runner::process_test_support;
namespace session_support = kamerton::test::ordinary_session_support;
namespace support = kamerton::hip::runner::test_support;
namespace training = kamerton::hip::runner::train_step_test_support;
namespace train = kamerton::hip::runner::train_test_support;

[[nodiscard]] kamerton::artifacts::ArtifactPayload
control_payload(std::string_view json_text) {
  const auto raw = support::bytes(json_text);
  const std::vector<std::byte> payload(raw.begin(), raw.end());
  return process::json_input("train_sequence_control",
                             "kamerton:engine_protocol:1.0", payload);
}

[[nodiscard]] kamerton::artifacts::ArtifactPayload
control_payload_count(std::uint32_t step_count) {
  return control_payload(
      R"({"schema":"kamerton.train-sequence-control/v1","step_count":)" +
      std::to_string(step_count) + "}");
}

struct CyclicTrainCase final {
  std::string request_text;
  protocol::RunnerRequest request;
  std::vector<kamerton::artifacts::ArtifactPayload> inputs;
};

[[nodiscard]] std::string text_of(std::span<const std::byte> data) {
  std::string out;
  out.reserve(data.size());
  for (const auto byte : data) {
    out.push_back(static_cast<char>(std::to_integer<unsigned char>(byte)));
  }
  return out;
}

[[nodiscard]] CyclicTrainCase cyclic_train_request_and_inputs(
    std::uint32_t step_count, std::size_t pair_count = 2U,
    bool repeated_pair = false, std::uint32_t width = 16U) {
  const training::TrainingCase row{.bf16 = true,
                                   .loss = "mean_squared_error",
                                   .optimizer = "adamw32",
                                   .width = width};
  const auto fixture = train::train_fixture(row, pair_count);
  auto inputs = train::request_inputs(fixture);
  if (repeated_pair && pair_count >= 2U) {
    const auto &first_in = fixture.steps.at(0U).bytes();
    const auto &first_tgt = fixture.steps.at(1U).bytes();
    inputs.at(inputs.size() - 2U) = process::tensor_input(
        train::step_role(pair_count - 1U, "input"),
        std::vector<std::byte>(first_in.begin(), first_in.end()));
    inputs.at(inputs.size() - 1U) = process::tensor_input(
        train::step_role(pair_count - 1U, "target"),
        std::vector<std::byte>(first_tgt.begin(), first_tgt.end()));
  }
  inputs.push_back(control_payload_count(step_count));
  auto text = train::train_request(fixture, row.bf16, inputs);
  auto parsed = protocol::parse_request(support::bytes(text));
  return {.request_text = std::move(text),
          .request = std::move(parsed),
          .inputs = std::move(inputs)};
}

TEST_CASE("Should refuse train_sequence_control pre-load when one-shot train "
          "receives a cyclic request") {
  // Given: a valid cyclic train request written to disk with NO tensor or
  // state files present, so any pre-refusal I/O would exit 4 instead of 2.
  const auto train_case = cyclic_train_request_and_inputs(7U);
  const auto admitted = detail::admit_configuration(train_case.request);
  const auto directory = process::case_directory("cyclic-train-oneshot-refuse");
  const auto request_path = directory / "request.json";
  const auto report_path = directory / "outputs/report.json";
  process::write_fixture(request_path, support::bytes(train_case.request_text));
  const auto request_str = request_path.string();
  const auto report_str = report_path.string();
  const std::array<std::string_view, 5U> arguments{
      "train", "--request", request_str, "--report", report_str};
  // When: native one-shot validation and the one-shot CLI process evaluate it.
  // Then: both refuse pre-load as usage (exit 2) without reading absent files.
  CHECK_THROWS_WITH_AS(
      detail::validate_train_shape(
          train_case.request, admitted,
          kamerton::runner::TrainInvocationMode::one_shot),
      "train_sequence_control is permitted only in ordinary train sessions",
      runner::RunnerError);
  CHECK(runner::run_process(arguments) == 2);
  const auto report =
      kamerton::artifacts::read_bounded_file(report_path, 65536U);
  const auto text = text_of(report);
  CHECK(text.contains("\"status\":\"usage_or_configuration_error\""));
  CHECK(text.contains("train_sequence_control is permitted only in ordinary "
                      "train sessions"));
}

TEST_CASE("Should admit distinct cyclic train inventories and refuse repeated "
          "pairs when session mode validates") {
  // Given: a distinct K=2 cyclic request and a repeated-pair mutation.
  const auto valid = cyclic_train_request_and_inputs(7U, 2U, false);
  const auto repeated = cyclic_train_request_and_inputs(7U, 2U, true);
  const auto admitted = detail::admit_configuration(valid.request);
  // When: session-mode validation inspects both requests.
  // Then: the distinct inventory passes and the repeated pair throws usage.
  CHECK_NOTHROW(detail::validate_train_shape(
      valid.request, admitted, kamerton::runner::TrainInvocationMode::session));
  CHECK(kamerton::runner::admit_train_sequence_pairs(valid.request) == 2U);
  CHECK_NOTHROW(detail::validate_train_shape(
      repeated.request, admitted,
      kamerton::runner::TrainInvocationMode::session));
  CHECK_THROWS_WITH_AS(
      static_cast<void>(
          kamerton::runner::admit_train_sequence_pairs(repeated.request)),
      "train sequence requires distinct (input, target) pair identities",
      runner::RunnerError);
}

TEST_CASE("Should prefer grammar and width refusals over corrupted or missing "
          "input files when cyclic train admission precedes I/O") {
  // Given: (1) one-shot cyclic train with corrupted parameters on disk,
  // (2) session cyclic train with repeated pairs + corrupted parameters,
  // (3) session cyclic train with repeated pairs + missing control file,
  // and (4) session cyclic train with width 4 (< 8) + corrupted parameters.
  const auto valid = cyclic_train_request_and_inputs(7U, 2U, false, 16U);
  const auto repeated = cyclic_train_request_and_inputs(7U, 2U, true, 16U);
  const auto narrow = cyclic_train_request_and_inputs(7U, 2U, false, 4U);
  auto write_corrupted_dir = [](std::string_view label,
                                const CyclicTrainCase &tc,
                                bool write_control = true) {
    const auto dir = process::case_directory(label);
    process::write_fixture(dir / "request.json",
                           support::bytes(tc.request_text));
    for (const auto &input : tc.inputs) {
      if (!write_control &&
          input.reference().name() == protocol::train_sequence_control_role) {
        continue;
      }
      std::vector<std::byte> payload(input.bytes().begin(),
                                     input.bytes().end());
      if (input.reference().name() == "parameters") {
        payload.front() ^= std::byte{0xFFU};
      }
      process::write_fixture(dir / input.reference().path(), payload);
    }
    return dir;
  };
  const auto oneshot_dir =
      write_corrupted_dir("cyclic-precedence-oneshot", valid);
  const auto repeated_dir =
      write_corrupted_dir("cyclic-precedence-repeated", repeated, true);
  const auto missing_ctrl_dir =
      write_corrupted_dir("cyclic-precedence-missing-ctrl", repeated, false);
  const auto narrow_dir =
      write_corrupted_dir("cyclic-precedence-narrow", narrow, true);
  const auto req_str = (oneshot_dir / "request.json").string();
  const auto rep_str = (oneshot_dir / "outputs/report.json").string();
  const std::array<std::string_view, 5U> oneshot_args{
      "train", "--request", req_str, "--report", rep_str};
  auto run_hip_session_open = [](const std::filesystem::path &root,
                                 std::string_view request_text,
                                 std::uint32_t open_limit) {
    const auto source_ref =
        session_support::write_compiled_source_binding_reference(
            root, detail::build::tree, detail::build::roots);
    session_support::MemorySessionChannel wire_in;
    wire_in.control(
        R"({"kind":"open","request":)" + std::string(request_text) +
        R"(,"sequence":0,"session_id":"0123456789abcdef0123456789abcdef","session_work_limit":)" +
        std::to_string(open_limit) + "}");
    return session_support::run_session_over_pipes(
        root, source_ref, wire_in.input, []() {
          const std::array<std::string_view, 4U> args{
              "train", "--session", "--report", "outputs/report.json"};
          return runner::run_process(args, std::nullopt);
        });
  };

  // When: one-shot run_process, real HIP session pipes, and session input
  // admission validate each invalid request against corrupted or missing files.
  const int oneshot_exit = runner::run_process(oneshot_args);
  const auto repeated_pipe =
      run_hip_session_open(repeated_dir, repeated.request_text, 7U);
  const auto missing_ctrl_pipe =
      run_hip_session_open(missing_ctrl_dir, repeated.request_text, 7U);
  const auto narrow_schedule = kamerton::runner::TrainSchedule::cyclic_session(
      kamerton::runner::admit_cyclic_train_schedule(
          narrow.request, [&](const protocol::ArtifactReference &) {
            return narrow.inputs.back();
          }));
  // Then: every grammar/width admission failure beats corrupted or missing
  // files (exit 2, zero stdout/READY frame).
  CHECK(oneshot_exit == 2);
  CHECK(text_of(kamerton::artifacts::read_bounded_file(
                    oneshot_dir / "outputs/report.json", 65536U))
            .contains("train_sequence_control is permitted only in ordinary "
                      "train sessions"));
  CHECK(repeated_pipe.exit_code == 2);
  CHECK(repeated_pipe.stdout_bytes.empty());
  CHECK(text_of(kamerton::artifacts::read_bounded_file(
                    repeated_dir / "outputs/report.json", 65536U))
            .contains("train sequence requires distinct (input, target) pair "
                      "identities"));
  CHECK(missing_ctrl_pipe.exit_code == 2);
  CHECK(missing_ctrl_pipe.stdout_bytes.empty());
  CHECK(text_of(kamerton::artifacts::read_bounded_file(
                    missing_ctrl_dir / "outputs/report.json", 65536U))
            .contains("train sequence requires distinct (input, target) pair "
                      "identities"));
  CHECK_THROWS_WITH_AS(
      static_cast<void>(detail::read_process_inputs(
          narrow.request, narrow_dir, std::nullopt, narrow_schedule)),
      doctest::Contains(">= 8"), runner::RunnerError);
}

TEST_CASE("Should enforce pre-load K-pair host materialization bound before "
          "reading files when cyclic train session reads process inputs") {
  // Given: a K=15 distinct-pair cyclic train request whose combined base +
  // K-pair raw and decoded host footprint exceeds
  // training_materialization_bytes(cfg).host, with parameters bytes corrupted
  // on disk at the exact declared file length.
  const auto train_case = cyclic_train_request_and_inputs(30U, 15U, false, 16U);
  const auto admitted = detail::admit_configuration(train_case.request);
  const auto base_host = detail::training_materialization_bytes(admitted).host;
  const auto cyclic_host = kamerton::runner::cyclic_train_input_byte_sum(
      train_case.request, admitted,
      {.pair_count = 15U, .base_host_bytes = base_host});
  REQUIRE(cyclic_host > base_host);

  const auto fail_dir =
      process::case_directory("cyclic-train-kpair-bound-refuse");
  for (const auto &input : train_case.inputs) {
    if (input.reference().name() == "parameters") {
      std::vector<std::byte> corrupted(input.bytes().begin(),
                                       input.bytes().end());
      corrupted.front() ^= std::byte{0xFFU};
      process::write_fixture(fail_dir / input.reference().path(), corrupted);
    } else {
      process::write_fixture(fail_dir / input.reference().path(),
                             input.bytes());
    }
  }
  const engine::capacity::MaterializationLimit tight_limit{
      .bytes = base_host + 1U,
      .source = "test:cyclic_kpair_tight_bound",
  };
  const auto cyclic_schedule = kamerton::runner::TrainSchedule::cyclic_session(
      kamerton::runner::admit_cyclic_train_schedule(
          train_case.request, [&](const protocol::ArtifactReference &) {
            return train_case.inputs.back();
          }));
  // When: read_process_inputs checks capacity under a limit that allows the
  // base model/optimizer state but not the K-pair footprint.
  // Then: it refuses with RunnerErrorCode::invalid_operation_shape BEFORE
  // reading or authenticating the corrupted parameters payload, and succeeds
  // at exact capacity when all files are authentic.
  CHECK_THROWS_WITH_AS(
      static_cast<void>(detail::read_process_inputs(
          train_case.request, fail_dir, tight_limit, cyclic_schedule)),
      "ordinary cyclic train input pairs exceed the host resource bound",
      runner::RunnerError);

  const auto pass_dir =
      process::case_directory("cyclic-train-kpair-bound-admit");
  for (const auto &input : train_case.inputs) {
    process::write_fixture(pass_dir / input.reference().path(), input.bytes());
  }
  const engine::capacity::MaterializationLimit exact_limit{
      .bytes = cyclic_host,
      .source = "test:cyclic_kpair_exact_bound",
  };
  const auto loaded = detail::read_process_inputs(train_case.request, pass_dir,
                                                  exact_limit, cyclic_schedule);
  CHECK(loaded.size() == train_case.inputs.size());
}

} // namespace
