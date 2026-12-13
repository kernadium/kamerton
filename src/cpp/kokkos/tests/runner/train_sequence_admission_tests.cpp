#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <Kokkos_Core.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../../../test/protocol_json_test_support.hpp"
#include "../../../test/runner/shared_ordinary_session_test_support.hpp"
#include "../../source/runner/ordinary_session_process.hpp"
#include "../../source/runner/training/training_request.hpp"
#include "kamerton/artifacts/filesystem.hpp"
#include "kamerton/contracts/protocol/train_sequence.hpp"
#include "kamerton/kokkos/runner/dispatch.hpp"
#include "kamerton/kokkos/runner/process.hpp"
#include "kamerton/kokkos/runner/runner_error.hpp"
#include "kamerton/runner/ordinary_session.hpp"
#include "process_fixture_support.hpp"
#include "producer_build.hpp"

namespace {
namespace fixture = kamerton::kokkos::runner::process_fixture;
namespace runner = kamerton::kokkos::runner;
namespace protocol = kamerton::contracts::protocol;
namespace wire = protocol::detail;
namespace session = kamerton::runner::ordinary_session;
namespace session_support = kamerton::test::ordinary_session_support;

wire::JsonValue train_configuration() {
  return fixture::current_configuration(
      fixture::configuration::NumericDataType::fp32,
      fixture::configuration::OptimizerVariant::adamw32, true);
}

struct CyclicTrainDocumentOptions final {
  std::string_view control_text;
  std::size_t pair_count = 2U;
  bool repeated_pair = false;
  std::string_view verb = "train";
  std::string_view control_contract = protocol::engine_protocol_contract_id;
  std::string_view control_media = "application/json";
};

struct BuiltCyclicDocument final {
  wire::JsonValue document;
  std::vector<kamerton::artifacts::ArtifactPayload> inputs;
};

BuiltCyclicDocument
build_cyclic_train_document(const CyclicTrainDocumentOptions &options) {
  auto document = fixture::json(
      R"({"allow_substitution":false,"configuration":{},"contract_id":"kamerton:engine_protocol:1.0","expected_outputs":[],"inputs":[],"output_directory":"outputs","request_id":"kokkos_cyclic_train_admission","requested_execution":{},"verb":"train"})");
  fixture::replace(document, "verb", {.storage = std::string(options.verb)});
  fixture::replace(document, "configuration", train_configuration());
  fixture::replace(
      document, "requested_execution",
      fixture::execution(fixture::configuration::NumericDataType::fp32));
  const std::vector<std::byte> control_bytes(
      session_support::bytes_of(options.control_text).begin(),
      session_support::bytes_of(options.control_text).end());
  const kamerton::artifacts::ArtifactPayload control_payload(
      protocol::OutputDeclaration(
          std::string(protocol::train_sequence_control_role),
          std::string(options.control_contract),
          std::string(options.control_media), "inputs/train_sequence_control"),
      control_bytes);
  std::vector<kamerton::artifacts::ArtifactPayload> inputs{
      fixture::scalar("parameters", 1.0F),
      fixture::control("optimizer_state", R"({"placeholder":true})"),
      fixture::scalar("optimizer_state_tensorpack", 0.0F),
      fixture::control("neuron_reset_ledger", R"({"entries":[]})"),
      fixture::control("initialization_record", R"({"placeholder":true})"),
      fixture::control("freeze_selection", R"({"frozen_cohort_ordinals":[]})"),
      control_payload,
  };
  for (std::size_t index = 0U; index < options.pair_count; ++index) {
    const std::string digits = std::to_string(index);
    const std::string ord =
        std::string(8U - std::min<std::size_t>(digits.size(), 8U), '0') +
        digits;
    const bool duplicate = options.repeated_pair && index == 1U;
    const float in_val =
        duplicate ? 0.25F : (0.25F + static_cast<float>(index));
    const float tgt_val = duplicate ? 0.5F : (0.5F - static_cast<float>(index));
    inputs.push_back(fixture::scalar("step_" + ord + "_input", in_val));
    inputs.push_back(fixture::scalar("step_" + ord + "_target", tgt_val));
  }
  constexpr std::array<std::string_view, 4U> output_names{
      "next_parameters",
      "next_optimizer_state",
      "next_optimizer_state_tensorpack",
      "next_neuron_reset_ledger",
  };
  fixture::replace(document, "inputs",
                   {.storage = fixture::input_reference_rows(inputs)});
  fixture::replace(document, "expected_outputs",
                   {.storage = fixture::expected_output_rows(output_names)});
  return {.document = std::move(document), .inputs = std::move(inputs)};
}

struct SessionPipeOutcome final {
  int exit_code = -1;
  std::vector<std::byte> stdout_bytes;
  wire::JsonValue report;
};

struct SessionPreflightOptions final {
  std::string_view control_bytes;
  std::uint32_t open_work_limit = 0U;
  bool write_control_file = true;
  bool write_corrupted_parameters = false;
};

SessionPipeOutcome
run_kokkos_session_preflight(const wire::JsonValue &document,
                             const SessionPreflightOptions &options) {
  const auto root = fixture::process::case_directory("kokkos-cyclic-session");
  std::filesystem::create_directory(root / "inputs");
  if (options.write_control_file) {
    fixture::process::write_fixture(
        root / "inputs/train_sequence_control",
        session_support::bytes_of(options.control_bytes));
  }
  if (options.write_corrupted_parameters) {
    fixture::process::write_fixture(
        root / "inputs/parameters",
        session_support::bytes_of("corrupted-not-a-tensorpack"));
  }
  const auto source_ref =
      session_support::write_compiled_source_binding_reference(
          root, runner::detail::build::tree, runner::detail::build::roots);
  const auto req_text = session_support::bytes_to_string(
      wire::canonicalize_protocol_json(document));
  session_support::MemorySessionChannel wire_in;
  wire_in.control(
      R"({"kind":"open","request":)" + req_text +
      R"(,"sequence":0,"session_id":"0123456789abcdef0123456789abcdef","session_work_limit":)" +
      std::to_string(options.open_work_limit) + "}");
  const auto pipe_outcome = session_support::run_session_over_pipes(
      root, source_ref, wire_in.input, []() {
        const std::array<std::string_view, 4U> args{
            "train", "--session", "--report", "outputs/report.json"};
        const int rc = runner::run_process("kamerton-engine-cpp_kokkos", args);
        if (Kokkos::is_initialized() || Kokkos::is_finalized()) {
          return 97;
        }
        return rc;
      });
  const auto report_bytes = kamerton::artifacts::read_bounded_file(
      root / "outputs/report.json", fixture::maximum_fixture_bytes);
  return {
      .exit_code = pipe_outcome.exit_code,
      .stdout_bytes = pipe_outcome.stdout_bytes,
      .report = wire::parse_protocol_json(report_bytes),
  };
}

constexpr std::string_view valid_control =
    R"({"schema":"kamerton.train-sequence-control/v1","step_count":6})";

TEST_CASE("Should refuse train_sequence_control pre-load when one-shot Kokkos "
          "train runs") {
  // Given: a cyclic train request whose tensor files are absent on disk and an
  // uninitialized Kokkos runtime.
  REQUIRE_FALSE(Kokkos::is_initialized());
  REQUIRE_FALSE(Kokkos::is_finalized());
  const auto built =
      build_cyclic_train_document({.control_text = valid_control});
  const auto bytes = wire::canonicalize_protocol_json(built.document);
  const auto request = protocol::parse_request(bytes);
  const auto admitted = runner::admit_configuration(request);
  // When: one-shot admission and the file process entry execute.
  CHECK_THROWS_WITH_AS(
      runner::detail::validate_training_request(request, admitted),
      "train_sequence_control is permitted only in ordinary train sessions",
      runner::RunnerError);
  const auto directory =
      fixture::process::case_directory("kokkos-one-shot-cyclic");
  fixture::process::write_fixture(directory / "request.json", bytes);
  const auto request_path = (directory / "request.json").string();
  const auto report_path = (directory / "outputs/report.json").string();
  const std::array<std::string_view, 5U> args{
      "train", "--request", request_path, "--report", report_path};
  const int exit_code = runner::run_process("kamerton-engine-cpp_kokkos", args);
  // Then: one-shot refuses with exit 2 and invalid_operation_shape before I/O
  // or Kokkos initialization.
  CHECK(exit_code == 2);
  CHECK_FALSE(Kokkos::is_initialized());
  CHECK_FALSE(Kokkos::is_finalized());
  const auto report =
      wire::parse_protocol_json(kamerton::artifacts::read_bounded_file(
          report_path, fixture::maximum_fixture_bytes));
  fixture::require_report_error(
      report, "invalid_operation_shape",
      "train_sequence_control is permitted only in ordinary train sessions");
}

TEST_CASE("Should admit distinct cyclic train inventories and refuse malformed "
          "roles when Kokkos session validates") {
  // Given: a valid distinct K=2 cyclic train request plus repeated-pair,
  // wrong-contract, and non-train verb mutations.
  const auto valid_doc =
      build_cyclic_train_document({.control_text = valid_control}).document;
  const auto valid_req =
      protocol::parse_request(wire::canonicalize_protocol_json(valid_doc));
  const auto valid_cfg = runner::admit_configuration(valid_req);
  const auto repeated_doc =
      build_cyclic_train_document(
          {.control_text = valid_control, .repeated_pair = true})
          .document;
  const auto repeated_req =
      protocol::parse_request(wire::canonicalize_protocol_json(repeated_doc));
  const auto bad_media_doc =
      build_cyclic_train_document({
                                      .control_text = valid_control,
                                      .control_media = "text/plain",
                                  })
          .document;
  const auto bad_media_req =
      protocol::parse_request(wire::canonicalize_protocol_json(bad_media_doc));
  const auto non_train_doc =
      build_cyclic_train_document({
                                      .control_text = valid_control,
                                      .verb = "train-step",
                                  })
          .document;
  const auto non_train_req =
      protocol::parse_request(wire::canonicalize_protocol_json(non_train_doc));
  // When: session validation inspects the valid request and each mutation.
  // Then: the valid inventory passes while every mutation throws RunnerError
  // with its exact refusal reason.
  CHECK_NOTHROW(runner::detail::validate_training_shape(
      valid_req, valid_cfg, kamerton::runner::TrainInvocationMode::session));
  CHECK(kamerton::runner::admit_train_sequence_pairs(valid_req) == 2U);
  CHECK_THROWS_WITH_AS(
      static_cast<void>(
          kamerton::runner::admit_train_sequence_pairs(repeated_req)),
      "train sequence requires distinct (input, target) pair identities",
      kamerton::runner::RunnerError);
  CHECK_THROWS_WITH_AS(
      runner::detail::validate_training_shape(
          bad_media_req, runner::admit_configuration(bad_media_req),
          kamerton::runner::TrainInvocationMode::session),
      "training artifact format differs from its configured role",
      runner::RunnerError);
  CHECK_THROWS_WITH_AS(runner::detail::validate_training_shape(
                           non_train_req,
                           runner::admit_configuration(non_train_req),
                           kamerton::runner::TrainInvocationMode::session),
                       "training input inventory contains an unexpected role",
                       runner::RunnerError);
}

TEST_CASE(
    "Should prefer grammar refusal and pre-load K-pair byte bound over "
    "corrupted on-disk tensors when Kokkos session reads process inputs") {
  // Given: (1) a repeated-pair cyclic request and (2) a K=15 cyclic request
  // backed by a corrupted parameters file on disk.
  REQUIRE_FALSE(Kokkos::is_initialized());
  REQUIRE_FALSE(Kokkos::is_finalized());
  const auto repeated_doc =
      build_cyclic_train_document(
          {.control_text = valid_control, .repeated_pair = true})
          .document;
  const auto repeated_req =
      protocol::parse_request(wire::canonicalize_protocol_json(repeated_doc));
  bool control_loaded = false;
  // When: cyclic schedule admission validates pair grammar before loading the
  // control file or tensors.
  // Then: repeated-pair grammar refuses as RunnerError before any file read.
  CHECK_THROWS_WITH_AS(
      static_cast<void>(kamerton::runner::admit_cyclic_train_schedule(
          repeated_req,
          [&](const protocol::ArtifactReference &reference) {
            control_loaded = true;
            const auto raw = session_support::bytes_of(valid_control);
            return kamerton::artifacts::ArtifactPayload(
                reference, std::vector<std::byte>(raw.begin(), raw.end()));
          })),
      "train sequence requires distinct (input, target) pair identities",
      kamerton::runner::RunnerError);
  CHECK_FALSE(control_loaded);

  constexpr std::string_view large_control =
      R"({"schema":"kamerton.train-sequence-control/v1","step_count":30})";
  const auto large = build_cyclic_train_document({
      .control_text = large_control,
      .pair_count = 15U,
  });
  const auto large_req =
      protocol::parse_request(wire::canonicalize_protocol_json(large.document));
  const auto large_cfg = runner::admit_configuration(large_req);
  const auto admitted_schedule = kamerton::runner::admit_cyclic_train_schedule(
      large_req, [&](const protocol::ArtifactReference &reference) {
        const auto raw = session_support::bytes_of(large_control);
        return kamerton::artifacts::ArtifactPayload(
            reference, std::vector<std::byte>(raw.begin(), raw.end()));
      });
  const auto cyclic_schedule =
      kamerton::runner::TrainSchedule::cyclic_session(admitted_schedule);
  const auto required_bytes = kamerton::runner::cyclic_train_input_byte_sum(
      large_req, large_cfg,
      {
          .pair_count = admitted_schedule.pair_count(),
          .base_host_bytes =
              runner::detail::base_training_host_bytes(large_cfg),
      });
  const auto bound_dir =
      fixture::process::case_directory("kokkos-cyclic-kpair-bound");
  std::filesystem::create_directory(bound_dir / "inputs");
  for (const auto &item : large.inputs) {
    if (item.reference().name() == "parameters") {
      fixture::process::write_fixture(
          bound_dir / "inputs/parameters",
          session_support::bytes_of("corrupted-not-a-tensorpack"));
    } else {
      fixture::process::write_fixture(
          bound_dir / ("inputs/" + item.reference().name()), item.bytes());
    }
  }
  CHECK_THROWS_WITH_AS(
      static_cast<void>(runner::detail::read_process_inputs(
          large_req, large_cfg, bound_dir, cyclic_schedule,
          required_bytes - 1U)),
      "ordinary cyclic train input pairs exceed the host resource bound",
      runner::RunnerError);
  std::filesystem::remove(bound_dir / "inputs/parameters");
  fixture::process::write_fixture(bound_dir / "inputs/parameters",
                                  large.inputs.front().bytes());
  const auto loaded = runner::detail::read_process_inputs(
      large_req, large_cfg, bound_dir, cyclic_schedule, required_bytes);
  CHECK(loaded.size() == large.inputs.size());
  CHECK_FALSE(Kokkos::is_initialized());
  CHECK_FALSE(Kokkos::is_finalized());
}

TEST_CASE("Should refuse cyclic control and work-limit mismatches pre-READY "
          "when Kokkos session pipe opens") {
  // Given: authentic Kokkos source custody over real pipes with absent or
  // corrupted tensor files on disk.
  struct PreflightCase final {
    std::string_view label;
    std::string_view control;
    std::uint32_t open_limit;
    bool repeated_pair;
    bool write_control_file;
    bool corrupted_params;
    std::string_view expected_message;
  };
  const std::array cases{
      PreflightCase{
          .label = "open_limit_mismatch",
          .control = valid_control,
          .open_limit = 5U,
          .repeated_pair = false,
          .write_control_file = true,
          .corrupted_params = false,
          .expected_message =
              "OPEN work limit differs from its ordinary request prefix",
      },
      PreflightCase{
          .label = "step_count_below_k",
          .control =
              R"({"schema":"kamerton.train-sequence-control/v1","step_count":1})",
          .open_limit = 1U,
          .repeated_pair = false,
          .write_control_file = true,
          .corrupted_params = false,
          .expected_message = protocol::train_sequence_step_bounds_error,
      },
      PreflightCase{
          .label = "duplicate_key_control",
          .control =
              R"({"schema":"kamerton.train-sequence-control/v1","step_count":6,"step_count":6})",
          .open_limit = 6U,
          .repeated_pair = false,
          .write_control_file = true,
          .corrupted_params = false,
          .expected_message =
              "request object keys must be unique after decoding",
      },
      PreflightCase{
          .label = "repeated_pair_beats_corrupted_parameters",
          .control = valid_control,
          .open_limit = 6U,
          .repeated_pair = true,
          .write_control_file = true,
          .corrupted_params = true,
          .expected_message = "train sequence requires distinct (input, "
                              "target) pair identities",
      },
      PreflightCase{
          .label = "repeated_pair_beats_missing_control",
          .control = valid_control,
          .open_limit = 6U,
          .repeated_pair = true,
          .write_control_file = false,
          .corrupted_params = true,
          .expected_message = "train sequence requires distinct (input, "
                              "target) pair identities",
      },
  };
  for (const auto &entry : cases) {
    CAPTURE(entry.label);
    const auto doc =
        build_cyclic_train_document({
                                        .control_text = entry.control,
                                        .repeated_pair = entry.repeated_pair,
                                    })
            .document;
    // When: the Kokkos session process handles OPEN over pipes.
    const auto outcome = run_kokkos_session_preflight(
        doc, {
                 .control_bytes = entry.control,
                 .open_work_limit = entry.open_limit,
                 .write_control_file = entry.write_control_file,
                 .write_corrupted_parameters = entry.corrupted_params,
             });
    // Then: exit 2 control failure is committed with zero READY frame and the
    // exact refusal message before tensor I/O or Kokkos initialization.
    CHECK(outcome.exit_code == 2);
    CHECK(outcome.stdout_bytes.empty());
    fixture::require_report_error(outcome.report,
                                  "ordinary_session_control_failed",
                                  entry.expected_message);
  }
}

} // namespace
