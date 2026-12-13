#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <array>
#include <chrono>
#include <filesystem>
#include <ranges>
#include <set>
#include <string>
#include <string_view>

#include "kamerton/optimizer/representation/neuron_reset_artifact.hpp"
#include "process_fixture_support.hpp"

namespace fixture = kamerton::kokkos::runner::process_fixture;
namespace configuration = kamerton::configuration;

namespace wire = kamerton::contracts::protocol::detail;

namespace {

TEST_CASE("Should publish the actual cyclic tail when Kokkos load-once "
          "inference uses independent K and N") {
  // Given: ordinary authenticated weights and two distinct real input files.
  for (const auto dtype : {configuration::NumericDataType::fp32,
                           configuration::NumericDataType::bf16}) {
    CAPTURE(dtype);
    auto initialization = fixture::current_configuration(
        dtype, configuration::OptimizerVariant::adamw32, false);
    fixture::replace(initialization, "optimizer_configuration",
                     {.storage = nullptr});
    const std::array<std::string_view, 2U> init_outputs{
        "initial_parameters", "initialization_record"};
    const auto initial = fixture::run(
        "init", initialization,
        {fixture::control("initialization_input",
                          R"({"parameter_seed":"0x0000000000000123"})")},
        init_outputs);
    auto configured = wire::parse_protocol_json(
        wire::canonicalize_protocol_json(initialization));
    fixture::replace(configured, "workload_configuration",
                     fixture::json(R"({"batch_size":1,"loss_identity":null})"));
    const auto parameters = fixture::renamed(
        fixture::output(initial, "initial_parameters"), "parameters");
    const auto first = fixture::scalar("step_00000000_input", 0.75F);
    const auto second = fixture::scalar("step_00000001_input", -0.25F);
    const std::array<std::string_view, 1U> outputs{"output"};
    for (const auto count : {3U, 4U}) {
      CAPTURE(count);
      const auto control = fixture::control(
          "forward_sequence_control",
          "{\"forward_count\":" + std::to_string(count) +
              ",\"schema\":\"kamerton.forward-sequence-control/v1\"}");
      // When: the public executable consumes all N forwards, including a
      // partial cycle.
      const auto actual = fixture::run(
          "forward", configured, {parameters, control, second, first}, outputs);
      const auto last =
          fixture::scalar("input", count % 2U == 1U ? 0.75F : -0.25F);
      const auto expected =
          fixture::run("forward", configured, {parameters, last}, outputs);
      // Then: only the actual final output is published; no loss/cache/training
      // state.
      CHECK(std::ranges::equal(fixture::output(actual, "output").bytes(),
                               fixture::output(expected, "output").bytes()));
      REQUIRE(actual.outputs.size() == 1U);
      const auto report = wire::parse_protocol_json(actual.report);
      const auto &provenance = wire::require_object(
          wire::required(wire::require_object(report, "report"), "provenance",
                         "report"),
          "provenance");
      CHECK(wire::require_array(
                wire::required(provenance, "snapshots", "provenance"),
                "snapshots")
                .empty());
      CHECK(wire::require_array(
                wire::required(provenance, "train_steps", "provenance"),
                "train steps")
                .empty());
    }
    const auto bad_count = fixture::control(
        "forward_sequence_control",
        R"({"forward_count":1,"schema":"kamerton.forward-sequence-control/v1"})");
    // Independent N cannot be smaller than K; malformed work remains an
    // explicit refusal.
    static_cast<void>(fixture::run("forward", configured,
                                   {parameters, bad_count, first, second},
                                   outputs, 2));
  }
}

TEST_CASE("Should observe every admitted resident route when physical "
          "capabilities discovery executes") {
  // Given: the ordinary public process, not supplied capability observations.
  const std::array<std::string_view, 1U> outputs{"capability_evidence"};
  static_assert(fixture::process::process_exit_bound ==
                std::chrono::seconds{60});
  // The instrumented Debug invocation took 27.517331s solo; 120s provides
  // ~4x headroom for physical discovery under concurrent GPU test execution,
  // not a runtime guarantee.
  constexpr std::chrono::seconds discovery_bound{120};
  // When: real discovery runs each admitted supported route through its own
  // library owner.
  const auto actual = fixture::run("capabilities", fixture::json("{}"), {},
                                   outputs, 0, discovery_bound);
  const auto report = wire::parse_protocol_json(actual.report);
  const auto &capabilities = wire::require_object(
      wire::required(wire::require_object(report, "report"), "capabilities",
                     "report"),
      "capabilities");
  const auto &resident =
      wire::required(capabilities, "resident_forward_sequence", "capabilities");
  const auto evidence = wire::parse_protocol_json(
      fixture::output(actual, "capability_evidence").bytes());
  // Then: rows are unique and the evidence contains exactly the same
  // observations.
  CHECK(wire::canonicalize_protocol_json(resident) ==
        wire::canonicalize_protocol_json(
            wire::required(wire::require_object(evidence, "evidence"),
                           "resident_forward_sequence", "evidence")));
  const auto &rows = wire::require_array(resident, "resident");
  REQUIRE(rows.size() == 2U);
  std::set<std::string> dtypes;
  for (const auto &value : rows) {
    const auto &row = wire::require_object(value, "row");
    const auto execution = fixture::protocol::detail::parse_requested_execution(
        wire::required(row, "resolved_execution", "row"));
    CAPTURE(execution.data_types().compute);
    CHECK(dtypes.insert(execution.data_types().compute).second);
    CHECK(wire::require_string(wire::required(row, "status", "row"),
                               "status") == "implemented");
  }
  CHECK(dtypes == std::set<std::string>{"bf16", "fp32"});
  const auto &device_rows = wire::require_array(
      wire::required(capabilities, "device_rows", "capabilities"),
      "device_rows");
  REQUIRE(device_rows.size() == 1U);
  const auto &device_row = wire::require_object(device_rows.front(), "device");
  if (wire::require_string(wire::required(device_row, "backend_id", "device"),
                           "backend_id") == "kokkos_openmp") {
    const auto &topology = wire::require_object(
        wire::required(device_row, "topology", "device"), "topology");
    const auto &compute_units = wire::require_object(
        wire::required(topology, "compute_unit_count", "topology"),
        "compute_unit_count");
    CHECK(wire::require_string(
              wire::required(compute_units, "slot_state", "slot"),
              "slot_state") == "not_exposed");
    const auto &runtime_device = wire::require_object(
        wire::required(wire::require_object(evidence, "evidence"),
                       "runtime_device", "evidence"),
        "runtime_device");
    const auto &concurrency = wire::require_string(
        wire::required(runtime_device, "openmp_concurrency", "runtime_device"),
        "openmp_concurrency");
    CHECK(std::stoull(concurrency) > 0U);
  }
}

constexpr std::array<std::string_view, 4U> next_state_outputs{
    "next_parameters", "next_optimizer_state",
    "next_optimizer_state_tensorpack", "next_neuron_reset_ledger"};

void require_same_next_state(const fixture::ProcessResult &left,
                             const fixture::ProcessResult &right) {
  for (const auto role : next_state_outputs) {
    CAPTURE(role);
    CHECK(std::ranges::equal(fixture::output(left, role).bytes(),
                             fixture::output(right, role).bytes()));
  }
}

fixture::ProcessResult
initialized_state(const wire::JsonValue &init_configuration) {
  const std::array<std::string_view, 5U> initial_outputs{
      "initial_parameters", "initialization_record", "initial_optimizer_state",
      "initial_optimizer_state_tensorpack", "initial_neuron_reset_ledger"};
  return fixture::run(
      "init", init_configuration,
      {fixture::control("initialization_input",
                        R"({"parameter_seed":"0x0000000000000123"})")},
      initial_outputs);
}

fixture::ProcessResult
require_graph_phases(const wire::JsonValue &train_configuration,
                     const fixture::ProcessResult &initial) {
  const auto parameters = fixture::renamed(
      fixture::output(initial, "initial_parameters"), "parameters");
  const auto input = fixture::scalar("input", 0.75F);
  const auto target = fixture::scalar("target", -0.25F);
  const std::array<std::string_view, 3U> forward_outputs{"output", "loss",
                                                         "activation_cache"};
  const auto forward =
      fixture::run("forward", train_configuration, {parameters, input, target},
                   forward_outputs);
  const auto dump = fixture::run("dump-activations", train_configuration,
                                 {parameters, input, target}, forward_outputs);
  for (const auto role : forward_outputs) {
    CAPTURE(role);
    CHECK(std::ranges::equal(fixture::output(forward, role).bytes(),
                             fixture::output(dump, role).bytes()));
  }
  const std::array<std::string_view, 2U> backward_outputs{"backward_output",
                                                          "gradient_snapshot"};
  const auto backward =
      fixture::run("backward", train_configuration, {parameters, input, target},
                   backward_outputs);
  const auto cached = fixture::run(
      "backward-from-cache", train_configuration,
      {parameters, target, fixture::output(forward, "activation_cache"),
       fixture::report_input(forward, "activation_cache_report")},
      backward_outputs);
  for (const auto role : backward_outputs) {
    CAPTURE(role);
    CHECK(std::ranges::equal(fixture::output(backward, role).bytes(),
                             fixture::output(cached, role).bytes()));
  }
  return backward;
}

void require_training_phases(const wire::JsonValue &train_configuration,
                             const fixture::ProcessResult &initial,
                             const fixture::ProcessResult &backward) {
  const auto input = fixture::scalar("input", 0.75F);
  const auto target = fixture::scalar("target", -0.25F);
  const auto freeze = fixture::control("freeze_selection",
                                       R"({"frozen_cohort_ordinals":["0"]})");
  auto apply_inputs = fixture::initial_state(initial);
  apply_inputs.insert(
      apply_inputs.end(),
      {freeze, fixture::output(backward, "gradient_snapshot"),
       fixture::report_input(backward, "gradient_snapshot_report")});
  const auto applied =
      fixture::run("apply-optimizer", train_configuration,
                   std::move(apply_inputs), next_state_outputs);
  auto step_inputs = fixture::initial_state(initial);
  step_inputs.insert(step_inputs.end(), {freeze, input, target});
  const std::array<std::string_view, 7U> step_outputs{
      "next_parameters",
      "next_optimizer_state",
      "next_optimizer_state_tensorpack",
      "next_neuron_reset_ledger",
      "output",
      "backward_output",
      "gradient_snapshot"};
  const auto step = fixture::run("train-step", train_configuration,
                                 std::move(step_inputs), step_outputs);
  auto train_inputs = fixture::initial_state(initial);
  train_inputs.insert(train_inputs.end(),
                      {freeze, fixture::scalar("step_00000000_input", 0.75F),
                       fixture::scalar("step_00000000_target", -0.25F)});
  const auto trained =
      fixture::run("train", train_configuration, std::move(train_inputs),
                   next_state_outputs);
  require_same_next_state(applied, step);
  require_same_next_state(applied, trained);
}

void require_reset_phase(const wire::JsonValue &init_configuration,
                         const fixture::ProcessResult &initial) {
  auto reset_inputs = fixture::initial_state(initial);
  reset_inputs.push_back(fixture::control(
      "reset_selection",
      R"({"selected_coordinates":[{"block_number":"0","intermediate_index":"0"}]})"));
  const std::array<std::string_view, 5U> reset_outputs{
      "next_parameters", "next_optimizer_state",
      "next_optimizer_state_tensorpack", "next_neuron_reset_ledger",
      "neuron_reset_event"};
  const auto reset = fixture::run("reset-neurons", init_configuration,
                                  std::move(reset_inputs), reset_outputs);
  const auto &event_payload = fixture::output(reset, "neuron_reset_event");
  const auto event = kamerton::optimizer::representation::decode_event(
      event_payload.bytes(), event_payload.bytes().size(),
      event_payload.reference().sha256());
  REQUIRE(event.selected_slices.size() == 1U);
  CHECK(event.selected_slices.front().selection.neuron_reset_generation == 1U);
  CHECK(event.pre_parameter_generation_id !=
        event.post_parameter_generation_id);
}

void require_process_composition(configuration::NumericDataType mode,
                                 configuration::OptimizerVariant variant) {
  const auto init_configuration =
      fixture::current_configuration(mode, variant, false);
  const auto train_configuration =
      fixture::current_configuration(mode, variant, true);
  const auto initial = initialized_state(init_configuration);
  const auto backward = require_graph_phases(train_configuration, initial);
  require_training_phases(train_configuration, initial, backward);
  require_reset_phase(init_configuration, initial);
}

} // namespace

TEST_CASE("Should preserve input filesystem refusal when an initialization "
          "artifact is a symlink loop") {
  // Given: an otherwise valid request whose declared input cannot be opened.
  const auto directory = fixture::process::case_directory("init-io-refusal");
  std::filesystem::create_symlink("loop.json", directory / "loop.json");
  const auto input = fixture::control(
      "initialization_input", R"({"parameter_seed":"0x0000000000000123"})");
  const auto &reference = input.reference();
  const auto configuration = fixture::current_configuration(
      configuration::NumericDataType::fp32,
      configuration::OptimizerVariant::adamw32, false);
  auto request = fixture::json(
      R"({"contract_id":"kamerton:engine_protocol:1.0","request_id":"cpp_kokkos_input_io_refusal","verb":"init","output_directory":"outputs","requested_execution":{},"allow_substitution":false,"configuration":{},"inputs":[],"expected_outputs":[{"name":"initial_parameters","contract_id":"kamerton:tensorpack:1.0","media_type":"application/vnd.kamerton.tensorpack.v1","path":"outputs/parameters.tpk"},{"name":"initialization_record","contract_id":"kamerton:initialization:1.0","media_type":"application/json","path":"outputs/initialization.json"},{"name":"initial_optimizer_state","contract_id":"kamerton:optimizer_state:1.0","media_type":"application/json","path":"outputs/state.json"},{"name":"initial_optimizer_state_tensorpack","contract_id":"kamerton:tensorpack:1.0","media_type":"application/vnd.kamerton.tensorpack.v1","path":"outputs/state.tpk"},{"name":"initial_neuron_reset_ledger","contract_id":"kamerton:optimizer_state:1.0","media_type":"application/json","path":"outputs/ledger.json"}]})");
  fixture::replace(request, "requested_execution",
                   fixture::execution(configuration::NumericDataType::fp32));
  fixture::replace(request, "configuration", configuration);
  wire::JsonValue::Array inputs{fixture::protocol::artifact_reference_json(
      {reference.name(), reference.contract_id(), reference.media_type(),
       "loop.json", reference.byte_count(), reference.sha256()})};
  fixture::replace(request, "inputs", {.storage = std::move(inputs)});
  const auto bytes = wire::canonicalize_protocol_json(request);
  const auto admitted = fixture::protocol::parse_request(bytes);
  fixture::process::write_fixture(directory / "request.json", bytes);
  // When: the ordinary executable reads the input before device initialization.
  REQUIRE(fixture::process::run_executable(directory, "init") == 4);
  const auto report_bytes = kamerton::artifacts::read_bounded_file(
      directory / "outputs/report.json", fixture::maximum_fixture_bytes);
  const auto document = wire::parse_protocol_json(report_bytes);
  const auto &report = wire::require_object(document, "report");
  const auto &error =
      wire::require_object(wire::required(report, "error", "report"), "error");
  // Then: publication retains the real I/O cause, not a retry with empty
  // inputs.
  CHECK(wire::canonicalize_protocol_json(document) == report_bytes);
  CHECK(wire::require_string(wire::required(report, "request_sha256", "report"),
                             "digest") == admitted.sha256());
  CHECK(wire::require_string(wire::required(report, "status", "report"),
                             "status") == "io_or_format_error");
  const auto *exit_code = std::get_if<wire::JsonNumber>(
      &wire::required(report, "exit_code", "report").storage);
  REQUIRE(exit_code != nullptr);
  CHECK(exit_code->value == 4.0);
  CHECK(wire::require_string(wire::required(error, "reason_code", "error"),
                             "reason") ==
        "input_artifact_authentication_failed");
  const auto &message = wire::require_string(
      wire::required(error, "message", "error"), "message");
  CHECK(message.find("loop.json") != std::string::npos);
  CHECK(message.find("filesystem error") != std::string::npos);
  CHECK(wire::require_array(wire::required(report, "outputs", "report"),
                            "outputs")
            .empty());
  CHECK(std::filesystem::is_symlink(directory / "loop.json"));
  CHECK_FALSE(std::filesystem::exists(directory / "outputs/parameters.tpk"));
}

TEST_CASE("Should refuse invalid current configurations when nine Kokkos argv "
          "branches execute") {
  // Given: exact inactive FP32 dispatch identity and a malformed configuration.
  constexpr std::array<std::string_view, 9U> verbs{"init",
                                                   "forward",
                                                   "dump-activations",
                                                   "backward",
                                                   "backward-from-cache",
                                                   "apply-optimizer",
                                                   "train-step",
                                                   "train",
                                                   "reset-neurons"};
  for (const auto verb : verbs) {
    SUBCASE(std::string(verb).c_str()) {
      // When: the real executable receives the ordinary five-token protocol
      // argv.
      const auto result = fixture::run(verb, fixture::json("{}"), {}, {}, 2);
      const auto document = wire::parse_protocol_json(result.report);
      const auto &report = wire::require_object(document, "report");
      const auto &error = wire::require_object(
          wire::required(report, "error", "report"), "error");
      // Then: every wired branch fails configuration admission without device
      // use.
      CHECK(wire::require_string(wire::required(error, "reason_code", "error"),
                                 "reason") == "invalid_configuration");
      CHECK(result.outputs.empty());
    }
  }
}

TEST_CASE("Should compose nine Kokkos argv branches when original state and "
          "phase authority agree") {
  // Given: each exact inactive dtype proposal, both optimizers and nonempty
  // freeze.
  for (const auto &entry :
       kamerton::configuration::test_support::numeric_optimizer_cases()) {
    // Then: the checks verify compose nine Kokkos argv branches.
    SUBCASE(std::string(entry.label).c_str()) {
      // When: init, graph phases, optimizer, training and reset run as real
      // processes. Then: authenticated bytes compose exactly across all
      // equivalent paths.
      require_process_composition(entry.mode, entry.variant);
    }
  }
}
