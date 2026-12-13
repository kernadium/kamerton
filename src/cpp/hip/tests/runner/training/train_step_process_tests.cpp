#include "doctest/doctest.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "../../../../test/protocol_json_test_support.hpp"
#include "../../../source/runner/runner_internal.hpp"
#include "../../engine/engine_test_support.hpp"
#include "../process_test_support.hpp"
#include "../runner_test_support.hpp"
#include "kamerton/artifacts/filesystem.hpp"
#include "kamerton/cryptography/sha256.hpp"
#include "kamerton/hip/engine/engine.hpp"
#include "kamerton/hip/engine/state.hpp"
#include "kamerton/hip/optimizer/persistence.hpp"
#include "kamerton/hip/optimizer/step.hpp"
#include "train_device_test_support.hpp"
#include "train_step_test_support.hpp"

namespace {
namespace runner = kamerton::hip::runner;
namespace engine = kamerton::hip::engine;
namespace optimizer = kamerton::hip::optimizer;
namespace data = kamerton::dtypes;
namespace json = runner::detail;
namespace support = runner::test_support;
namespace native = engine::test_support;
namespace process = runner::process_test_support;
namespace training = runner::train_step_test_support;
using native::expect;
using process::maximum_artifact_bytes;
using process::published;

/** The next-state bytes of the same native composition (native/process parity;
 * not an independent numerical oracle). */
struct NativeNextState final {
  std::vector<std::byte> parameters;
  std::vector<std::byte> descriptor;
  std::vector<std::byte> state_tensorpack;
  std::vector<std::byte> ledger;
};

[[nodiscard]] engine::GraphTarget
target_view(const training::TrainingCase &row,
            const std::vector<float> &regression,
            const std::vector<std::uint32_t> &classes) {
  if (row.loss == "mean_squared_error") {
    return training::regression_target_view(regression);
  }
  return data::TensorView<std::uint32_t>::contiguous(
      classes, ::kamerton::configuration::TensorShape(
                   std::array<std::uint64_t, 1U>{1U}));
}

[[nodiscard]] NativeNextState
native_train_step(const training::TrainingCase &row,
                  const training::TrainingFixture &fixture,
                  const optimizer::OptimizerFreezeSelection &freeze) {
  auto loaded =
      training::load_owner_and_state(fixture.configuration, fixture.inputs);
  const auto &configuration = loaded.configuration;
  auto &owner = loaded.owner;
  const auto &state = loaded.state;
  const auto input = [&](std::string_view name) -> const auto & {
    return training::named(fixture.inputs, name);
  };
  const auto values = training::input_values(row);
  const auto source = training::input_tensor_view(values, row.width);
  const std::vector<float> regression(training::regression_targets.begin(),
                                      training::regression_targets.end());
  const std::vector<std::uint32_t> classes(training::class_targets.begin(),
                                           training::class_targets.end());
  const auto &batch = input("input").reference().sha256();
  const auto step = training::native_device_step(
      configuration, owner, source, target_view(row, regression, classes),
      {.input_sha256 = batch,
       .target_sha256 = input("target").reference().sha256(),
       .freeze_selection_sha256 =
           input("freeze_selection").reference().sha256()},
      state.optimizer_state(), freeze);
  const auto &candidate = step.candidate;
  const auto parameters = engine::dump_state(
      configuration.model_configuration(), candidate.parameter_registry());
  const auto next = optimizer::dump_state(
      configuration, candidate.parameter_registry(),
      optimizer::OptimizerStateAndLedger(
          candidate.optimizer_state(), state.neuron_reset_generation_ledger()));
  return {.parameters = training::copy_bytes(parameters.bytes()),
          .descriptor =
              training::copy_bytes(next.payloads().descriptor_bytes()),
          .state_tensorpack =
              training::copy_bytes(next.payloads().state_tensorpack_bytes()),
          .ledger = training::copy_bytes(
              next.payloads().neuron_reset_generation_ledger_bytes())};
}

[[nodiscard]] std::filesystem::path
run_train_step(const training::TrainingCase &row,
               const training::TrainingFixture &fixture) {
  return process::run_process_case(
      "train-step", "train-step",
      training::train_step_request(fixture, row.bf16), fixture.inputs, 0,
      "ordinary train-step process failed");
}

[[nodiscard]] json::JsonValue document(std::span<const std::byte> bytes) {
  return json::parse_protocol_json(bytes);
}

[[nodiscard]] const std::string &text(const json::JsonObject &object,
                                      std::string_view field) {
  return json::require_string(json::required(object, field, "object"), field);
}

void expect_side(const json::JsonObject &side, std::string_view prefix,
                 const std::filesystem::path &directory,
                 const training::TrainingFixture &fixture) {
  for (const std::string_view role :
       {"parameters", "optimizer_state_tensorpack", "optimizer_state",
        "neuron_reset_ledger"}) {
    CAPTURE(role);
    const auto name = std::string(prefix) + std::string(role);
    const auto bytes = prefix.empty()
                           ? training::copy_bytes(
                                 training::named(fixture.inputs, role).bytes())
                           : published(directory, name);
    const auto &identity =
        json::require_object(json::required(side, role, "side"), "identity");
    expect(identity.names.size() == 5U && text(identity, "name") == name &&
               text(identity, "byte_count") == std::to_string(bytes.size()) &&
               text(identity, "sha256") ==
                   kamerton::cryptography::sha256_hex(bytes),
           "update evidence does not bind the independently hashed member");
  }
}

void expect_training_report(const std::filesystem::path &directory,
                            const training::TrainingFixture &fixture) {
  const auto report_document =
      document(::kamerton::artifacts::read_bounded_file(
          directory / "outputs/report.json", maximum_artifact_bytes));
  const auto &report = json::require_object(report_document, "report");
  const auto &provenance =
      kamerton::test::required_object(report, "provenance", "report");
  const auto &evidence = kamerton::test::required_object(
      provenance, "update_evidence", "provenance");
  const auto &before =
      kamerton::test::required_object(evidence, "before", "evidence");
  const auto &after =
      kamerton::test::required_object(evidence, "after", "evidence");
  expect_side(before, "", directory, fixture);
  expect_side(after, "next_", directory, fixture);
  const auto &freeze = training::named(fixture.inputs, "freeze_selection");
  expect(text(json::require_object(
                  json::required(evidence, "freeze_selection_artifact_identity",
                                 "evidence"),
                  "freeze"),
              "sha256") == kamerton::cryptography::sha256_hex(freeze.bytes()),
         "update evidence does not bind the exact freeze authority");
  expect(text(before, "update_count") == "0" &&
             text(after, "update_count") == "1",
         "train-step did not advance the diagnostic update count once");
  const auto &snapshots = json::require_array(
      json::required(provenance, "snapshots", "provenance"), "snapshots");
  expect(snapshots.size() == 1U, "train-step must bind one gradient snapshot");
  const auto &snapshot = json::require_object(snapshots.front(), "snapshot");
  // Initial state: the incoming generation is the incoming fingerprint; the
  // outgoing generation is a fresh transaction generation, never re-derived
  // from parameter bytes.
  expect(text(before, "parameter_generation_id") ==
                 text(snapshot, "parameter_generation_id") &&
             text(before, "parameter_generation_id") ==
                 text(snapshot, "parameter_fingerprint_sha256") &&
             text(after, "parameter_generation_id") !=
                 text(before, "parameter_generation_id"),
         "train-step generation lineage differs from the initial-state law");
  const auto &identity = json::require_object(
      json::required(snapshot, "snapshot_identity", "snapshot"), "identity");
  expect(text(identity, "producer_verb") == "train-step",
         "gradient snapshot does not name its train-step producer");
  const auto initial_sha = kamerton::cryptography::sha256_hex(
      support::bytes(fixture.initial_configuration));
  expect(text(provenance, "source_state_configuration_sha256") == initial_sha,
         "source state configuration was not preserved");
  const auto next_document =
      document(published(directory, "next_optimizer_state"));
  const auto &next = json::require_object(next_document, "descriptor");
  expect(text(next, "configuration_sha256") ==
                 kamerton::cryptography::sha256_hex(
                     support::bytes(fixture.configuration)) &&
             text(next, "parameter_generation_id") ==
                 text(after, "parameter_generation_id"),
         "fresh target state does not own the request configuration and "
         "reported generation");
}

void expect_native_parity(const std::filesystem::path &directory,
                          const NativeNextState &expected) {
  expect(
      published(directory, "next_parameters") == expected.parameters &&
          published(directory, "next_optimizer_state") == expected.descriptor &&
          published(directory, "next_optimizer_state_tensorpack") ==
              expected.state_tensorpack &&
          published(directory, "next_neuron_reset_ledger") == expected.ledger,
      "native/process next training state differs");
}

TEST_CASE("Should publish the native initial-state transaction when an "
          "ordinary train-step reaches the executable") {
  // Given: authenticated FP32 initial state for each admitted loss and
  // optimizer variant; width 64 makes hybrid projections q8-block eligible.
  for (const training::TrainingCase &row :
       training::standard_training_cases()) {
    CAPTURE(row.bf16);
    CAPTURE(row.loss);
    CAPTURE(row.optimizer);
    const auto fixture = training::training_fixture(row);
    // When: a distinct ordinary executable composes one forward, one backward
    // and one optimizer update.
    const auto directory = run_train_step(row, fixture);
    // Then: the next state equals the native composition and the report binds
    // both states, the freeze authority, the snapshot and source provenance.
    expect_native_parity(
        directory, native_train_step(row, fixture,
                                     optimizer::OptimizerFreezeSelection({})));
    expect(published(directory, "next_parameters") !=
               training::copy_bytes(
                   training::named(fixture.inputs, "parameters").bytes()),
           "an active train-step left every parameter unchanged");
    expect_training_report(directory, fixture);
  }
}

[[nodiscard]] std::string
isolated_request(const training::TrainingFixture &fixture, bool bf16,
                 std::string_view verb) {
  auto request = support::request_json(
      verb, false, false, fixture.configuration, training::execution(bf16));
  std::string references;
  for (const std::string_view name : {"parameters", "input", "target"}) {
    references += (references.empty() ? "" : ",") +
                  support::artifact_json(
                      training::named(fixture.inputs, name).reference());
  }
  native::replace_once(request, "\"inputs\":[]",
                       "\"inputs\":[" + references + "]");
  const bool forward = verb == "forward";
  const std::string outputs =
      training::output_declaration(forward ? "output" : "backward_output",
                                   training::tensor_contract,
                                   training::tensor_media) +
      "," +
      training::output_declaration(forward ? "loss" : "gradient_snapshot",
                                   training::tensor_contract,
                                   training::tensor_media);
  native::replace_once(request, "\"expected_outputs\":[]",
                       "\"expected_outputs\":[" + outputs + "]");
  return request;
}

[[nodiscard]] std::filesystem::path
run_isolated(const training::TrainingCase &row,
             const training::TrainingFixture &fixture, std::string_view verb) {
  const auto directory = process::case_directory(verb);
  training::retain(directory, isolated_request(fixture, row.bf16, verb),
                   fixture.inputs);
  expect(process::run_executable(directory, verb) == 0,
         "isolated phase process failed");
  return directory;
}

TEST_CASE("Should equal the isolated forward and backward phases when one "
          "train-step composes them") {
  for (const training::TrainingCase &row :
       training::standard_training_cases()) {
    CAPTURE(row.bf16);
    CAPTURE(row.loss);
    CAPTURE(row.optimizer);
    // Given: one configuration, parameter, input and target content identity.
    const auto fixture = training::training_fixture(row);
    // When: the composed train-step and the isolated no-cache forward and
    // backward verbs execute in distinct processes.
    const auto composed = run_train_step(row, fixture);
    const auto forward = run_isolated(row, fixture, "forward");
    const auto backward = run_isolated(row, fixture, "backward");
    // Then: every requested phase output agrees byte for byte.
    expect(published(composed, "output") == published(forward, "output"),
           "composed prediction differs from the isolated forward phase");
    expect(published(composed, "backward_output") ==
                   published(backward, "backward_output") &&
               published(composed, "gradient_snapshot") ==
                   published(backward, "gradient_snapshot"),
           "composed gradients differ from the isolated backward phase");
  }
}

TEST_CASE("Should retain every parameter bit and advance the update age when "
          "every update cohort is frozen") {
  // Given: the 2*16 + 2*(16+17) + 3 = 101 update cohorts of the width-16 plan,
  // all listed as frozen.
  const training::TrainingCase row{.bf16 = true,
                                   .loss = "mean_squared_error",
                                   .optimizer = "adamw32",
                                   .width = 16U};
  std::string ordinals;
  std::vector<std::uint64_t> frozen;
  for (std::uint64_t ordinal = 0U; ordinal < 101U; ++ordinal) {
    ordinals +=
        (ordinals.empty() ? "\"" : ",\"") + std::to_string(ordinal) + "\"";
    frozen.push_back(ordinal);
  }
  expect(optimizer::update_cohort_count(
             native::admit_payload(training::configuration_json(row, true))
                 .model_configuration()) == frozen.size(),
         "independent cohort count differs from the configured plan");
  const auto fixture = training::training_fixture(
      row, 7U, "{\"frozen_cohort_ordinals\":[" + ordinals + "]}");
  // When: the ordinary executable applies the all-frozen update.
  const auto directory = run_train_step(row, fixture);
  // Then: parameter bytes are unchanged while the diagnostic update count and
  // the transaction generation still advance, exactly as natively.
  expect(published(directory, "next_parameters") ==
             training::copy_bytes(
                 training::named(fixture.inputs, "parameters").bytes()),
         "an all-frozen update changed a parameter bit");
  expect_native_parity(
      directory, native_train_step(
                     row, fixture,
                     optimizer::OptimizerFreezeSelection(std::move(frozen))));
  expect_training_report(directory, fixture);
}

} // namespace
