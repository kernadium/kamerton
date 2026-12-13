#include "doctest/doctest.h"

#include "../../../source/runner/training/training_internal.hpp"
#include "../report_surgery.hpp"
#include "apply_optimizer_test_support.hpp"

namespace {
namespace runner = kamerton::hip::runner;
namespace support = runner::apply_optimizer_test_support;
namespace training = runner::train_step_test_support;
namespace native = kamerton::hip::engine::test_support;
namespace process = runner::process_test_support;
namespace detail = runner::detail;
namespace surgery = runner::report_surgery;
namespace tensorpack = kamerton::tensorpack;

void replace_gradient(support::ApplyFixture &fixture,
                      std::vector<std::byte> bytes) {
  auto &gradient = *std::ranges::find_if(fixture.inputs, [](const auto &input) {
    return input.reference().name() == "gradient_snapshot";
  });
  const auto reference = gradient.reference();
  gradient = ::kamerton::artifacts::ArtifactPayload(
      ::kamerton::contracts::protocol::OutputDeclaration(
          reference.name(), reference.contract_id(), reference.media_type(),
          reference.path()),
      std::move(bytes));
  auto report = detail::parse_protocol_json(
      training::named(fixture.inputs, "gradient_snapshot_report").bytes());
  auto &outputs = std::get<detail::JsonValue::Array>(
      surgery::member(report, "outputs").storage);
  for (auto &output : outputs) {
    if (std::get<std::string>(surgery::member(output, "name").storage) ==
        "gradient_snapshot") {
      surgery::member(output, "byte_count") = {
          .storage = gradient.reference().byte_count()};
      surgery::member(output,
                      "sha256") = {.storage = gradient.reference().sha256()};
    }
  }
  auto &snapshot = surgery::element(
      surgery::member(surgery::member(report, "provenance"), "snapshots"), 0U);
  auto &artifact = surgery::member(
      surgery::member(snapshot, "payload_inventory_identity"), "artifact");
  surgery::member(artifact, "byte_count") = {
      .storage = gradient.reference().byte_count()};
  surgery::member(artifact,
                  "sha256") = {.storage = gradient.reference().sha256()};
  fixture.inputs.back() = training::json_input(
      "gradient_snapshot_report",
      ::kamerton::contracts::protocol::engine_protocol_contract_id,
      detail::canonicalize_protocol_json(report));
}

[[nodiscard]] std::vector<std::byte>
nonfinite_gradient(const ::kamerton::artifacts::ArtifactPayload &gradient) {
  const auto pack = tensorpack::read_tensor_pack(
      gradient.bytes(), gradient.reference().sha256(), process::budget);
  const auto &first = pack.records().front();
  std::vector<std::byte> payload(first.payload().begin(),
                                 first.payload().end());
  std::ranges::copy(std::bit_cast<std::array<std::byte, 4U>>(0x7f800000U),
                    payload.begin());
  std::vector<tensorpack::TensorRecord> records(pack.records().begin(),
                                                pack.records().end());
  records.front() = tensorpack::TensorRecord(
      first.name(), first.element_data_type(),
      {first.shape().begin(), first.shape().end()}, std::move(payload));
  return tensorpack::write_tensor_pack(records, process::budget);
}

TEST_CASE("Should publish the same next state when ordinary backward and apply "
          "compose a train step") {
  // Given: the explicit source-state and input fixtures declared for this case.

  const std::array rows{
      training::TrainingCase{.bf16 = true,
                             .loss = "mean_squared_error",
                             .optimizer = "adamw32",
                             .width = 16U},
      training::TrainingCase{.bf16 = true,
                             .loss = "mean_squared_error",
                             .optimizer = "hybrid_blockwise_adamw8bit",
                             .width = 64U},
  };
  for (const auto &row : rows) {
    const auto fixture = support::initial_fixture(row);
    const auto request = support::request_for(fixture);
    const auto initial = training::training_fixture(row);
    // When: runner::execute_request exercises the stated case inputs.
    const auto composed = runner::execute_request(
        ::kamerton::contracts::protocol::parse_request(
            runner::test_support::bytes(
                training::train_step_request(initial, row.bf16))),
        initial.inputs);
    // Then: the checks verify publish the same next state.
    REQUIRE(composed.exit_code() == 0U);
    const auto directory = process::case_directory("apply-optimizer");
    training::retain(directory, native::text(request.canonical_json()),
                     fixture.inputs);
    REQUIRE(process::run_executable(directory, "apply-optimizer") == 0);
    for (const auto &output : request.expected_outputs()) {
      native::expect(
          std::ranges::equal(
              training::named(composed.outputs(), output.name()).bytes(),
              process::published(directory, output.name())),
          "native and process outputs differ for " + output.name());
    }
  }
}

TEST_CASE("Should publish a distinct transaction generation when ordinary "
          "apply freezes every cohort") {
  // Given: the explicit source-state and input fixtures declared for this case.

  const training::TrainingCase row{.bf16 = true,
                                   .loss = "mean_squared_error",
                                   .optimizer = "adamw32",
                                   .width = 16U};
  const auto configuration =
      native::admit_payload(training::configuration_json(row, true));
  const std::string freeze =
      support::frozen_all_cohorts_json(configuration.model_configuration());
  const auto fixture = support::initial_fixture(row, freeze);
  const auto request = support::request_for(fixture);
  // When: runner::execute_request exercises the stated case inputs.
  const auto result = runner::execute_request(request, fixture.inputs);
  // Then: the checks verify publish a distinct transaction generation.
  REQUIRE(result.exit_code() == 0U);
  CHECK(std::ranges::equal(
      training::named(result.outputs(), "next_parameters").bytes(),
      training::named(fixture.inputs, "parameters").bytes()));
  const auto report = detail::parse_protocol_json(result.report_bytes());
  const auto &update =
      surgery::member(surgery::member(report, "provenance"), "update_evidence");
  CHECK(detail::canonicalize_protocol_json(surgery::member(
            surgery::member(update, "before"), "parameter_generation_id")) !=
        detail::canonicalize_protocol_json(surgery::member(
            surgery::member(update, "after"), "parameter_generation_id")));
}

TEST_CASE("Should publish no optimizer output when an authenticated producer "
          "binding is inconsistent") {
  // Given: the explicit source-state and input fixtures declared for this case.

  auto fixture = support::initial_fixture({.bf16 = true,
                                           .loss = "mean_squared_error",
                                           .optimizer = "adamw32",
                                           .width = 16U});
  // When: detail::parse_protocol_json exercises the stated case inputs.
  auto report = detail::parse_protocol_json(
      training::named(fixture.inputs, "gradient_snapshot_report").bytes());
  auto &snapshot = surgery::element(
      surgery::member(surgery::member(report, "provenance"), "snapshots"), 0U);
  surgery::member(snapshot, "parameter_generation_id") = {
      .storage = std::string(64U, '0')};
  fixture.inputs.back() = training::json_input(
      "gradient_snapshot_report",
      ::kamerton::contracts::protocol::engine_protocol_contract_id,
      detail::canonicalize_protocol_json(report));
  const auto result =
      runner::execute_request(support::request_for(fixture), fixture.inputs);
  // Then: the checks verify publish no optimizer output.
  CHECK(result.exit_code() == 2U);
  CHECK(result.outputs().empty());
}

TEST_CASE("Should retain prior state and publish no optimizer artifacts when "
          "ordinary apply receives malformed or nonfinite gradients") {
  // Given: the explicit source-state and input fixtures declared for this case.

  // When: support::initial_fixture exercises the stated case inputs.
  const auto original = support::initial_fixture({.bf16 = true,
                                                  .loss = "mean_squared_error",
                                                  .optimizer = "adamw32",
                                                  .width = 16U});
  for (const bool nonfinite : {false, true}) {
    auto fixture = original;
    const auto &gradient = training::named(fixture.inputs, "gradient_snapshot");
    auto bytes = nonfinite ? nonfinite_gradient(gradient)
                           : std::vector<std::byte>(gradient.bytes().begin(),
                                                    gradient.bytes().end());
    if (!nonfinite) {
      bytes.back() ^= std::byte{1};
    }
    replace_gradient(fixture, std::move(bytes));
    const auto request = support::request_for(fixture);
    const auto directory = process::case_directory("apply-invalid-gradient");
    training::retain(directory, native::text(request.canonical_json()),
                     fixture.inputs);
    // Then: the checks verify retain prior state and publish no optimizer
    // artifacts.
    CHECK(process::run_executable(directory, "apply-optimizer") ==
          (nonfinite ? 3 : 4));
    for (const auto &output : request.expected_outputs()) {
      CHECK_FALSE(std::filesystem::exists(directory / output.path()));
    }
    for (const auto &input : fixture.inputs) {
      const auto retained = ::kamerton::artifacts::read_bounded_file(
          directory / input.reference().path(), 16U * 1024U * 1024U);
      CHECK(std::ranges::equal(retained, input.bytes()));
    }
  }
}

TEST_CASE("Should admit freeze grammar before snapshot format when both apply "
          "inputs are invalid") {
  // Given: the explicit source-state and input fixtures declared for this case.

  auto fixture = support::initial_fixture({.bf16 = true,
                                           .loss = "mean_squared_error",
                                           .optimizer = "adamw32",
                                           .width = 16U});
  for (auto &input : fixture.inputs) {
    if (input.reference().name() == "freeze_selection") {
      input = training::json_input(
          "freeze_selection",
          ::kamerton::contracts::protocol::engine_protocol_contract_id,
          runner::test_support::bytes(
              "{\"frozen_cohort_ordinals\":[\"999999\"]}"));
    } else if (input.reference().name() == "gradient_snapshot_report") {
      input = training::json_input(
          "gradient_snapshot_report",
          ::kamerton::contracts::protocol::engine_protocol_contract_id,
          runner::test_support::bytes("{}"));
    }
  }
  const auto result =
      // When: runner::execute_request exercises the stated case inputs.
      runner::execute_request(support::request_for(fixture), fixture.inputs);
  // Then: the checks verify admit freeze grammar before snapshot format.
  CHECK(result.exit_code() == 2U);
  CHECK(result.outputs().empty());
}

TEST_CASE("Should classify authentic foreign initialization as identity and "
          "malformed initialization as format before ordinary apply when the "
          "supplied initialization is foreign or malformed") {
  // Given: the explicit source-state and input fixtures declared for this case.

  const training::TrainingCase row{.bf16 = true,
                                   .loss = "mean_squared_error",
                                   .optimizer = "adamw32",
                                   .width = 16U};
  const auto original = support::initial_fixture(row);
  const auto foreign = training::training_fixture(row, 8U);
  for (const bool malformed : {false, true}) {
    auto fixture = original;
    for (auto &input : fixture.inputs) {
      if (input.reference().name() == "initialization_record") {
        input = malformed
                    ? training::json_input("initialization_record",
                                           input.reference().contract_id(),
                                           runner::test_support::bytes("{}"))
                    : training::named(foreign.inputs, "initialization_record");
      }
    }
    const auto result =
        // When: runner::execute_request exercises the stated case inputs.
        runner::execute_request(support::request_for(fixture), fixture.inputs);
    // Then: the checks verify classify authentic foreign initialization as
    // identity and malformed initialization as format before ordinary apply.
    CHECK(result.exit_code() == (malformed ? 4U : 2U));
    CHECK(result.outputs().empty());
    if (!malformed) {
      const auto report = detail::parse_protocol_json(result.report_bytes());
      CHECK(std::get<std::string>(
                surgery::member(surgery::member(report, "error"), "reason_code")
                    .storage) == "invalid_training_state_identity");
    }
  }
}

TEST_CASE("Should distinguish parameter identity from container format when "
          "ordinary apply admits parameters") {
  // Given: a valid gradient authority and either a self-consistent incomplete
  // parameter inventory or malformed parameter container.
  const auto initial = support::initial_fixture({.bf16 = true,
                                                 .loss = "mean_squared_error",
                                                 .optimizer = "adamw32",
                                                 .width = 16U});
  for (const bool malformed : {false, true}) {
    auto fixture = initial;
    auto &parameters =
        *std::ranges::find_if(fixture.inputs, [](const auto &input) {
          return input.reference().name() == "parameters";
        });
    const auto pack = tensorpack::read_tensor_pack(
        parameters.bytes(), parameters.reference().sha256(), process::budget);
    std::vector<tensorpack::TensorRecord> records(pack.records().begin(),
                                                  pack.records().end());
    records.pop_back();
    parameters = process::tensor_input(
        "parameters",
        malformed ? std::vector<std::byte>{std::byte{0}}
                  : tensorpack::write_tensor_pack(records, process::budget));
    // When: ordinary apply reaches the same parameter loader as graph verbs.
    const auto result =
        runner::execute_request(support::request_for(fixture), fixture.inputs);
    // Then: valid wrong identity is usage 2, malformed storage remains
    // format 4.
    CHECK(result.exit_code() == (malformed ? 4U : 2U));
    CHECK(result.outputs().empty());
    const auto report = detail::parse_protocol_json(result.report_bytes());
    CHECK(std::get<std::string>(
              surgery::member(surgery::member(report, "error"), "reason_code")
                  .storage) ==
          (malformed ? "tensorpack_refused" : "parameter_inventory_mismatch"));
  }
}

} // namespace
