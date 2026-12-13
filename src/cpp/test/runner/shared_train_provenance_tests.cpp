#include "doctest/doctest.h"

#include <array>
#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "kamerton/contracts/protocol/json.hpp"
#include "kamerton/contracts/protocol/request.hpp"
#include "kamerton/runner/runner_error.hpp"
#include "kamerton/runner/train_provenance.hpp"

namespace {
namespace json = kamerton::contracts::protocol::detail;
namespace protocol = kamerton::contracts::protocol;

[[nodiscard]] std::span<const std::byte> bytes(std::string_view text) noexcept {
  return std::as_bytes(std::span(text));
}

[[nodiscard]] std::vector<protocol::ArtifactReference>
cyclic_provenance_inputs() {
  return {
      {"train_sequence_control",
       std::string(protocol::engine_protocol_contract_id), "application/json",
       "inputs/train_sequence_control", "64", std::string(64U, '1')},
      {"step_00000000_input", "kamerton:tensorpack:1.0",
       "application/vnd.kamerton.tensorpack.v1", "inputs/step_0_in", "16",
       std::string(64U, '2')},
      {"step_00000000_target", "kamerton:tensorpack:1.0",
       "application/vnd.kamerton.tensorpack.v1", "inputs/step_0_tgt", "16",
       std::string(64U, '3')},
      {"step_00000001_input", "kamerton:tensorpack:1.0",
       "application/vnd.kamerton.tensorpack.v1", "inputs/step_1_in", "16",
       std::string(64U, '4')},
      {"step_00000001_target", "kamerton:tensorpack:1.0",
       "application/vnd.kamerton.tensorpack.v1", "inputs/step_1_tgt", "16",
       std::string(64U, '5')},
  };
}

[[nodiscard]] std::string step_json(std::string_view ordinal,
                                    std::string_view input_sha,
                                    std::string_view target_sha,
                                    std::string_view incoming_gen,
                                    std::string_view outgoing_gen) {
  return "{\"incoming_parameter_generation_id\":\"" +
         std::string(incoming_gen) +
         "\",\"input_artifact_identity\":{\"byte_count\":\"16\",\"contract_"
         "id\":"
         "\"kamerton:tensorpack:1.0\",\"media_type\":\"application/vnd."
         "kamerton.tensorpack.v1\",\"name\":\"step_" +
         std::string(ordinal) + "_input\",\"sha256\":\"" +
         std::string(input_sha) +
         "\"},\"loss\":0.25,\"outgoing_parameter_generation_id\":\"" +
         std::string(outgoing_gen) + "\",\"step_ordinal\":\"" +
         std::string(ordinal) +
         "\",\"target_artifact_identity\":{\"byte_count\":\"16\","
         "\"contract_id\":\"kamerton:tensorpack:1.0\",\"media_type\":"
         "\"application/vnd.kamerton.tensorpack.v1\",\"name\":\"step_" +
         std::string(ordinal) + "_target\",\"sha256\":\"" +
         std::string(target_sha) + "\"}}";
}

[[nodiscard]] json::JsonObject cyclic_provenance_doc(
    std::string_view before_count, std::string_view after_count,
    std::string_view before_gen, std::string_view after_gen,
    std::string_view ordinal, std::string_view input_sha,
    std::string_view target_sha, std::string_view incoming_gen,
    std::string_view outgoing_gen, bool duplicate_step = false) {
  const auto step =
      step_json(ordinal, input_sha, target_sha, incoming_gen, outgoing_gen);
  const std::string steps =
      duplicate_step ? "[" + step + "," + step + "]" : "[" + step + "]";
  const std::string raw =
      "{\"train_steps\":" + steps +
      ",\"update_evidence\":{\"after\":{\"parameter_generation_id\":\"" +
      std::string(after_gen) + "\",\"update_count\":\"" +
      std::string(after_count) +
      "\"},\"before\":{\"parameter_generation_id\":\"" +
      std::string(before_gen) + "\",\"update_count\":\"" +
      std::string(before_count) + "\"}}}";
  return std::get<json::JsonObject>(
      json::parse_protocol_json(bytes(raw)).storage);
}

} // namespace

TEST_CASE("Should validate single final-step provenance when cyclic train "
          "completes one or multiple wrapped steps") {
  // Given: K=2 cyclic train inputs and matching single-record provenances for
  // completed=1, completed=4 (mod 2 -> 1), and completed=5 (mod 2 -> 0).
  const auto inputs = cyclic_provenance_inputs();
  const std::string g0(64U, 'a');
  const std::string g_mid(64U, 'b');
  const std::string g_end(64U, 'c');
  const std::string in0(64U, '2');
  const std::string tgt0(64U, '3');
  const std::string in1(64U, '4');
  const std::string tgt1(64U, '5');
  struct CyclicCase final {
    std::string_view before_count;
    std::string_view after_count;
    std::string_view ordinal;
    const std::string *input_sha;
    const std::string *target_sha;
    const std::string *incoming_gen;
    bool duplicate;
  };
  struct InvalidCyclicCase final {
    std::string_view before_count;
    std::string_view after_count;
    std::string_view ordinal;
    const std::string *input_sha;
    const std::string *target_sha;
    const std::string *incoming_gen;
    bool duplicate;
    const char *expected_message;
  };
  const std::array valid_cases{
      CyclicCase{"0", "1", "00000000", &in0, &tgt0, &g0, false},
      CyclicCase{"2", "6", "00000001", &in1, &tgt1, &g_mid, false},
      CyclicCase{"0", "5", "00000000", &in0, &tgt0, &g_mid, false},
  };
  const std::array invalid_cases{
      InvalidCyclicCase{
          "0", "5", "00000000", &in0, &tgt0, &g_mid, true,
          "cyclic train reports one final step record with valid session "
          "progress"},
      InvalidCyclicCase{
          "0", "5", "00000001", &in1, &tgt1, &g_mid, false,
          "train step ordinal differs from its expected step position"},
      InvalidCyclicCase{
          "0", "5", "00000000", &in0, &tgt0, &g0, false,
          "cyclic train final step does not join update evidence"},
      InvalidCyclicCase{
          "0", "1", "00000000", &in0, &tgt0, &g_mid, false,
          "cyclic train final step does not join update evidence"},
      InvalidCyclicCase{
          "5", "5", "00000000", &in0, &tgt0, &g_mid, false,
          "cyclic train reports one final step record with valid session "
          "progress"},
      InvalidCyclicCase{
          "0", "2147483648", "00000001", &in1, &tgt1, &g_mid, false,
          "cyclic train reports one final step record with valid session "
          "progress"},
  };
  // When: the shared provenance validator inspects valid cyclic reports and
  // negative mutations.
  // Then: all valid cyclic reports pass and every contract mutation fails with
  // its exact refusal message.
  for (const auto &row : valid_cases) {
    const auto doc =
        cyclic_provenance_doc(row.before_count, row.after_count, g0, g_end,
                              row.ordinal, *row.input_sha, *row.target_sha,
                              *row.incoming_gen, g_end, row.duplicate);
    CHECK_NOTHROW(kamerton::runner::validate_train_step_records(doc, inputs));
  }
  for (const auto &row : invalid_cases) {
    const auto doc =
        cyclic_provenance_doc(row.before_count, row.after_count, g0, g_end,
                              row.ordinal, *row.input_sha, *row.target_sha,
                              *row.incoming_gen, g_end, row.duplicate);
    CHECK_THROWS_WITH_AS(
        kamerton::runner::validate_train_step_records(doc, inputs),
        row.expected_message, kamerton::runner::RunnerError);
  }
  const auto five_steps = cyclic_provenance_doc("0", "5", g0, g_end, "00000000",
                                                in0, tgt0, g_mid, g_end);
  auto repeated_inputs = inputs;
  repeated_inputs[3U] = {"step_00000001_input",
                         "kamerton:tensorpack:1.0",
                         "application/vnd.kamerton.tensorpack.v1",
                         "inputs/step_1_in",
                         "16",
                         in0};
  repeated_inputs[4U] = {"step_00000001_target",
                         "kamerton:tensorpack:1.0",
                         "application/vnd.kamerton.tensorpack.v1",
                         "inputs/step_1_tgt",
                         "16",
                         tgt0};
  CHECK_THROWS_WITH_AS(
      kamerton::runner::validate_train_step_records(five_steps,
                                                    repeated_inputs),
      "train sequence requires distinct (input, target) pair identities",
      kamerton::runner::RunnerError);
}

TEST_CASE("Should preserve contiguous one-shot refusal message when step "
          "ordinal or incoming generation breaks the chain") {
  // Given: fixed-horizon (non-cyclic) train inputs and a provenance record with
  // an out-of-position ordinal.
  auto inputs = cyclic_provenance_inputs();
  inputs.erase(inputs.begin());
  const std::string g0(64U, 'a');
  const std::string g1(64U, 'b');
  const std::string in1(64U, '4');
  const std::string tgt1(64U, '5');
  const auto bad_ordinal =
      cyclic_provenance_doc("0", "1", g0, g1, "00000001", in1, tgt1, g0, g1);
  // When: validate_train_step_records checks the fixed-horizon provenance.
  // Then: the contiguous-chain refusal message is preserved verbatim.
  CHECK_THROWS_WITH_AS(
      kamerton::runner::validate_train_step_records(bad_ordinal, inputs),
      "train steps must be contiguous with a joined generation chain",
      kamerton::runner::RunnerError);
}

TEST_CASE("Should refuse non-train producer reports when "
          "train_sequence_control is declared") {
  // Given: a valid producer report and a copy adding train_sequence_control.
  const auto entry = [](std::string_view name, bool tensor, char digest,
                        std::string_view path) {
    const std::string contract =
        tensor ? "kamerton:tensorpack:1.0" : "kamerton:optimizer_state:1.0";
    const std::string media =
        tensor ? "application/vnd.kamerton.tensorpack.v1" : "application/json";
    const std::string path_field =
        path.empty() ? "" : ",\"path\":\"" + std::string(path) + "\"";
    return "{\"byte_count\":\"16\",\"contract_id\":\"" + contract +
           "\",\"media_type\":\"" + media + "\",\"name\":\"" +
           std::string(name) + "\"" + path_field + ",\"sha256\":\"" +
           std::string(64U, digest) + "\"}";
  };
  const std::string g0(64U, 'a');
  const std::string g1(64U, 'b');
  const std::string freeze_id =
      "{\"byte_count\":\"16\",\"contract_id\":\"kamerton:engine_protocol:1.0\","
      "\"media_type\":\"application/json\",\"name\":\"freeze_selection\","
      "\"sha256\":\"" +
      std::string(64U, '9') + "\"}";
  const std::string freeze_ref =
      "{\"byte_count\":\"16\",\"contract_id\":\"kamerton:engine_protocol:1.0\","
      "\"media_type\":\"application/json\",\"name\":\"freeze_selection\","
      "\"path\":\"inputs/freeze.json\",\"sha256\":\"" +
      std::string(64U, '9') + "\"}";
  const std::string control_ref =
      "{\"byte_count\":\"64\",\"contract_id\":\"kamerton:engine_protocol:1.0\","
      "\"media_type\":\"application/json\",\"name\":\"train_sequence_control\","
      "\"path\":\"inputs/control.json\",\"sha256\":\"" +
      std::string(64U, '1') + "\"}";
  const std::string base_inputs =
      entry("parameters", true, '1', "in/p") + "," +
      entry("optimizer_state_tensorpack", true, '2', "in/ot") + "," +
      entry("optimizer_state", false, '3', "in/os") + "," +
      entry("neuron_reset_ledger", false, '4', "in/nr") + "," + freeze_ref;
  const std::string outputs =
      entry("next_parameters", true, '5', "out/p") + "," +
      entry("next_optimizer_state_tensorpack", true, '6', "out/ot") + "," +
      entry("next_optimizer_state", false, '7', "out/os") + "," +
      entry("next_neuron_reset_ledger", false, '8', "out/nr");
  const std::string prov_raw =
      "{\"update_evidence\":{\"after\":{\"neuron_reset_ledger\":" +
      entry("next_neuron_reset_ledger", false, '8', "") +
      ",\"optimizer_state\":" + entry("next_optimizer_state", false, '7', "") +
      ",\"optimizer_state_tensorpack\":" +
      entry("next_optimizer_state_tensorpack", true, '6', "") +
      ",\"parameter_generation_id\":\"" + g1 +
      "\",\"parameters\":" + entry("next_parameters", true, '5', "") +
      ",\"update_count\":\"1\"},\"before\":{\"neuron_reset_ledger\":" +
      entry("neuron_reset_ledger", false, '4', "") +
      ",\"optimizer_state\":" + entry("optimizer_state", false, '3', "") +
      ",\"optimizer_state_tensorpack\":" +
      entry("optimizer_state_tensorpack", true, '2', "") +
      ",\"parameter_generation_id\":\"" + g0 +
      "\",\"parameters\":" + entry("parameters", true, '1', "") +
      ",\"update_count\":\"0\"},\"freeze_selection_artifact_identity\":" +
      freeze_id + "}}";
  const auto provenance = std::get<json::JsonObject>(
      json::parse_protocol_json(bytes(prov_raw)).storage);
  // When: update evidence is validated for apply-optimizer and train-step.
  // Then: reports without train_sequence_control pass and those with it fail.
  for (const std::string_view verb : {"apply-optimizer", "train-step"}) {
    const auto make_report = [&](bool with_control) {
      const std::string raw = "{\"inputs\":[" + base_inputs +
                              (with_control ? "," + control_ref : "") +
                              "],\"outputs\":[" + outputs + "],\"verb\":\"" +
                              std::string(verb) + "\"}";
      return std::get<json::JsonObject>(
          json::parse_protocol_json(bytes(raw)).storage);
    };
    CHECK(kamerton::runner::validate_update_evidence_generation(
              make_report(false), provenance) == g1);
    CHECK_THROWS_WITH_AS(
        static_cast<void>(kamerton::runner::validate_update_evidence_generation(
            make_report(true), provenance)),
        "non-train producer report must not declare train_sequence_control",
        kamerton::runner::RunnerError);
  }
}
