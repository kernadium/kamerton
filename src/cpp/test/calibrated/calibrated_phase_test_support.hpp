#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../current_golden_test_support.hpp"
#include "calibrated_canonical_transport.hpp"
#include "kamerton/artifacts/publication.hpp"
#include "kamerton/configuration/configuration.hpp"
#include "kamerton/contracts/protocol/json.hpp"
#include "kamerton/tensorpack/tensorpack.hpp"

namespace kamerton::calibrated_test_support {

struct PhaseTarget final {
  std::string_view roster_id;
  std::string_view phase_id;
  bool has_optimizer = false;
};

struct GraphPhaseContext final {
  const kamerton::configuration::AdmittedConfiguration *config = nullptr;
  artifacts::ArtifactPayload parameters;
  artifacts::ArtifactPayload input;
  artifacts::ArtifactPayload target;
};

struct GraphPhaseOutputs final {
  std::vector<tensorpack::TensorRecord> activation_cache;
  std::vector<tensorpack::TensorRecord> backward_records;
};

struct OptimizerPhaseContext final {
  const kamerton::configuration::AdmittedConfiguration *config = nullptr;
  std::string parameter_generation_id;
  std::vector<std::uint64_t> frozen_ordinals;
  artifacts::ArtifactPayload parameters;
  artifacts::ArtifactPayload descriptor;
  artifacts::ArtifactPayload state_tensorpack;
  artifacts::ArtifactPayload ledger;
  artifacts::ArtifactPayload freeze_selection;
  artifacts::ArtifactPayload gradient_snapshot;
  artifacts::ArtifactPayload input;
  artifacts::ArtifactPayload target;
};

struct OptimizerPhaseOutputs final {
  std::vector<std::byte> parameters;
  std::vector<std::byte> descriptor;
  std::vector<std::byte> state;
  std::vector<std::byte> ledger;
};

[[nodiscard]] inline std::vector<std::byte>
copy_bytes(std::span<const std::byte> bytes) {
  return {bytes.begin(), bytes.end()};
}

[[nodiscard]] inline OptimizerPhaseOutputs
make_optimizer_phase_outputs(std::span<const std::byte> parameters,
                             std::span<const std::byte> descriptor,
                             std::span<const std::byte> state,
                             std::span<const std::byte> ledger) {
  return {
      .parameters = copy_bytes(parameters),
      .descriptor = copy_bytes(descriptor),
      .state = copy_bytes(state),
      .ledger = copy_bytes(ledger),
  };
}

[[nodiscard]] inline artifacts::ArtifactPayload
renamed_payload(const artifacts::ArtifactPayload &source,
                std::string role_name) {
  const auto &ref = source.reference();
  contracts::protocol::ArtifactReference renamed{
      std::move(role_name), ref.contract_id(), ref.media_type(),
      ref.path(),           ref.byte_count(),  ref.sha256()};
  return {std::move(renamed), copy_bytes(source.bytes())};
}

[[nodiscard]] inline std::string
forward_cache_source_name(std::string_view stored_name, bool mse_loss) {
  if ((mse_loss && stored_name == "prediction") ||
      (!mse_loss && stored_name == "logits")) {
    return "output";
  }
  if (stored_name == "final_normalization") {
    return "final_normalization.normalized";
  }
  constexpr std::string_view residual_suffix = ".next_residual_stream";
  if (stored_name.ends_with(residual_suffix)) {
    return std::string(stored_name.substr(0U, stored_name.size() -
                                                  residual_suffix.size())) +
           ".residual_stream";
  }
  constexpr std::string_view normalized_suffix = ".normalized";
  if (stored_name.ends_with(normalized_suffix)) {
    return std::string(stored_name.substr(0U, stored_name.size() -
                                                  normalized_suffix.size())) +
           ".normalization.normalized";
  }
  return std::string(stored_name);
}

[[nodiscard]] inline std::string
extract_parameter_generation_id(std::span<const std::byte> descriptor_bytes) {
  namespace wire = contracts::protocol::detail;
  const auto desc_doc = wire::parse_protocol_json(descriptor_bytes);
  const auto &desc_obj = wire::require_object(desc_doc, "optimizer descriptor");
  return wire::require_string(wire::required(desc_obj,
                                             "parameter_generation_id",
                                             "optimizer descriptor"),
                              "parameter_generation_id");
}

[[nodiscard]] inline GraphPhaseContext
make_graph_phase_context(const std::filesystem::path &repository,
                         const artifacts::ArtifactPayload &manifest,
                         const configuration::AdmittedConfiguration &config,
                         PhaseTarget target) {
  namespace fixture = current_golden_test_support;
  if (!target.has_optimizer && target.phase_id != "phase01") {
    throw std::runtime_error(
        "non-optimizer scenario unexpectedly requested non-phase01 phase");
  }
  const std::string param_role =
      target.has_optimizer
          ? std::string(target.phase_id) + "_starting_parameters"
          : std::string("initial_parameters");
  return {
      .config = &config,
      .parameters = fixture::case_artifact(repository, manifest, param_role),
      .input = renamed_payload(
          fixture::case_artifact(repository, manifest, "logical_input"),
          "input"),
      .target = renamed_payload(
          fixture::case_artifact(repository, manifest, "logical_target"),
          "target"),
  };
}

[[nodiscard]] inline std::vector<std::byte> build_expected_forward_pack(
    const std::filesystem::path &repository,
    const artifacts::ArtifactPayload &manifest,
    const configuration::AdmittedConfiguration &config,
    std::string_view phase_id,
    std::span<const tensorpack::TensorRecord> activation_cache) {
  std::unordered_map<std::string, const tensorpack::TensorRecord *>
      cache_by_name;
  for (const auto &record : activation_cache) {
    cache_by_name.emplace(record.name(), &record);
  }
  const bool mse_loss = config.workload_configuration().has_value() &&
                        config.workload_configuration()->loss_identity() ==
                            configuration::LossIdentity::mean_squared_error;
  const auto expected_fwd = read_tensorpack_bytes(
      current_golden_test_support::case_artifact(
          repository, manifest, std::string(phase_id) + "_expected_forward")
          .bytes());
  std::vector<tensorpack::TensorRecord> forward_records;
  forward_records.reserve(expected_fwd.records().size());
  for (const auto &expected_record : expected_fwd.records()) {
    const auto source_name =
        forward_cache_source_name(expected_record.name(), mse_loss);
    const auto found = cache_by_name.find(source_name);
    if (found == cache_by_name.end()) {
      throw std::runtime_error("GPU device cache omitted forward role: " +
                               expected_record.name());
    }
    const auto &src = *found->second;
    forward_records.emplace_back(
        expected_record.name(), src.element_data_type(),
        std::vector<std::uint64_t>(src.shape().begin(), src.shape().end()),
        copy_bytes(src.payload()));
  }
  return write_tensorpack_records(forward_records);
}

[[nodiscard]] inline OptimizerPhaseContext
make_optimizer_phase_context(const std::filesystem::path &repository,
                             const artifacts::ArtifactPayload &manifest,
                             const configuration::AdmittedConfiguration &config,
                             std::string_view phase_id) {
  namespace fixture = current_golden_test_support;
  const std::string prefix(phase_id);
  auto descriptor = fixture::case_artifact(
      repository, manifest, prefix + "_starting_optimizer_state");
  auto freeze = fixture::case_artifact(repository, manifest,
                                       prefix + "_freeze_selection");
  auto generation_id = extract_parameter_generation_id(descriptor.bytes());
  auto frozen_ordinals = parse_freeze_selection_ordinals(freeze.bytes());
  return {
      .config = &config,
      .parameter_generation_id = std::move(generation_id),
      .frozen_ordinals = std::move(frozen_ordinals),
      .parameters = fixture::case_artifact(repository, manifest,
                                           prefix + "_starting_parameters"),
      .descriptor = std::move(descriptor),
      .state_tensorpack = fixture::case_artifact(
          repository, manifest,
          prefix + "_starting_optimizer_state_tensorpack"),
      .ledger = fixture::case_artifact(
          repository, manifest, prefix + "_starting_neuron_reset_ledger"),
      .freeze_selection = std::move(freeze),
      .gradient_snapshot = fixture::case_artifact(
          repository, manifest, prefix + "_expected_gradient_snapshot"),
      .input = fixture::case_artifact(repository, manifest, "logical_input"),
      .target = fixture::case_artifact(repository, manifest, "logical_target"),
  };
}

struct SuiteClosureReport final {
  CanonicalJudgeOutcome outcome;
  std::vector<std::string> issues;
};

template <typename RunGraphPhase, typename RunOptimizerPhase>
[[nodiscard]] inline SuiteClosureReport
verify_bf16_six_scenario_suite(const std::filesystem::path &repository,
                               std::string_view execution_json,
                               const RunGraphPhase &run_graph_phase,
                               const RunOptimizerPhase &run_optimizer_phase) {
  auto outcome = judge_all_bf16_scenarios(
      repository, [&](const ScenarioInventory &scenario,
                      const artifacts::ArtifactPayload &manifest,
                      std::vector<CanonicalGraphPhaseRequest> &graphs,
                      std::vector<CanonicalOptimizerPhaseRequest> &opts) {
        const auto golden_config = current_golden_test_support::case_artifact(
            repository, manifest, "configuration");
        const auto config =
            bind_execution_configuration(golden_config.bytes(), execution_json);
        for (const auto phase : scenario.phases) {
          const PhaseTarget target{.roster_id = scenario.roster_id,
                                   .phase_id = phase,
                                   .has_optimizer = scenario.has_optimizer};
          const auto graph_ctx =
              make_graph_phase_context(repository, manifest, config, target);
          const auto graph_out = run_graph_phase(graph_ctx);
          graphs.push_back({
              .roster_id = std::string(scenario.roster_id),
              .phase_id = std::string(phase),
              .forward_pack = build_expected_forward_pack(
                  repository, manifest, config, phase,
                  graph_out.activation_cache),
              .backward_pack =
                  write_tensorpack_records(graph_out.backward_records),
          });
          if (scenario.has_optimizer) {
            const auto opt_ctx = make_optimizer_phase_context(
                repository, manifest, config, phase);
            auto opt_out = run_optimizer_phase(opt_ctx);
            opts.push_back({
                .roster_id = std::string(scenario.roster_id),
                .phase_id = std::string(phase),
                .parameters = std::move(opt_out.parameters),
                .descriptor = std::move(opt_out.descriptor),
                .state = std::move(opt_out.state),
                .ledger = std::move(opt_out.ledger),
            });
          }
        }
      });
  auto issues = verify_full_suite_closure(outcome, &std::cout);
  for (const auto &issue : issues) {
    std::cout << "[CLOSURE FAIL] " << issue << "\n";
  }
  return {.outcome = std::move(outcome), .issues = std::move(issues)};
}

} // namespace kamerton::calibrated_test_support
