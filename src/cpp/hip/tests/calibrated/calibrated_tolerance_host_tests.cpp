#include "doctest/doctest.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "../../../test/calibrated/calibrated_canonical_transport.hpp"
#include "../../../test/calibrated/calibrated_mutation_test_support.hpp"
#include "../../../test/current_golden_test_support.hpp"

namespace {

namespace cal = kamerton::calibrated_test_support;
namespace fixture = kamerton::current_golden_test_support;

void expect_true(bool condition, const char *message) {
  INFO(message);
  CHECK(condition);
}

struct ExpectedRoleFailure final {
  std::string_view role_name;
  std::string_view reason;
};

[[nodiscard]] bool has_failure_reason(const cal::CanonicalGroupVerdict &group,
                                      ExpectedRoleFailure expected) {
  return std::ranges::any_of(group.roles, [&](const auto &role) {
    return role.name == expected.role_name && role.status == "fail" &&
           std::ranges::find(role.failure_reason_ids, expected.reason) !=
               role.failure_reason_ids.end();
  });
}

[[nodiscard]] bool has_failed_role(const cal::CanonicalGroupVerdict &group,
                                   std::string_view role_name) {
  return std::ranges::any_of(group.roles, [&](const auto &role) {
    return role.name == role_name && role.status == "fail";
  });
}

struct CanonicalPhaseBatch final {
  std::vector<cal::CanonicalGraphPhaseRequest> graph;
  std::vector<cal::CanonicalOptimizerPhaseRequest> optimizer;
};

[[nodiscard]] CanonicalPhaseBatch
collect_canonical_bf16_suite(const std::filesystem::path &repository) {
  CanonicalPhaseBatch batch;
  for (const auto &scenario : cal::all_bf16_scenarios()) {
    const auto manifest =
        fixture::case_manifest(repository, scenario.roster_id, "bf16");
    for (const auto phase : scenario.phases) {
      const std::string prefix(phase);
      batch.graph.push_back({
          .roster_id = std::string(scenario.roster_id),
          .phase_id = prefix,
          .forward_pack = cal::load_case_bytes(repository, manifest,
                                               prefix + "_expected_forward"),
          .backward_pack = cal::load_case_bytes(repository, manifest,
                                                prefix + "_expected_backward"),
      });
      if (scenario.has_optimizer) {
        batch.optimizer.push_back({
            .roster_id = std::string(scenario.roster_id),
            .phase_id = prefix,
            .parameters = cal::load_case_bytes(repository, manifest,
                                               prefix + "_next_parameters"),
            .descriptor = cal::load_case_bytes(
                repository, manifest, prefix + "_next_optimizer_state"),
            .state = cal::load_case_bytes(
                repository, manifest,
                prefix + "_next_optimizer_state_tensorpack"),
            .ledger = cal::load_case_bytes(
                repository, manifest, prefix + "_next_neuron_reset_ledger"),
        });
      }
    }
  }
  return batch;
}

TEST_CASE(
    "Should authenticate and pass all six BF16 scenarios through the "
    "canonical TOL-001 judge when canonical stored records are submitted") {
  // Given: all authenticated BF16 graph and optimizer phases in
  // KAMERTON_ANSWERS_ROOT collected across every scenario in the suite, plus a
  // complete six-scenario copy with one planted 1a prediction fault.
  const std::filesystem::path repository{KAMERTON_RUNNER_REPOSITORY};
  const auto suite = collect_canonical_bf16_suite(repository);
  auto faulted_graph = suite.graph;
  for (auto &phase : faulted_graph) {
    if (phase.roster_id == "1a" && phase.phase_id == "phase01") {
      phase.forward_pack =
          cal::mutate_pack_bf16_bits(phase.forward_pack, "prediction", 0x0400U);
      break;
    }
  }

  // When: both the clean and single-fault six-scenario suites run through the
  // canonical Python TOL-001 judge with two-way suite phase closure enabled.
  const auto clean = cal::run_canonical_judge_full_suite(
      repository, suite.graph, suite.optimizer);
  const auto faulted = cal::run_canonical_judge_full_suite(
      repository, faulted_graph, suite.optimizer);

  // Then: the clean suite matches every calibration.json count with zero
  // issues, while the complete single-fault suite reports only 1a mismatch.
  INFO(clean.stderr_text);
  expect_true(cal::verify_full_suite_closure(clean).empty(),
              "full-suite calibration closure mismatch");
  INFO(faulted.stderr_text);
  const auto faulted_issues = cal::verify_full_suite_closure(faulted);
  expect_true(faulted.exit_code == 0 && faulted_issues.size() == 1U &&
                  faulted_issues.front() == "scenario closure mismatch for 1a",
              "single-fault full-suite closure must report only 1a mismatch");
}

[[nodiscard]] CanonicalPhaseBatch
build_numerical_negative_batch(const std::filesystem::path &repository) {
  const auto case_1a_manifest =
      fixture::case_manifest(repository, "1a", "bf16");
  const auto fwd_1a = cal::load_case_bytes(repository, case_1a_manifest,
                                           "phase01_expected_forward");
  const auto bwd_1a = cal::load_case_bytes(repository, case_1a_manifest,
                                           "phase01_expected_backward");

  const auto case_1_adv_manifest =
      fixture::case_manifest(repository, "1-adv", "bf16");
  const auto fwd_adv = cal::load_case_bytes(repository, case_1_adv_manifest,
                                            "apply01_expected_forward");
  const auto bwd_adv = cal::load_case_bytes(repository, case_1_adv_manifest,
                                            "apply01_expected_backward");
  const auto next_params = cal::load_case_bytes(repository, case_1_adv_manifest,
                                                "apply01_next_parameters");
  const auto next_desc = cal::load_case_bytes(repository, case_1_adv_manifest,
                                              "apply01_next_optimizer_state");
  const auto next_state =
      cal::load_case_bytes(repository, case_1_adv_manifest,
                           "apply01_next_optimizer_state_tensorpack");
  const auto next_ledger = cal::load_case_bytes(
      repository, case_1_adv_manifest, "apply01_next_neuron_reset_ledger");
  const auto bad_cohort_state = cal::perturb_first_f32_ulp(
      next_state, "optimizer_state.first_beta_product");
  const auto bad_cohort_desc = cal::rebind_descriptor_state_identity(
      {.descriptor_bytes = next_desc, .state_bytes = bad_cohort_state});

  return {
      .graph =
          {
              {.roster_id = "1a",
               .phase_id = "phase01",
               .forward_pack =
                   cal::mutate_pack_bf16_bits(fwd_1a, "prediction", 0x0400U),
               .backward_pack = cal::mutate_pack_first_f32(
                   bwd_1a, "output_projection.weight", 10.0F)},
              {.roster_id = "1a",
               .phase_id = "phase01",
               .forward_pack = fwd_1a,
               .backward_pack = cal::mutate_pack_first_f32(
                   bwd_1a, "output_projection.weight",
                   std::numeric_limits<float>::quiet_NaN())},
              {.roster_id = "1a",
               .phase_id = "phase01",
               .forward_pack = fwd_1a,
               .backward_pack = cal::mutate_pack_first_f32(
                   bwd_1a, "output_projection.weight",
                   std::numeric_limits<float>::infinity())},
              {.roster_id = "1-adv",
               .phase_id = "apply01",
               .forward_pack = fwd_adv,
               .backward_pack = cal::mutate_pack_first_f32(
                   bwd_adv, "blocks.00000000.down_projection.weight",
                   1.0e-30F)},
          },
      .optimizer =
          {
              {.roster_id = "1-adv",
               .phase_id = "apply01",
               .parameters = next_params,
               .descriptor = bad_cohort_desc,
               .state = bad_cohort_state,
               .ledger = next_ledger},
              {.roster_id = "1-adv",
               .phase_id = "apply01",
               .parameters =
                   cal::load_case_bytes(repository, case_1_adv_manifest,
                                        "apply01_starting_parameters"),
               .descriptor =
                   cal::load_case_bytes(repository, case_1_adv_manifest,
                                        "apply01_starting_optimizer_state"),
               .state = cal::load_case_bytes(
                   repository, case_1_adv_manifest,
                   "apply01_starting_optimizer_state_tensorpack"),
               .ledger = cal::load_case_bytes(
                   repository, case_1_adv_manifest,
                   "apply01_starting_neuron_reset_ledger")},
          },
  };
}

TEST_CASE("Should reject planted numerical and optimizer defects through the "
          "canonical TOL-001 judge when mutated candidates are submitted") {
  // Given: authenticated canonical payloads for 1a (graph) and 1-adv (graph +
  // optimizer) mutated for numerical, nonfinite, exact-zero, cohort, and
  // update-count negative controls.
  const std::filesystem::path repository{KAMERTON_RUNNER_REPOSITORY};
  const auto planted = build_numerical_negative_batch(repository);

  // When: all numerical and exact negative controls run in one canonical judge
  // batch.
  const auto numerical = cal::run_canonical_judge_batch(
      repository, planted.graph, planted.optimizer);

  // Then: every planted defect fails under its exact TOL-001 failure class.
  INFO(numerical.stderr_text);
  expect_true(numerical.exit_code == 0, "numerical batch should emit verdicts");
  expect_true(numerical.groups.size() == 10U,
              "expected 8 graph + 2 optimizer verdict groups");
  expect_true(has_failed_role(numerical.groups.at(0U), "prediction"),
              "mutated 1a BF16 prediction must fail");
  expect_true(has_failure_reason(numerical.groups.at(1U),
                                 {.role_name = "output_projection.weight",
                                  .reason = "normwise_limit"}),
              "mutated 1a FP32 gradient must fail normwise_limit");
  expect_true(has_failure_reason(numerical.groups.at(3U),
                                 {.role_name = "output_projection.weight",
                                  .reason = "nonfinite_candidate"}),
              "NaN candidate must fail nonfinite_candidate");
  expect_true(has_failure_reason(numerical.groups.at(5U),
                                 {.role_name = "output_projection.weight",
                                  .reason = "nonfinite_candidate"}),
              "Inf candidate must fail nonfinite_candidate");
  expect_true(
      has_failure_reason(numerical.groups.at(7U),
                         {.role_name = "blocks.00000000.down_projection.weight",
                          .reason = "exact_zero"}),
      "perturbed zero-site gradient must fail exact_zero");
  expect_true(
      has_failure_reason(numerical.groups.at(8U),
                         {.role_name = "optimizer_state.first_beta_product",
                          .reason = "exact_cohort_product"}),
      "perturbed cohort beta product must fail exact_cohort_product");
  expect_true(
      std::ranges::find(numerical.groups.at(9U).exact_failure_reason_ids,
                        std::string_view("exact_update_count")) !=
          numerical.groups.at(9U).exact_failure_reason_ids.end(),
      "wrong optimizer update_count must fail exact_update_count");
  const auto tally = cal::tally_canonical_groups(numerical.groups);
  expect_true(tally.at("1a").fail == 4U,
              "tally helper must count all 4 planted 1a failures");
  expect_true(tally.at("1-adv").fail >= 2U,
              "tally helper must count planted 1-adv role failures");
  expect_true(tally.at("1-adv").exact_failures == 1U,
              "tally helper must count planted 1-adv exact_update_count");
}

TEST_CASE("Should refuse shape and dtype violations on graph and optimizer "
          "no-evidence roles when control-gap records are structurally "
          "mutated") {
  // Given: authenticated canonical payloads for 1a and 2a mutated on graph
  // and optimizer control-gap no-evidence roles.
  const std::filesystem::path repository{KAMERTON_RUNNER_REPOSITORY};
  const auto case_1a_manifest =
      fixture::case_manifest(repository, "1a", "bf16");
  const auto fwd_1a = cal::load_case_bytes(repository, case_1a_manifest,
                                           "phase01_expected_forward");
  const auto bwd_1a = cal::load_case_bytes(repository, case_1a_manifest,
                                           "phase01_expected_backward");
  const auto case_2a_manifest =
      fixture::case_manifest(repository, "2a", "bf16");
  const auto opt_state_2a = cal::transpose_pack_record_shape(
      cal::load_case_bytes(repository, case_2a_manifest,
                           "apply04_next_optimizer_state_tensorpack"),
      "blocks.00000000.down_projection.weight.second_moment");
  const auto opt_desc_2a = cal::rebind_descriptor_state_identity(
      {.descriptor_bytes = cal::load_case_bytes(repository, case_2a_manifest,
                                                "apply04_next_optimizer_state"),
       .state_bytes = opt_state_2a});

  // When: shape and dtype defects on no-evidence roles run through the judge.
  const auto shape_refusal = cal::run_canonical_judge_batch(
      repository,
      std::vector<cal::CanonicalGraphPhaseRequest>{{
          .roster_id = "1a",
          .phase_id = "phase01",
          .forward_pack = fwd_1a,
          .backward_pack = cal::transpose_pack_record_shape(
              bwd_1a, "blocks.00000000.down_projection.weight"),
      }},
      {});
  const auto dtype_refusal = cal::run_canonical_judge_batch(
      repository,
      std::vector<cal::CanonicalGraphPhaseRequest>{{
          .roster_id = "1a",
          .phase_id = "phase01",
          .forward_pack = fwd_1a,
          .backward_pack = cal::retype_pack_record_f32_to_bf16(
              bwd_1a, "blocks.00000000.down_projection.weight"),
      }},
      {});
  const auto opt_no_evidence_refusal = cal::run_canonical_judge_batch(
      repository, {},
      std::vector<cal::CanonicalOptimizerPhaseRequest>{{
          .roster_id = "2a",
          .phase_id = "apply04",
          .parameters = cal::load_case_bytes(repository, case_2a_manifest,
                                             "apply04_next_parameters"),
          .descriptor = opt_desc_2a,
          .state = opt_state_2a,
          .ledger = cal::load_case_bytes(repository, case_2a_manifest,
                                         "apply04_next_neuron_reset_ledger"),
      }});

  // Then: the canonical judge refuses every graph and optimizer no-evidence
  // structural defect with concrete diagnostic reasons.
  expect_true(shape_refusal.exit_code != 0 &&
                  shape_refusal.stderr_text.find("dtype or shape differs") !=
                      std::string::npos,
              "wrong shape on control-gap role must be refused");
  expect_true(dtype_refusal.exit_code != 0 &&
                  dtype_refusal.stderr_text.find("dtype or shape differs") !=
                      std::string::npos,
              "wrong dtype on control-gap role must be refused");
  INFO(opt_no_evidence_refusal.stderr_text);
  expect_true(opt_no_evidence_refusal.exit_code != 0 &&
                  opt_no_evidence_refusal.stderr_text.find("shape") !=
                      std::string::npos,
              "wrong shape on optimizer no_evidence role must be refused");
}

TEST_CASE("Should refuse omitted roles, incomplete suites, and unexpected "
          "no-evidence reasons when canonical closure contracts are violated") {
  // Given: authenticated 1a payloads with an omitted forward role, an
  // incomplete suite request, and synthetic malformed verdict groups.
  const std::filesystem::path repository{KAMERTON_RUNNER_REPOSITORY};
  const auto case_1a_manifest =
      fixture::case_manifest(repository, "1a", "bf16");
  const auto fwd_1a = cal::load_case_bytes(repository, case_1a_manifest,
                                           "phase01_expected_forward");
  const auto bwd_1a = cal::load_case_bytes(repository, case_1a_manifest,
                                           "phase01_expected_backward");

  // When: omission, incomplete-suite, and bogus-verdict checks run.
  const auto omission_refusal = cal::run_canonical_judge_batch(
      repository,
      std::vector<cal::CanonicalGraphPhaseRequest>{{
          .roster_id = "1a",
          .phase_id = "phase01",
          .forward_pack = cal::omit_pack_record(fwd_1a, "prediction"),
          .backward_pack = bwd_1a,
      }},
      {});
  const auto incomplete_suite = cal::run_canonical_judge_full_suite(
      repository,
      std::vector<cal::CanonicalGraphPhaseRequest>{{
          .roster_id = "1a",
          .phase_id = "phase01",
          .forward_pack = fwd_1a,
          .backward_pack = bwd_1a,
      }},
      {});
  const auto run_raw_request = [&](std::string_view raw_json) {
    const cal::ScopedTempDirectory workspace("kamerton-cpp-bridge-neg");
    const auto req_path = workspace.path / "request.json";
    cal::write_binary_file(req_path, std::as_bytes(std::span<const char>(
                                         raw_json.data(), raw_json.size())));
    return cal::spawn_canonical_bridge({
        .repository = repository,
        .request = req_path,
        .response = workspace.path / "response.json",
        .stderr_log = workspace.path / "stderr.txt",
    });
  };
  const auto [missing_flag_rc, missing_flag_err] =
      run_raw_request(R"({"items":[]})");
  const auto [nonbool_flag_rc, nonbool_flag_err] =
      run_raw_request(R"({"items":[],"verify_full_suite":"false"})");
  cal::CanonicalGroupVerdict bogus;
  bogus.roster_id = "1a";
  bogus.expected_names = {"prediction"};
  bogus.roles.push_back({.name = "prediction",
                         .status = "no_evidence",
                         .reason_id = "unexpected_reason",
                         .error_norm = "",
                         .effective_limit = "",
                         .failure_reason_ids = {}});
  const auto bogus_tally = cal::tally_canonical_groups({bogus});
  auto missing_role = bogus;
  missing_role.expected_names.emplace_back("loss");

  // Then: closure refusals match expected diagnostics and tally rejects
  // non-control-gap no_evidence reasons.
  expect_true(omission_refusal.exit_code != 0 &&
                  omission_refusal.stderr_text.find("role closure differs") !=
                      std::string::npos,
              "omitted mandatory graph role must be refused");
  expect_true(incomplete_suite.exit_code != 0 &&
                  incomplete_suite.stderr_text.find("closure mismatch") !=
                      std::string::npos,
              "incomplete suite phase table must be refused");
  expect_true(missing_flag_rc != 0 &&
                  missing_flag_err.find(
                      "request must provide boolean verify_full_suite") !=
                      std::string::npos,
              "omitted verify_full_suite must fail closed");
  expect_true(nonbool_flag_rc != 0 &&
                  nonbool_flag_err.find(
                      "request must provide boolean verify_full_suite") !=
                      std::string::npos,
              "non-boolean verify_full_suite must fail closed");
  expect_true(bogus_tally.at("1a").fail == 1U &&
                  bogus_tally.at("1a").no_evidence == 0U,
              "unexpected no_evidence reason_id must count as failure");
  CHECK_THROWS_AS(cal::verify_group_key_closure(missing_role),
                  std::runtime_error);
}

TEST_CASE("Should bind engine-supplied execution profiles and parse freeze "
          "ordinals when shared calibrated transport helpers execute") {
  // Given: a retained golden configuration alongside a Kokkos execution profile
  // plus valid and malformed freeze-selection JSON payloads.
  const std::filesystem::path repository{KAMERTON_RUNNER_REPOSITORY};
  const auto manifest = fixture::case_manifest(repository, "1a", "bf16");
  const auto golden_config =
      fixture::case_artifact(repository, manifest, "configuration");
  constexpr std::string_view kokkos_exec_json =
      R"({"accumulation_dtype":"fp32","backend_id":"kokkos_hip","compute_dtype":"bf16","configuration_id":"cpp_kokkos_rocm_gfx1151_bf16","device_id":"gfx1151","engine_id":"cpp_kokkos","master_dtype":"fp32","materialization_permission":"forbid","provider_id":"hipblaslt","storage_dtype":"bf16","target_id":"gpu"})";
  constexpr std::string_view valid_freeze =
      R"({"frozen_cohort_ordinals":["0","3","7"]})";
  constexpr std::string_view bad_freeze =
      R"({"frozen_cohort_ordinals":["0","not_a_number"]})";

  // When: bind_execution_configuration and parse_freeze_selection_ordinals run.
  const auto admitted = cal::bind_execution_configuration(golden_config.bytes(),
                                                          kokkos_exec_json);
  const auto ordinals = cal::parse_freeze_selection_ordinals(std::as_bytes(
      std::span<const char>(valid_freeze.data(), valid_freeze.size())));

  // Then: the engine-supplied execution profile and parsed ordinals are
  // preserved while non-numeric ordinals refuse.
  CHECK(admitted.execution_configuration().target().engine_id == "cpp_kokkos");
  CHECK(admitted.execution_configuration().target().configuration_id ==
        "cpp_kokkos_rocm_gfx1151_bf16");
  CHECK(ordinals == std::vector<std::uint64_t>{0U, 3U, 7U});
  CHECK_THROWS_AS(
      static_cast<void>(cal::parse_freeze_selection_ordinals(std::as_bytes(
          std::span<const char>(bad_freeze.data(), bad_freeze.size())))),
      std::runtime_error);
}

} // namespace
