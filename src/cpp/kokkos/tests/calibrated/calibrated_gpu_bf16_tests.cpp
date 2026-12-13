#include "doctest/doctest.h"

#include <Kokkos_Core.hpp>

#include <filesystem>
#include <string_view>
#include <utility>
#include <vector>

#include "../../../test/calibrated/calibrated_phase_test_support.hpp"
#include "../../source/runner/artifact_io.hpp"
#include "../../source/runner/selftest/graph_selftest_execution.hpp"
#include "../../source/runner/training/training_request.hpp"
#include "kamerton/configuration/optimizer_state_descriptor.hpp"
#include "kamerton/contracts/protocol/content_identity.hpp"
#include "kamerton/kokkos/engine/engine.hpp"
#include "kamerton/kokkos/engine/gradient_state.hpp"
#include "kamerton/kokkos/engine/state.hpp"
#include "kamerton/kokkos/optimizer/persistence.hpp"
#include "kamerton/kokkos/optimizer/step.hpp"
#include "kamerton/kokkos/runner/training.hpp"
#include "kamerton/tensorpack/tensorpack.hpp"

namespace {

namespace cal = kamerton::calibrated_test_support;
namespace engine = kamerton::kokkos::engine;
namespace optimizer = kamerton::kokkos::optimizer;
namespace protocol = kamerton::contracts::protocol;
namespace runner = kamerton::kokkos::runner;
namespace runner_detail = kamerton::kokkos::runner::detail;
namespace tp = kamerton::tensorpack;

#ifdef KOKKOS_ENABLE_HIP
constexpr std::string_view kokkos_bf16_execution_json =
    R"({"accumulation_dtype":"fp32","backend_id":"kokkos_hip","compute_dtype":"bf16","configuration_id":"cpp_kokkos_rocm_gfx1151_bf16","device_id":"gfx1151","engine_id":"cpp_kokkos","master_dtype":"fp32","materialization_permission":"forbid","provider_id":"project_owned_kokkos","storage_dtype":"bf16","target_id":"gpu"})";
#elifdef KOKKOS_ENABLE_OPENMP
constexpr std::string_view kokkos_bf16_execution_json =
    R"({"accumulation_dtype":"fp32","backend_id":"kokkos_openmp","compute_dtype":"bf16","configuration_id":"cpp_kokkos_openmp_cpu_bf16","device_id":"openmp_cpu","engine_id":"cpp_kokkos","master_dtype":"fp32","materialization_permission":"forbid","provider_id":"project_owned_kokkos","storage_dtype":"bf16","target_id":"cpu"})";
#endif

[[nodiscard]] cal::GraphPhaseOutputs
run_kokkos_gpu_graph_phase(const cal::GraphPhaseContext &ctx) {
  auto owner = engine::load_parameters(*ctx.config, ctx.parameters.bytes(),
                                       ctx.parameters.reference().sha256());
  auto computed = runner_detail::execute_private_graph(
      *ctx.config, owner, ctx.input, ctx.target, true);
  const auto grad_pack = cal::read_tensorpack_bytes(
      engine::dump_gradients(computed.backward.gradient_registry()));
  std::vector<tp::TensorRecord> backward_records;
  backward_records.reserve(2U + grad_pack.records().size());
  backward_records.push_back(
      runner_detail::tensor_record("loss", computed.backward.loss()));
  backward_records.push_back(runner_detail::tensor_record(
      "input_gradient", computed.backward.input_gradient()));
  for (const auto &record : grad_pack.records()) {
    backward_records.push_back(record);
  }
  return {
      .activation_cache = std::move(computed.activation_cache),
      .backward_records = std::move(backward_records),
  };
}

[[nodiscard]] cal::OptimizerPhaseOutputs
run_kokkos_gpu_optimizer_phase(const cal::OptimizerPhaseContext &ctx) {
  auto owner = engine::load_parameters(*ctx.config, ctx.parameters.bytes(),
                                       ctx.parameters.reference().sha256());
  const auto current = engine::dump_state(owner);
  const engine::EngineStateArtifact authority(
      ctx.parameters.bytes().size(), ctx.parameters.reference().sha256(),
      engine::ParameterGenerationIdentity(ctx.parameter_generation_id),
      current.artifact().parameter_fingerprint(),
      ctx.config->model_configuration());
  engine::load_state(owner, ctx.parameters.bytes(), authority);
  auto checkpoint = optimizer::load_checkpoint(
      *ctx.config, owner.parameter_registry(), ctx.descriptor.bytes(),
      ctx.state_tensorpack.bytes(), ctx.ledger.bytes(),
      kamerton::configuration::PayloadIdentity(
          ctx.descriptor.bytes().size(), ctx.descriptor.reference().sha256()));
  const optimizer::OptimizerFreezeSelection freeze(ctx.frozen_ordinals);
  const auto gradients =
      engine::load_gradients(owner, ctx.gradient_snapshot.bytes(),
                             ctx.gradient_snapshot.reference().sha256(),
                             ctx.input.reference().sha256());
  const auto tx_id = runner_detail::transaction_identity(
      *ctx.config, protocol::content_identity(ctx.input.reference()),
      protocol::content_identity(ctx.target.reference()),
      protocol::content_identity(ctx.freeze_selection.reference()));
  auto candidate = optimizer::apply_step(
      ctx.config->model_configuration(), *ctx.config->optimizer_configuration(),
      owner.parameter_registry(), gradients, checkpoint.optimizer_state, freeze,
      tx_id);
  static_cast<void>(runner::adopt_optimizer_candidate(
      owner, checkpoint.optimizer_state, std::move(candidate)));
  const auto param_dump = engine::dump_state(owner);
  auto next_checkpoint = optimizer::dump_checkpoint(
      *ctx.config, owner.parameter_registry(), checkpoint.optimizer_state,
      checkpoint.ledger_state);
  return {
      .parameters = cal::copy_bytes(param_dump.bytes()),
      .descriptor = std::move(next_checkpoint.descriptor_bytes),
      .state = std::move(next_checkpoint.state_tensorpack_bytes),
      .ledger = std::move(next_checkpoint.neuron_reset_generation_ledger_bytes),
  };
}

TEST_CASE("Should match all six BF16 stored-answer scenarios under TOL-001 "
          "when the Kokkos GPU route executes") {
  // Given: all six authenticated BF16 scenarios bound to the active Kokkos BF16
  // execution route.
  const std::filesystem::path repository{KAMERTON_RUNNER_REPOSITORY};

  // When: every Kokkos graph phase and optimizer apply runs and is judged by
  // the canonical Python TOL-001 judge with two-way suite closure.
  const auto report = cal::verify_bf16_six_scenario_suite(
      repository, kokkos_bf16_execution_json, run_kokkos_gpu_graph_phase,
      run_kokkos_gpu_optimizer_phase);

  // Then: every scenario matches the live calibration.json control-screen
  // counts with exact two-way role-key closure and zero failures.
  INFO(report.outcome.stderr_text);
  CHECK(report.issues.empty());
}

} // namespace
