#include "doctest/doctest.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../../../test/calibrated/calibrated_phase_test_support.hpp"
#include "../../source/engine/engine_internal.hpp"
#include "../../source/runner/forward_internal.hpp"
#include "../backend/optimizer/device_step_test_support.hpp"
#include "kamerton/artifacts/publication.hpp"
#include "kamerton/configuration/configuration.hpp"
#include "kamerton/dtypes/tensor.hpp"
#include "kamerton/hip/engine/engine.hpp"
#include "kamerton/hip/engine/state.hpp"
#include "kamerton/hip/optimizer/persistence.hpp"
#include "kamerton/hip/optimizer/state.hpp"
#include "kamerton/hip/optimizer/step.hpp"
#include "kamerton/tensorpack/serialization.hpp"
#include "kamerton/tensorpack/tensorpack.hpp"

namespace {

namespace cal = kamerton::calibrated_test_support;
namespace engine = kamerton::hip::engine;
namespace optimizer = kamerton::hip::optimizer;
namespace runner_detail = kamerton::hip::runner::detail;
namespace tp = kamerton::tensorpack;

constexpr std::string_view hip_bf16_gpu_execution_json =
    R"({"accumulation_dtype":"fp32","backend_id":"rocm_hip","compute_dtype":"bf16","configuration_id":"cpp_hip_rocm_gfx1151_bf16","device_id":"gfx1151","engine_id":"cpp_hip","master_dtype":"fp32","materialization_permission":"forbid","provider_id":"hipblaslt","storage_dtype":"bf16","target_id":"gpu"})";

[[nodiscard]] cal::GraphPhaseOutputs
run_gpu_graph_phase(const cal::GraphPhaseContext &ctx) {
  const auto owner = engine::load_parameters(
      *ctx.config, ctx.parameters.bytes(), ctx.parameters.reference().sha256());
  const std::vector<kamerton::artifacts::ArtifactPayload> inputs{ctx.input,
                                                                 ctx.target};
  auto computed = runner_detail::compute_device_backward_records(
      *ctx.config, inputs, owner, nullptr, true);
  std::vector<tp::TensorRecord> backward_records;
  backward_records.reserve(computed.backward.size() +
                           computed.gradients.size());
  for (const auto &record : computed.backward) {
    backward_records.push_back(record);
  }
  for (const auto &record : computed.gradients) {
    backward_records.push_back(record);
  }
  return {
      .activation_cache = std::move(computed.activation_cache),
      .backward_records = std::move(backward_records),
  };
}

[[nodiscard]] engine::GradientRegistry
load_gradient_registry(std::span<const std::byte> snapshot_bytes,
                       const engine::ParameterRegistry &parameters) {
  const auto pack = cal::read_tensorpack_bytes(snapshot_bytes);
  if (pack.records().size() != parameters.entries().size()) {
    throw std::runtime_error(
        "gradient snapshot record count differs from parameter plan");
  }
  std::vector<engine::GradientRegistryEntry> entries;
  entries.reserve(parameters.entries().size());
  for (const auto &entry : parameters.entries()) {
    const auto *record = pack.find(entry.canonical_name());
    if (record == nullptr) {
      throw std::runtime_error("gradient snapshot omitted parameter: " +
                               entry.canonical_name());
    }
    if (record->element_data_type() !=
        kamerton::dtypes::ElementDataType::binary32) {
      throw std::runtime_error("gradient snapshot record is not binary32: " +
                               entry.canonical_name());
    }
    if (!std::ranges::equal(record->shape(), entry.shape().dimensions())) {
      throw std::runtime_error("gradient snapshot record shape differs: " +
                               entry.canonical_name());
    }
    const auto expected_bytes =
        static_cast<std::size_t>(entry.shape().checked_element_count()) * 4U;
    if (record->payload().size() != expected_bytes) {
      throw std::runtime_error(
          "gradient snapshot payload byte count differs: " +
          entry.canonical_name());
    }
    std::vector<float> values;
    values.reserve(static_cast<std::size_t>(record->element_count()));
    std::size_t offset = 0U;
    while (offset < record->payload().size()) {
      const auto word = static_cast<std::uint32_t>(
          tp::serialization::read_unsigned(record->payload(), offset, 4U));
      values.push_back(std::bit_cast<float>(word));
    }
    entries.push_back(engine::detail::GradientRegistryBuilder::entry(
        entry.canonical_name(), kamerton::dtypes::OwnedTensor<float>(
                                    std::move(values), entry.shape())));
  }
  return engine::detail::GradientRegistryBuilder::build(parameters,
                                                        std::move(entries));
}

[[nodiscard]] cal::OptimizerPhaseOutputs
run_gpu_optimizer_phase(const cal::OptimizerPhaseContext &ctx) {
  auto owner = engine::load_parameters(*ctx.config, ctx.parameters.bytes(),
                                       ctx.parameters.reference().sha256());
  const engine::EngineStateArtifact authority(
      ctx.parameters.bytes().size(), ctx.parameters.reference().sha256(),
      engine::ParameterGenerationIdentity(ctx.parameter_generation_id),
      owner.parameter_registry().fingerprint_sha256());
  engine::load_state(owner, ctx.parameters.bytes(), authority);
  const optimizer::OptimizerStateArtifactPayloads payloads(
      *ctx.config, cal::copy_bytes(ctx.descriptor.bytes()),
      cal::copy_bytes(ctx.state_tensorpack.bytes()),
      cal::copy_bytes(ctx.ledger.bytes()));
  const auto state = optimizer::load_state(
      *ctx.config, owner.parameter_registry(), payloads,
      optimizer::PayloadIdentity(ctx.descriptor.bytes().size(),
                                 ctx.descriptor.reference().sha256()));
  const optimizer::OptimizerFreezeSelection freeze(ctx.frozen_ordinals);
  const auto gradients = load_gradient_registry(ctx.gradient_snapshot.bytes(),
                                                owner.parameter_registry());
  const optimizer::OptimizerStepContentIdentities content{
      .input_sha256 = ctx.input.reference().sha256(),
      .target_sha256 = ctx.target.reference().sha256(),
      .freeze_selection_sha256 = ctx.freeze_selection.reference().sha256(),
  };
  const auto published =
      optimizer::device_step_test_support::apply_device_optimizer_step(
          *ctx.config, content, owner.parameter_registry(), gradients,
          state.optimizer_state(), freeze);
  const auto param_dump = engine::dump_state(ctx.config->model_configuration(),
                                             published.parameter_registry());
  const auto state_dump = optimizer::dump_state(
      *ctx.config, published.parameter_registry(),
      optimizer::OptimizerStateAndLedger(
          published.optimizer_state(), state.neuron_reset_generation_ledger()));
  const auto &out = state_dump.payloads();
  return cal::make_optimizer_phase_outputs(
      param_dump.bytes(), out.descriptor_bytes(), out.state_tensorpack_bytes(),
      out.neuron_reset_generation_ledger_bytes());
}

TEST_CASE("Should match all six BF16 stored-answer scenarios under TOL-001 "
          "when the HIP GPU route executes") {
  // Given: all six authenticated BF16 scenarios bound to the HIP GPU BF16
  // execution route cpp_hip_rocm_gfx1151_bf16.
  const std::filesystem::path repository{KAMERTON_RUNNER_REPOSITORY};

  // When: every GPU graph phase and GPU optimizer apply runs and is judged by
  // the canonical Python TOL-001 judge with two-way suite closure enabled.
  const auto report = cal::verify_bf16_six_scenario_suite(
      repository, hip_bf16_gpu_execution_json, run_gpu_graph_phase,
      run_gpu_optimizer_phase);

  // Then: every scenario matches the live calibration.json control-screen
  // counts with exact two-way role-key closure and zero failures.
  INFO(report.outcome.stderr_text);
  CHECK(report.issues.empty());
}

} // namespace
