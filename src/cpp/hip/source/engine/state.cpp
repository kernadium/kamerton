#include "kamerton/hip/engine/state.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "engine_internal.hpp"
#include "kamerton/hip/engine/engine.hpp"
#include "kamerton/hip/engine/engine_error.hpp"
#include "kamerton/hip/engine/materialization_capacity.hpp"
#include "kamerton/tensorpack/tensorpack.hpp"

namespace kamerton::hip::engine {
namespace {

using capacity::checked_add;
using capacity::checked_multiply;

[[nodiscard]] tensorpack::ResourceBudget
resource_budget(const configuration::ModelConfiguration &model) {
  return tensorpack::parameter_plan_resource_budget<
      EngineError, EngineErrorCode::resource_budget_overflow>(
      configuration::plan_parameter_shapes(model),
      [](const auto &plan, const auto &consume) {
        configuration::visit_parameter_prototypes(plan, consume);
      },
      [](std::uint64_t left, std::uint64_t right) {
        return checked_add(left, right);
      },
      [](std::uint64_t left, std::uint64_t right) {
        return checked_multiply(left, right);
      });
}

void require_registry_inventory(const configuration::ParameterShapePlan &plan,
                                const ParameterRegistry &registry) {
  configuration::require_parameter_registry_inventory<
      ParameterRegistry, EngineError,
      EngineErrorCode::parameter_inventory_mismatch>(plan, registry);
}

[[nodiscard]] std::vector<tensorpack::TensorRecord>
records_from_registry(const ParameterRegistry &registry) {
  std::vector<tensorpack::TensorRecord> records;
  records.reserve(registry.entries().size());
  for (const ParameterRegistryEntry &entry : registry.entries()) {
    records.push_back(tensorpack::make_binary32_tensor_record(
        entry.canonical_name(), entry.shape().dimensions(),
        entry.tensor().values(), [] {
          return EngineError(
              EngineErrorCode::resource_budget_overflow,
              "engine-state payload extent overflowed native size");
        }));
  }
  return records;
}

[[nodiscard]] std::vector<float>
binary32_values(const tensorpack::TensorRecord &record) {
  return tensorpack::decode_checked_binary32_values(record, [] {
    return EngineError(EngineErrorCode::parameter_inventory_mismatch,
                       "engine-state binary32 payload has a partial value");
  });
}

[[nodiscard]] ParameterRegistry
registry_from_records(const configuration::ParameterShapePlan &plan,
                      const tensorpack::TensorPack &pack) {
  std::vector<ParameterRegistryEntry> entries;
  entries.reserve(pack.records().size());
  tensorpack::for_each_plan_binary32_record<
      EngineError, EngineErrorCode::parameter_inventory_mismatch>(
      plan, pack, [&](const auto &descriptor, const auto &record) {
        entries.push_back(detail::ParameterRegistryBuilder::entry(
            descriptor, binary32_values(record)));
      });
  return detail::ParameterRegistryBuilder::registry(std::move(entries));
}

} // namespace

void adopt_parameters(InitializedEngine &engine, ParameterRegistry parameters) {
  if (!engine.parameter_revision_) {
    throw EngineError(EngineErrorCode::parameter_generation_mismatch,
                      "parameter adoption refuses a moved-from engine");
  }
  require_registry_inventory(
      configuration::plan_parameter_shapes(engine.model_configuration()),
      parameters);
  if (engine.parameter_revision_->value ==
      std::numeric_limits<std::uint64_t>::max()) {
    throw EngineError(EngineErrorCode::extent_unrepresentable,
                      "parameter adoption revision is exhausted");
  }
  // Both the registry's immutable finite values/fingerprint and generation
  // were validated by the existing candidate construction seam. Move their
  // ownership; do not encode, decode or reconstruct parameter tensors.
  engine.parameter_registry_ = std::move(parameters);
  ++engine.parameter_revision_->value;
}

EngineStateArtifact::EngineStateArtifact(
    std::uint64_t byte_count, std::string sha256,
    ParameterGenerationIdentity parameter_generation,
    std::string parameter_fingerprint_sha256)
    : EngineStateArtifactBase(
          byte_count, std::move(sha256), std::move(parameter_generation),
          std::move(parameter_fingerprint_sha256),
          "engine-state SHA-256 must be lowercase hexadecimal") {}

EngineStateDump dump_state(const InitializedEngine &engine) {
  return dump_state(engine.model_configuration(), engine.parameter_registry());
}

EngineStateDump dump_state(const configuration::ModelConfiguration &model,
                           const ParameterRegistry &parameters) {
  try {
    // Retained registry, TensorRecord payloads and encoded state coexist.
    capacity::require_state_materialization(
        model, 3U, 1U, capacity::query_host_materialization_limit());
    const configuration::ParameterShapePlan plan =
        configuration::plan_parameter_shapes(model);
    const tensorpack::ResourceBudget budget = resource_budget(model);
    require_registry_inventory(plan, parameters);
    const std::vector<tensorpack::TensorRecord> records =
        records_from_registry(parameters);
    std::vector<std::byte> bytes = tensorpack::write_tensor_pack_or_throw<
        EngineError, EngineErrorCode::tensorpack_refused>(records, budget);
    const std::uint64_t byte_count = static_cast<std::uint64_t>(bytes.size());
    EngineStateArtifact artifact(
        byte_count, tensorpack::hash_tensor_pack(bytes),
        parameters.generation_identity(), parameters.fingerprint_sha256());
    return EngineStateDump(std::move(bytes), std::move(artifact));
  } catch (const std::bad_alloc &) {
    throw EngineError(EngineErrorCode::allocation_failed,
                      "engine-state dump allocation failed");
  } catch (const std::length_error &) {
    throw EngineError(EngineErrorCode::extent_unrepresentable,
                      "engine-state dump extent is unrepresentable");
  }
}

void load_state(InitializedEngine &engine, std::span<const std::byte> bytes,
                const EngineStateArtifact &artifact) {
  if (bytes.size() != artifact.byte_count()) {
    throw EngineError(EngineErrorCode::artifact_byte_count_mismatch,
                      "engine-state bytes disagree with artifact byte count");
  }
  try {
    // Existing registry, input bytes, decoded pack and replacement coexist.
    capacity::require_state_materialization(
        engine.model_configuration(), 4U, 2U,
        capacity::query_host_materialization_limit());
    const configuration::ParameterShapePlan plan =
        configuration::plan_parameter_shapes(engine.model_configuration());
    const tensorpack::TensorPack pack = tensorpack::read_tensor_pack_or_throw<
        EngineError, EngineErrorCode::tensorpack_refused>(
        bytes, artifact.sha256(),
        resource_budget(engine.model_configuration()));
    ParameterRegistry candidate = registry_from_records(plan, pack);
    auto adopted = detail::ParameterRegistryBuilder::adopt_generation(
        std::move(candidate), artifact.parameter_generation_identity(),
        artifact.parameter_fingerprint_sha256());
    adopt_parameters(engine, std::move(adopted));
  } catch (const std::bad_alloc &) {
    throw EngineError(EngineErrorCode::allocation_failed,
                      "engine-state load allocation failed");
  } catch (const std::length_error &) {
    throw EngineError(EngineErrorCode::extent_unrepresentable,
                      "engine-state load extent is unrepresentable");
  }
}

std::uint64_t
maximum_parameter_state_bytes(const configuration::ModelConfiguration &model) {
  return resource_budget(model).maximum_file_bytes;
}

InitializedEngine
load_parameters(const configuration::AdmittedConfiguration &configuration,
                std::span<const std::byte> bytes,
                std::string_view expected_sha256) {
  // Input bytes, decoded pack and final FP32 registry coexist.
  capacity::require_state_materialization(
      configuration.model_configuration(), 3U, 1U,
      capacity::query_host_materialization_limit());
  const auto plan =
      configuration::plan_parameter_shapes(configuration.model_configuration());
  const auto pack = tensorpack::read_tensor_pack_or_throw<
      EngineError, EngineErrorCode::tensorpack_refused>(
      bytes, expected_sha256,
      resource_budget(configuration.model_configuration()));
  return InitializedEngine(registry_from_records(plan, pack),
                           configuration.model_configuration(),
                           configuration.workload_configuration(),
                           configuration.execution_configuration());
}

} // namespace kamerton::hip::engine
