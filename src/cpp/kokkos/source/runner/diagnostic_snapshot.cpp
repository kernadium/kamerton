#include "kamerton/kokkos/runner/diagnostic_snapshot.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <span>
#include <vector>

#include "kamerton/configuration/parameter_shape_plan.hpp"
#include "kamerton/contracts/element_data_type.hpp"
#include "kamerton/diagnostics/error.hpp"
#include "kamerton/kokkos/engine/engine.hpp"
#include "kamerton/kokkos/engine/error.hpp"
#include "kamerton/kokkos/engine/state.hpp"
#include "kamerton/tensorpack/serialization.hpp"
#include "kamerton/tensorpack/tensorpack.hpp"

namespace kamerton::kokkos::runner {
namespace {

namespace shared_diagnostics = ::kamerton::diagnostics;

[[nodiscard]] std::size_t native_size(std::uint64_t value) {
  if (value > std::numeric_limits<std::size_t>::max()) {
    throw shared_diagnostics::DiagnosticError(
        shared_diagnostics::DiagnosticErrorCode::parameter_extent_mismatch,
        "diagnostic parameter inventory exceeds native size");
  }
  return static_cast<std::size_t>(value);
}

[[nodiscard]] std::uint32_t wire_count(std::uint64_t value) {
  if (value > std::numeric_limits<std::uint32_t>::max()) {
    throw shared_diagnostics::DiagnosticError(
        shared_diagnostics::DiagnosticErrorCode::parameter_extent_mismatch,
        "diagnostic parameter inventory exceeds TensorPack count range");
  }
  return static_cast<std::uint32_t>(value);
}

[[nodiscard]] std::vector<double>
binary32_values(const ::kamerton::tensorpack::TensorRecord &record) {
  const std::span<const std::byte> payload = record.payload();
  std::vector<double> values;
  values.reserve(payload.size() / sizeof(float));
  ::kamerton::tensorpack::serialization::for_each_binary32(
      payload, [&values](float value) {
        if (!std::isfinite(value)) {
          throw shared_diagnostics::DiagnosticError(
              shared_diagnostics::DiagnosticErrorCode::invalid_numeric_series,
              "diagnostic engine-state parameter is not finite binary32");
        }
        values.push_back(static_cast<double>(value));
      });
  return values;
}

[[nodiscard]] std::vector<shared_diagnostics::DiagnosticNumericSeries>
parameters_from_dump(const ::kamerton::configuration::ParameterShapePlan &plan,
                     const engine::EngineStateDump &dump) {
  const ::kamerton::tensorpack::ResourceBudget budget{
      .maximum_file_bytes = dump.artifact().byte_count(),
      .maximum_tensor_count = wire_count(plan.size()),
      .maximum_total_payload_bytes = dump.artifact().byte_count(),
  };
  const ::kamerton::tensorpack::TensorPack pack =
      ::kamerton::tensorpack::read_tensor_pack(
          dump.bytes(), dump.artifact().sha256(), budget);
  if (pack.records().size() != native_size(plan.size())) {
    throw shared_diagnostics::DiagnosticError(
        shared_diagnostics::DiagnosticErrorCode::parameter_extent_mismatch,
        "diagnostic engine-state inventory disagrees with its parameter plan");
  }
  std::vector<shared_diagnostics::DiagnosticNumericSeries> parameters;
  parameters.reserve(pack.records().size());
  for (const ::kamerton::configuration::ParameterShapeDescriptor descriptor :
       plan) {
    const ::kamerton::tensorpack::TensorRecord *record =
        pack.find(descriptor.name().canonical_name());
    if (record == nullptr ||
        record->element_data_type() !=
            ::kamerton::contracts::ElementDataType::binary32 ||
        !std::ranges::equal(record->shape(), descriptor.shape().dimensions()) ||
        record->element_count() != descriptor.shape().checked_element_count()) {
      throw shared_diagnostics::DiagnosticError(
          shared_diagnostics::DiagnosticErrorCode::snapshot_shape_mismatch,
          "diagnostic engine-state record disagrees with its parameter plan");
    }
    parameters.emplace_back(binary32_values(*record));
  }
  return parameters;
}

} // namespace

EngineSnapshot::EngineSnapshot(
    const ::kamerton::configuration::AdmittedConfiguration &configuration,
    const engine::InitializedEngine &initialized_engine) {
  if (configuration.model_configuration() !=
      initialized_engine.model_configuration()) {
    throw shared_diagnostics::DiagnosticError(
        shared_diagnostics::DiagnosticErrorCode::engine_configuration_mismatch,
        "diagnostic snapshot configuration differs from the live engine");
  }
  try {
    const engine::EngineStateDump dump = engine::dump_state(initialized_engine);
    const engine::EngineStateArtifact &artifact = dump.artifact();
    if (artifact.byte_count() !=
        static_cast<std::uint64_t>(dump.bytes().size())) {
      throw engine::EngineError(
          engine::EngineErrorCode::artifact_byte_count_mismatch,
          "diagnostic engine-state bytes disagree with their artifact");
    }
    if (artifact.model_configuration() != configuration.model_configuration()) {
      throw engine::EngineError(
          engine::EngineErrorCode::state_configuration_mismatch,
          "diagnostic engine-state artifact changed configuration");
    }
    if (artifact.parameter_generation_identity() !=
        initialized_engine.parameter_generation_identity()) {
      throw engine::EngineError(
          engine::EngineErrorCode::parameter_generation_mismatch,
          "diagnostic engine-state artifact changed generation");
    }
    const ::kamerton::configuration::ParameterShapePlan plan =
        ::kamerton::configuration::plan_parameter_shapes(
            configuration.model_configuration());
    static_cast<void>(native_size(plan.size()));
    configuration_sha256_ = configuration.configuration_sha256();
    parameter_generation_id_ = artifact.parameter_generation_identity().value();
    snapshot_identity_sha256_ = artifact.sha256();
    parameters_ = parameters_from_dump(plan, dump);
  } catch (const ::kamerton::tensorpack::TensorPackFormatError &error) {
    throw shared_diagnostics::DiagnosticError(
        shared_diagnostics::DiagnosticErrorCode::internal_contract,
        error.what());
  } catch (const std::bad_alloc &) {
    throw shared_diagnostics::DiagnosticError(
        shared_diagnostics::DiagnosticErrorCode::allocation_failed,
        "diagnostic engine snapshot allocation failed");
  }
}

const ::kamerton::diagnostics::DiagnosticNumericSeries *
EngineSnapshot::parameter(std::size_t parameter_index) const {
  return parameter_index < parameters_.size() ? &parameters_[parameter_index]
                                              : nullptr;
}

} // namespace kamerton::kokkos::runner
