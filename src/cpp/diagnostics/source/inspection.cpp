#include "diagnostics_internal.hpp"

#include <cstddef>
#include <limits>
#include <new>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace kamerton::diagnostics {
namespace {

void authenticate_snapshots(
    const configuration::AdmittedConfiguration &configuration,
    const ReadOnlyDiagnosticEngineSnapshot &engine_snapshot,
    const ReadOnlyDiagnosticOptimizerSnapshot *optimizer_snapshot) {
  detail::require_identity(engine_snapshot.snapshot_identity_sha256(),
                           "engine snapshot");
  if (engine_snapshot.configuration_sha256() !=
      configuration.configuration_sha256()) {
    throw DiagnosticError(
        DiagnosticErrorCode::engine_configuration_mismatch,
        "diagnostic engine snapshot belongs to another configuration");
  }
  if (optimizer_snapshot == nullptr) {
    return;
  }
  if (!configuration.optimizer_configuration().has_value()) {
    throw DiagnosticError(
        DiagnosticErrorCode::optimizer_evidence_requires_training,
        "diagnostic optimizer evidence requires a training configuration");
  }
  detail::require_identity(optimizer_snapshot->snapshot_identity_sha256(),
                           "optimizer snapshot");
  const auto expected_variant = configuration::identifier(
      configuration.optimizer_configuration()->optimizer_variant());
  const bool matches =
      optimizer_snapshot->configuration_sha256() ==
          configuration.configuration_sha256() &&
      optimizer_snapshot->parameter_generation_id() ==
          engine_snapshot.parameter_generation_id() &&
      optimizer_snapshot->optimizer_variant_id() == expected_variant;
  if (!matches) {
    throw DiagnosticError(
        DiagnosticErrorCode::snapshot_binding_mismatch,
        "diagnostic snapshots do not share configuration, generation, and "
        "variant");
  }
}

[[nodiscard]] std::size_t
metric_count(std::span<const DiagnosticSubjectId> subjects) {
  std::size_t count = 0U;
  for (const DiagnosticSubjectId &subject : subjects) {
    for (const DiagnosticFieldDefinition &field :
         detail::DiagnosticsAccess::fields()) {
      if (field.level() != subject.level()) {
        continue;
      }
      if (count == std::numeric_limits<std::size_t>::max()) {
        throw DiagnosticError(DiagnosticErrorCode::subject_roster_overflow,
                              "diagnostic metric roster overflowed");
      }
      ++count;
    }
  }
  return count;
}

} // namespace

DiagnosticInspection
inspect(const configuration::AdmittedConfiguration &configuration,
        const ReadOnlyDiagnosticEngineSnapshot &engine_snapshot,
        const ReadOnlyDiagnosticOptimizerSnapshot *optimizer_snapshot) {
  try {
    authenticate_snapshots(configuration, engine_snapshot, optimizer_snapshot);
    const std::string combined_identity = detail::snapshot_identity(
        configuration.configuration_sha256(),
        engine_snapshot.snapshot_identity_sha256(),
        optimizer_snapshot == nullptr
            ? std::nullopt
            : std::optional<std::string_view>(
                  optimizer_snapshot->snapshot_identity_sha256()));
    const auto parameter_plan = configuration::plan_parameter_shapes(
        configuration.model_configuration());
    const auto subject_roster =
        detail::subjects(configuration.model_configuration(), parameter_plan);
    std::vector<DiagnosticMetric> metrics;
    metrics.reserve(metric_count(subject_roster));
    for (const DiagnosticSubjectId &subject : subject_roster) {
      for (const DiagnosticFieldDefinition &field :
           detail::DiagnosticsAccess::fields()) {
        if (field.level() == subject.level()) {
          metrics.push_back(detail::evaluate({
              .configuration = configuration,
              .parameter_plan = parameter_plan,
              .snapshot_identity_sha256 = combined_identity,
              .engine_snapshot = engine_snapshot,
              .optimizer_snapshot = optimizer_snapshot,
              .subject = subject,
              .field = field,
          }));
        }
      }
    }
    const std::string result_identity = detail::inspection_identity(
        configuration.configuration_sha256(), combined_identity, metrics);
    return detail::DiagnosticsAccess::inspection(
        configuration.configuration_sha256(), combined_identity,
        std::move(metrics), result_identity);
  } catch (const std::bad_alloc &) {
    throw DiagnosticError(DiagnosticErrorCode::allocation_failed,
                          "diagnostic allocation could not be reserved");
  }
}

} // namespace kamerton::diagnostics

namespace kamerton::diagnostics::detail {

DiagnosticMetric evaluate(const FormulaRequest &request) {
  if (request.subject.level() == DiagnosticLevel::per_neuron) {
    return evaluate_neuron(request);
  }
  if (request.subject.level() == DiagnosticLevel::per_weight_block) {
    return evaluate_weight_block(request);
  }
  return evaluate_layer(request);
}

} // namespace kamerton::diagnostics::detail
