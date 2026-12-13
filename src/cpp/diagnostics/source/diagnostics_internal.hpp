#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "kamerton/configuration/parameter_shape_plan.hpp"
#include "kamerton/diagnostics/completed_reset.hpp"

namespace kamerton::diagnostics::detail {

inline constexpr std::uint64_t maximum_subject_count = 1'000'000U;
inline constexpr std::uint64_t weight_block_element_count = 256U;
inline constexpr double zero_absolute = 1.0e-8;
inline constexpr double near_zero_absolute = 1.0e-4;
inline constexpr double dead_zero_fraction = 0.99;
inline constexpr double high_error_correlation = 0.5;
inline constexpr double saturated_open_mean = 0.99;
inline constexpr double saturated_closed_mean = 0.01;
inline constexpr double weight_ratio_epsilon = 1.0e-12;

class DiagnosticsAccess final {
public:
  [[nodiscard]] static DiagnosticComponentDefinition
  component(std::string_view identity, DiagnosticNumericKind kind) noexcept;
  [[nodiscard]] static DiagnosticFieldDefinition
  field(std::string_view field_id, DiagnosticLevel level,
        std::string_view formula_id, DiagnosticProvenanceClass provenance,
        std::span<const DiagnosticComponentDefinition> components);
  [[nodiscard]] static DiagnosticSubjectId
  subject(DiagnosticLevel level, std::uint64_t primary,
          std::optional<std::uint64_t> member);
  [[nodiscard]] static DiagnosticUnavailableReason
  unavailable(DiagnosticUnavailableReasonCode code);
  [[nodiscard]] static DiagnosticProvenance
  provenance(DiagnosticProvenanceClass provenance_class,
             std::string identity_sha256);
  [[nodiscard]] static DiagnosticMetric
  metric(DiagnosticSubjectId subject, DiagnosticFieldDefinition field,
         DiagnosticEvidenceDisposition disposition,
         std::optional<std::vector<DiagnosticRawValue>> raw_numbers,
         std::optional<DiagnosticProvenance> provenance,
         std::optional<DiagnosticUnavailableReason> unavailable_reason,
         std::string evaluation_identity_sha256);
  [[nodiscard]] static DiagnosticInspection
  inspection(std::string configuration_sha256,
             std::string snapshot_identity_sha256,
             std::vector<DiagnosticMetric> metrics,
             std::string inspection_identity_sha256);
  [[nodiscard]] static DiagnosticResetPlan
  plan(std::string configuration_sha256, std::string inspection_identity_sha256,
       std::string policy_identity_sha256,
       std::vector<DiagnosticNeuronCoordinate> selections);
  [[nodiscard]] static std::span<const DiagnosticFieldDefinition> fields();
};

class CompletedResetAccess final {
public:
  [[nodiscard]] static CompletedResetMaterialReplayRequest material_request(
      std::string_view configuration_sha256,
      std::string_view current_parameter_generation_id,
      std::string_view parameter_seed,
      std::string_view initialization_identity_sha256,
      std::span<const CompletedResetEventSliceSnapshot> selected_slices);
  [[nodiscard]] static CompletedResetQ8ReplayRequest
  q8_request(const configuration::ParameterShapeDescriptor &parameter,
             CompletedResetMomentKind moment_kind,
             const CompletedResetMomentSnapshot &before,
             std::span<const std::uint8_t> selected_elements);
  [[nodiscard]] static CompletedResetValidation
  receipt(std::string pre_parameter_generation_id,
          std::string post_parameter_generation_id,
          std::string reset_event_sha256,
          std::size_t validated_selection_count);
};

// Call-scoped immutable borrows preserve snapshot and subject identities.
// Owner: CPP shared.
// NOLINTBEGIN(cppcoreguidelines-avoid-const-or-ref-data-members)
struct FormulaRequest final {
  const configuration::AdmittedConfiguration &configuration;
  const configuration::ParameterShapePlan &parameter_plan;
  std::string_view snapshot_identity_sha256;
  const ReadOnlyDiagnosticEngineSnapshot &engine_snapshot;
  const ReadOnlyDiagnosticOptimizerSnapshot *optimizer_snapshot;
  const DiagnosticSubjectId &subject;
  const DiagnosticFieldDefinition &field;
};
// NOLINTEND(cppcoreguidelines-avoid-const-or-ref-data-members)

struct HypotheticalUpdate final {
  DiagnosticNumericSeries updates;
  DiagnosticNumericSeries next_first_moments;
};

[[nodiscard]] inline std::size_t
workload_batch_size(const FormulaRequest &request) {
  const auto &workload = request.configuration.workload_configuration();
  if (!workload.has_value()) {
    throw DiagnosticError(
        DiagnosticErrorCode::snapshot_shape_mismatch,
        "a diagnostic batch signal requires workload_configuration");
  }
  return static_cast<std::size_t>(workload->batch_size());
}

[[nodiscard]] inline const DiagnosticNumericSeries *
validated_per_sample_losses(const FormulaRequest &request) {
  const DiagnosticNumericSeries *losses =
      request.engine_snapshot.per_sample_losses();
  if (losses == nullptr) {
    return nullptr;
  }
  if (losses->size() != workload_batch_size(request)) {
    throw DiagnosticError(DiagnosticErrorCode::snapshot_shape_mismatch,
                          "diagnostic per-sample loss shape is invalid");
  }
  return losses;
}

template <typename UnsignedWord, typename Digest>
inline void update_little_endian_word(Digest &digest, UnsignedWord value) {
  std::array<std::byte, sizeof(UnsignedWord)> bytes{};
  for (std::size_t index = 0U; index < bytes.size(); ++index) {
    bytes[index] = static_cast<std::byte>((value >> (index * 8U)) & 0xffU);
  }
  digest.update(bytes);
}

struct FieldSuffixDispatch final {
  std::string_view suffix;
  DiagnosticMetric (*evaluator)(const FormulaRequest &);
};

template <auto Function, auto Argument>
[[nodiscard]] DiagnosticMetric
bind_formula_argument(const FormulaRequest &request) {
  return Function(request, Argument);
}

[[nodiscard]] inline DiagnosticMetric
evaluate_by_field_suffix(const FormulaRequest &request,
                         std::span<const FieldSuffixDispatch> table,
                         std::string_view invalid_message) {
  const std::string_view field_id = request.field.field_id();
  for (const auto &entry : table) {
    if (field_id.ends_with(entry.suffix)) {
      return entry.evaluator(request);
    }
  }
  throw DiagnosticError(DiagnosticErrorCode::internal_contract,
                        std::string(invalid_message));
}

[[nodiscard]] bool lowercase_sha256(std::string_view value) noexcept;
void require_identity(std::string_view value, std::string_view role);
[[nodiscard]] std::string
snapshot_identity(std::string_view configuration_sha256,
                  std::string_view engine_identity_sha256,
                  std::optional<std::string_view> optimizer_identity_sha256);
[[nodiscard]] std::string evaluation_identity(
    const FormulaRequest &request, DiagnosticEvidenceDisposition disposition,
    const std::optional<std::vector<DiagnosticRawValue>> &raw_numbers,
    const std::optional<DiagnosticProvenance> &provenance,
    const std::optional<DiagnosticUnavailableReason> &unavailable_reason);
[[nodiscard]] std::string
inspection_identity(std::string_view configuration_sha256,
                    std::string_view snapshot_identity_sha256,
                    std::span<const DiagnosticMetric> metrics);

[[nodiscard]] std::vector<DiagnosticSubjectId>
subjects(const configuration::ModelConfiguration &model,
         const configuration::ParameterShapePlan &parameter_plan);
[[nodiscard]] std::pair<std::size_t, std::size_t>
weight_block_range(const configuration::ParameterShapeDescriptor &descriptor,
                   std::uint64_t block_ordinal);

[[nodiscard]] DiagnosticMetric evaluate(const FormulaRequest &request);
[[nodiscard]] DiagnosticMetric evaluate_neuron(const FormulaRequest &request);
[[nodiscard]] DiagnosticMetric
evaluate_weight_block(const FormulaRequest &request);
[[nodiscard]] DiagnosticMetric evaluate_layer(const FormulaRequest &request);
[[nodiscard]] DiagnosticMetric
observe_engine(const FormulaRequest &request,
               std::vector<DiagnosticRawValue> values);
[[nodiscard]] DiagnosticMetric
observe_optimizer(const FormulaRequest &request,
                  std::vector<DiagnosticRawValue> values);
[[nodiscard]] DiagnosticMetric
observe_combined(const FormulaRequest &request,
                 std::vector<DiagnosticRawValue> values);
[[nodiscard]] DiagnosticMetric
no_evidence(const FormulaRequest &request,
            DiagnosticUnavailableReasonCode reason_code);

[[nodiscard]] std::optional<HypotheticalUpdate>
hypothetical_update(const FormulaRequest &request, std::size_t parameter_index);
[[nodiscard]] const DiagnosticOptimizerParameterSnapshot *
optimizer_state(const FormulaRequest &request, std::size_t parameter_index);
void require_parameter_extent(const FormulaRequest &request,
                              std::size_t parameter_index,
                              const DiagnosticNumericSeries &values);

[[nodiscard]] DiagnosticNumericSeries
column(const DiagnosticNumericMatrix &matrix, std::size_t column_index);
[[nodiscard]] std::vector<DiagnosticRawValue>
activation_statistics_values(const DiagnosticNumericSeries &values);
[[nodiscard]] std::vector<DiagnosticRawValue>
gradient_statistics_values(const DiagnosticNumericSeries &values);
[[nodiscard]] double root_mean_square(const DiagnosticNumericSeries &values);
[[nodiscard]] double l2_norm(const DiagnosticNumericSeries &values,
                             std::size_t start, std::size_t count);
[[nodiscard]] double absolute_mean(const DiagnosticNumericSeries &values,
                                   std::size_t start, std::size_t count);
[[nodiscard]] double absolute_maximum(const DiagnosticNumericSeries &values,
                                      std::size_t start, std::size_t count);
[[nodiscard]] double
error_correlation(const DiagnosticNumericSeries &activation,
                  const DiagnosticNumericSeries &per_sample_loss);
[[nodiscard]] std::pair<double, double>
gate_rates(const DiagnosticNumericSeries &values);
[[nodiscard]] double mean_absolute(const DiagnosticNumericSeries &values);
[[nodiscard]] double
strict_absolute_fraction(const DiagnosticNumericSeries &values,
                         double threshold);
[[nodiscard]] double sum_of_squares(const DiagnosticNumericSeries &values,
                                    std::size_t start, std::size_t count);

} // namespace kamerton::diagnostics::detail
