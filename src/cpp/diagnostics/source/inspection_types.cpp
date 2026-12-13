#include "diagnostics_internal.hpp"

#include <array>
#include <utility>

namespace kamerton::diagnostics {

DiagnosticSubjectId::DiagnosticSubjectId(
    DiagnosticLevel level, std::uint64_t primary_ordinal,
    std::optional<std::uint64_t> member_ordinal, std::string canonical_identity)
    : level_(level), primary_ordinal_(primary_ordinal),
      member_ordinal_(member_ordinal),
      canonical_identity_(std::move(canonical_identity)) {}

std::string_view DiagnosticUnavailableReason::reason_code() const noexcept {
  constexpr std::array<std::string_view, 8U> codes{
      "activation_source_unavailable",
      "gradient_source_unavailable",
      "loss_source_unavailable",
      "gate_source_unavailable",
      "parameter_source_unavailable",
      "update_source_unavailable",
      "optimizer_moment_source_unavailable",
      "quantization_source_unavailable",
  };
  return codes[std::to_underlying(value_)];
}

std::string_view DiagnosticUnavailableReason::message() const noexcept {
  constexpr std::array<std::string_view, 8U> messages{
      "The authenticated activation snapshot does not contain this required "
      "value.",
      "The authenticated gradient snapshot does not contain this required "
      "value.",
      "The authenticated per-sample loss snapshot does not contain this "
      "required value.",
      "The authenticated gate snapshot does not contain this required value.",
      "The authenticated parameter snapshot does not contain this required "
      "value.",
      "The authenticated gradient or optimizer snapshot cannot form this "
      "hypothetical update.",
      "The authenticated optimizer snapshot does not contain this required "
      "moment.",
      "This parameter is not q8-backed or its authenticated q8 codebook is "
      "unavailable.",
  };
  return messages[std::to_underlying(value_)];
}

DiagnosticProvenance::DiagnosticProvenance(
    DiagnosticProvenanceClass provenance_class, std::string identity_sha256)
    : provenance_class_(provenance_class),
      identity_sha256_(std::move(identity_sha256)) {}

DiagnosticMetric::DiagnosticMetric(
    DiagnosticSubjectId subject_id, DiagnosticFieldDefinition field,
    DiagnosticEvidenceDisposition disposition,
    std::optional<std::vector<DiagnosticRawValue>> raw_numbers,
    std::optional<DiagnosticProvenance> provenance,
    std::optional<DiagnosticUnavailableReason> unavailable_reason,
    std::string evaluation_identity_sha256)
    : subject_id_(std::move(subject_id)), field_(field),
      disposition_(disposition), raw_numbers_(std::move(raw_numbers)),
      provenance_(std::move(provenance)),
      unavailable_reason_(unavailable_reason),
      evaluation_identity_sha256_(std::move(evaluation_identity_sha256)) {}

DiagnosticInspection::DiagnosticInspection(
    std::string configuration_sha256, std::string snapshot_identity_sha256,
    std::vector<DiagnosticMetric> metrics,
    std::string inspection_identity_sha256)
    : configuration_sha256_(std::move(configuration_sha256)),
      snapshot_identity_sha256_(std::move(snapshot_identity_sha256)),
      metrics_(std::move(metrics)),
      inspection_identity_sha256_(std::move(inspection_identity_sha256)) {}

DiagnosticResetPlan::DiagnosticResetPlan(
    std::string configuration_sha256, std::string inspection_identity_sha256,
    std::string policy_identity_sha256,
    std::vector<DiagnosticNeuronCoordinate> selections)
    : configuration_sha256_(std::move(configuration_sha256)),
      inspection_identity_sha256_(std::move(inspection_identity_sha256)),
      policy_identity_sha256_(std::move(policy_identity_sha256)),
      selections_(std::move(selections)) {}

} // namespace kamerton::diagnostics

namespace kamerton::diagnostics::detail {

DiagnosticComponentDefinition
DiagnosticsAccess::component(std::string_view identity,
                             DiagnosticNumericKind kind) noexcept {
  return DiagnosticComponentDefinition(identity, kind);
}

DiagnosticFieldDefinition DiagnosticsAccess::field(
    std::string_view field_id, DiagnosticLevel level,
    std::string_view formula_id, DiagnosticProvenanceClass provenance,
    std::span<const DiagnosticComponentDefinition> components) {
  return DiagnosticFieldDefinition(field_id, level, formula_id, provenance,
                                   components);
}

DiagnosticSubjectId
DiagnosticsAccess::subject(DiagnosticLevel level, std::uint64_t primary,
                           std::optional<std::uint64_t> member) {
  std::string prefix;
  if (level == DiagnosticLevel::per_neuron && member.has_value()) {
    prefix = "per_neuron";
  } else if (level == DiagnosticLevel::per_weight_block && member.has_value()) {
    prefix = "per_weight_block";
  } else if (level == DiagnosticLevel::per_layer && !member.has_value()) {
    prefix = "per_layer";
  } else {
    throw DiagnosticError(DiagnosticErrorCode::internal_contract,
                          "diagnostic subject coordinate is invalid");
  }
  std::string identity = prefix + ":" + std::to_string(primary);
  if (member.has_value()) {
    identity += ":" + std::to_string(*member);
  }
  return DiagnosticSubjectId(level, primary, member, std::move(identity));
}

DiagnosticUnavailableReason
DiagnosticsAccess::unavailable(DiagnosticUnavailableReasonCode code) {
  return DiagnosticUnavailableReason(code);
}

DiagnosticProvenance
DiagnosticsAccess::provenance(DiagnosticProvenanceClass provenance_class,
                              std::string identity_sha256) {
  return DiagnosticProvenance(provenance_class, std::move(identity_sha256));
}

DiagnosticMetric DiagnosticsAccess::metric(
    DiagnosticSubjectId subject, DiagnosticFieldDefinition field,
    DiagnosticEvidenceDisposition disposition,
    std::optional<std::vector<DiagnosticRawValue>> raw_numbers,
    std::optional<DiagnosticProvenance> provenance,
    std::optional<DiagnosticUnavailableReason> unavailable_reason,
    std::string evaluation_identity_sha256) {
  return DiagnosticMetric(std::move(subject), field, disposition,
                          std::move(raw_numbers), std::move(provenance),
                          unavailable_reason,
                          std::move(evaluation_identity_sha256));
}

DiagnosticInspection
DiagnosticsAccess::inspection(std::string configuration_sha256,
                              std::string snapshot_identity_sha256,
                              std::vector<DiagnosticMetric> metrics,
                              std::string inspection_identity_sha256) {
  return DiagnosticInspection(
      std::move(configuration_sha256), std::move(snapshot_identity_sha256),
      std::move(metrics), std::move(inspection_identity_sha256));
}

DiagnosticResetPlan
DiagnosticsAccess::plan(std::string configuration_sha256,
                        std::string inspection_identity_sha256,
                        std::string policy_identity_sha256,
                        std::vector<DiagnosticNeuronCoordinate> selections) {
  return DiagnosticResetPlan(
      std::move(configuration_sha256), std::move(inspection_identity_sha256),
      std::move(policy_identity_sha256), std::move(selections));
}

} // namespace kamerton::diagnostics::detail
