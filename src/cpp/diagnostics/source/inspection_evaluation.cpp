#include "diagnostics_internal.hpp"

#include <cmath>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace kamerton::diagnostics::detail {
namespace {

void require_value_schema(const DiagnosticFieldDefinition &field,
                          std::span<const DiagnosticRawValue> values) {
  if (field.components().size() != values.size()) {
    throw DiagnosticError(DiagnosticErrorCode::internal_contract,
                          "diagnostic formula result arity is invalid");
  }
  for (std::size_t index = 0U; index < values.size(); ++index) {
    const bool finite = std::holds_alternative<double>(values[index]);
    const auto kind = finite ? DiagnosticNumericKind::finite_number
                             : DiagnosticNumericKind::unsigned_count;
    if (kind != field.components()[index].numeric_kind() ||
        (finite && !std::isfinite(std::get<double>(values[index])))) {
      throw DiagnosticError(DiagnosticErrorCode::internal_contract,
                            "diagnostic formula result schema is invalid");
    }
  }
}

[[nodiscard]] DiagnosticMetric
observed(const FormulaRequest &request, std::vector<DiagnosticRawValue> values,
         DiagnosticProvenanceClass provenance_class,
         std::string_view provenance_identity) {
  require_value_schema(request.field, values);
  if (provenance_class != request.field.provenance_class()) {
    throw DiagnosticError(DiagnosticErrorCode::internal_contract,
                          "diagnostic formula provenance is invalid");
  }
  require_identity(provenance_identity, "diagnostic provenance");
  std::optional<std::vector<DiagnosticRawValue>> numbers(std::move(values));
  std::optional<DiagnosticProvenance> provenance(DiagnosticsAccess::provenance(
      provenance_class, std::string(provenance_identity)));
  const std::optional<DiagnosticUnavailableReason> unavailable;
  const std::string identity =
      evaluation_identity(request, DiagnosticEvidenceDisposition::observed,
                          numbers, provenance, unavailable);
  return DiagnosticsAccess::metric(
      request.subject, request.field, DiagnosticEvidenceDisposition::observed,
      std::move(numbers), std::move(provenance), unavailable, identity);
}

} // namespace

DiagnosticMetric observe_engine(const FormulaRequest &request,
                                std::vector<DiagnosticRawValue> values) {
  return observed(request, std::move(values),
                  DiagnosticProvenanceClass::engine_snapshot,
                  request.engine_snapshot.snapshot_identity_sha256());
}

DiagnosticMetric observe_optimizer(const FormulaRequest &request,
                                   std::vector<DiagnosticRawValue> values) {
  if (request.optimizer_snapshot == nullptr) {
    throw DiagnosticError(DiagnosticErrorCode::internal_contract,
                          "diagnostic optimizer evidence is absent");
  }
  return observed(request, std::move(values),
                  DiagnosticProvenanceClass::optimizer_snapshot,
                  request.optimizer_snapshot->snapshot_identity_sha256());
}

DiagnosticMetric observe_combined(const FormulaRequest &request,
                                  std::vector<DiagnosticRawValue> values) {
  if (request.optimizer_snapshot == nullptr) {
    throw DiagnosticError(DiagnosticErrorCode::internal_contract,
                          "diagnostic optimizer evidence is absent");
  }
  return observed(request, std::move(values),
                  DiagnosticProvenanceClass::engine_and_optimizer_snapshots,
                  request.snapshot_identity_sha256);
}

DiagnosticMetric no_evidence(const FormulaRequest &request,
                             DiagnosticUnavailableReasonCode reason_code) {
  const std::optional<std::vector<DiagnosticRawValue>> numbers;
  const std::optional<DiagnosticProvenance> provenance;
  const std::optional<DiagnosticUnavailableReason> unavailable(
      DiagnosticsAccess::unavailable(reason_code));
  const std::string identity =
      evaluation_identity(request, DiagnosticEvidenceDisposition::no_evidence,
                          numbers, provenance, unavailable);
  return DiagnosticsAccess::metric(request.subject, request.field,
                                   DiagnosticEvidenceDisposition::no_evidence,
                                   numbers, provenance, unavailable, identity);
}

} // namespace kamerton::diagnostics::detail
