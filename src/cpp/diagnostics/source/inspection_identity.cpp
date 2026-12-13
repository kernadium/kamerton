#include "diagnostics_internal.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <string>

#include "kamerton/cryptography/sha256.hpp"

namespace kamerton::diagnostics::detail {
namespace {

void append_text(cryptography::Sha256 &digest, std::string_view value) {
  digest.update(std::as_bytes(std::span(value)));
  constexpr std::array terminator{std::byte{0}};
  digest.update(terminator);
}

void append_value(cryptography::Sha256 &digest,
                  const DiagnosticRawValue &value) {
  const std::uint64_t bits =
      std::holds_alternative<double>(value)
          ? std::bit_cast<std::uint64_t>(std::get<double>(value))
          : std::get<std::uint64_t>(value);
  update_little_endian_word(digest, bits);
}

[[nodiscard]] std::string_view
disposition_id(DiagnosticEvidenceDisposition disposition) {
  return disposition == DiagnosticEvidenceDisposition::observed ? "Observed"
                                                                : "NoEvidence";
}

[[nodiscard]] std::string_view kind_id(DiagnosticNumericKind kind) {
  return kind == DiagnosticNumericKind::finite_number ? "FiniteNumber"
                                                      : "UnsignedCount";
}

} // namespace

bool lowercase_sha256(std::string_view value) noexcept {
  return cryptography::is_lowercase_sha256(value);
}

// Validation API orders identity value before its diagnostic role.
// Owner: CPP shared.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
void require_identity(std::string_view value, std::string_view role) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  if (!lowercase_sha256(value)) {
    throw DiagnosticError(DiagnosticErrorCode::invalid_identity,
                          std::string(role) +
                              " identity must be lowercase SHA-256");
  }
}

std::string
// Hash preimage orders configuration before engine identity.
// Owner: CPP shared.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
snapshot_identity(std::string_view configuration_sha256,
                  std::string_view engine_identity_sha256,
                  std::optional<std::string_view> optimizer_identity_sha256) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  cryptography::Sha256 digest;
  append_text(digest, "kamerton.diagnostic-snapshot/v1");
  append_text(digest, configuration_sha256);
  append_text(digest, engine_identity_sha256);
  append_text(digest,
              optimizer_identity_sha256.value_or("no_optimizer_snapshot"));
  return digest.finalize_hex();
}

std::string evaluation_identity(
    const FormulaRequest &request, DiagnosticEvidenceDisposition disposition,
    const std::optional<std::vector<DiagnosticRawValue>> &raw_numbers,
    const std::optional<DiagnosticProvenance> &provenance,
    const std::optional<DiagnosticUnavailableReason> &unavailable_reason) {
  cryptography::Sha256 digest;
  append_text(digest, "kamerton.diagnostic-formula-evaluation/v1");
  append_text(digest, request.configuration.configuration_sha256());
  append_text(digest, request.snapshot_identity_sha256);
  append_text(digest, request.subject.canonical_identity());
  append_text(digest, request.field.field_id());
  append_text(digest, request.field.formula_id());
  append_text(digest, disposition_id(disposition));
  append_text(digest, provenance.has_value() ? provenance->identity_sha256()
                                             : "no_evidence");
  append_text(digest, unavailable_reason.has_value()
                          ? unavailable_reason->reason_code()
                          : "evidence_available");
  append_text(digest, unavailable_reason.has_value()
                          ? unavailable_reason->message()
                          : "evidence_available");
  for (std::size_t index = 0U; index < request.field.components().size();
       ++index) {
    const auto component = request.field.components()[index];
    append_text(digest, component.identity());
    append_text(digest, kind_id(component.numeric_kind()));
    if (raw_numbers.has_value()) {
      append_value(digest, raw_numbers->at(index));
    }
  }
  return digest.finalize_hex();
}

// Hash preimage orders configuration before snapshot identity.
// Owner: CPP shared.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
std::string inspection_identity(std::string_view configuration_sha256,
                                std::string_view snapshot_identity_sha256,
                                std::span<const DiagnosticMetric> metrics) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  cryptography::Sha256 digest;
  append_text(digest, "kamerton.diagnostic-inspection/v1");
  append_text(digest, diagnostic_field_contract_id);
  append_text(digest, configuration_sha256);
  append_text(digest, snapshot_identity_sha256);
  for (const DiagnosticMetric &metric : metrics) {
    append_text(digest, metric.subject_id().canonical_identity());
    append_text(digest, metric.field().field_id());
    append_text(digest, metric.evaluation_identity_sha256());
  }
  return digest.finalize_hex();
}

} // namespace kamerton::diagnostics::detail
