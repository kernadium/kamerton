#pragma once

#include <compare>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "kamerton/configuration/configuration.hpp"
#include "kamerton/diagnostics/snapshot.hpp"

namespace kamerton::diagnostics {
namespace detail {
class DiagnosticsAccess;
}

inline constexpr std::string_view diagnostic_field_contract_id =
    "kamerton:diagnostics-raw-fields:1.0";

enum class DiagnosticLevel : std::uint8_t {
  per_neuron,
  per_weight_block,
  per_layer,
};

enum class DiagnosticProvenanceClass : std::uint8_t {
  engine_snapshot,
  optimizer_snapshot,
  engine_and_optimizer_snapshots,
};

enum class DiagnosticNumericKind : std::uint8_t {
  finite_number,
  unsigned_count,
};

enum class DiagnosticEvidenceDisposition : std::uint8_t {
  observed,
  no_evidence,
};

enum class DiagnosticUnavailableReasonCode : std::uint8_t {
  activation_source_unavailable,
  gradient_source_unavailable,
  loss_source_unavailable,
  gate_source_unavailable,
  parameter_source_unavailable,
  update_source_unavailable,
  optimizer_moment_source_unavailable,
  quantization_source_unavailable,
};

class DiagnosticComponentDefinition final {
public:
  [[nodiscard]] std::string_view identity() const noexcept { return identity_; }
  [[nodiscard]] DiagnosticNumericKind numeric_kind() const noexcept {
    return numeric_kind_;
  }

private:
  friend class detail::DiagnosticsAccess;
  constexpr DiagnosticComponentDefinition(
      std::string_view identity, DiagnosticNumericKind numeric_kind) noexcept
      : identity_(identity), numeric_kind_(numeric_kind) {}

  std::string_view identity_;
  DiagnosticNumericKind numeric_kind_;
};

class DiagnosticFieldDefinition final {
public:
  [[nodiscard]] std::string_view field_id() const noexcept { return field_id_; }
  [[nodiscard]] DiagnosticLevel level() const noexcept { return level_; }
  [[nodiscard]] std::string_view formula_id() const noexcept {
    return formula_id_;
  }
  [[nodiscard]] DiagnosticProvenanceClass provenance_class() const noexcept {
    return provenance_class_;
  }
  [[nodiscard]] std::span<const DiagnosticComponentDefinition>
  components() const noexcept {
    return components_;
  }

private:
  friend class detail::DiagnosticsAccess;
  constexpr DiagnosticFieldDefinition(
      std::string_view field_id, DiagnosticLevel level,
      std::string_view formula_id, DiagnosticProvenanceClass provenance_class,
      std::span<const DiagnosticComponentDefinition> components)
      : field_id_(field_id), level_(level), formula_id_(formula_id),
        provenance_class_(provenance_class), components_(components) {}

  std::string_view field_id_;
  DiagnosticLevel level_;
  std::string_view formula_id_;
  DiagnosticProvenanceClass provenance_class_;
  std::span<const DiagnosticComponentDefinition> components_;
};

class DiagnosticSubjectId final {
public:
  [[nodiscard]] DiagnosticLevel level() const noexcept { return level_; }
  [[nodiscard]] std::uint64_t primary_ordinal() const noexcept {
    return primary_ordinal_;
  }
  [[nodiscard]] std::optional<std::uint64_t> member_ordinal() const noexcept {
    return member_ordinal_;
  }
  [[nodiscard]] const std::string &canonical_identity() const noexcept {
    return canonical_identity_;
  }

  friend bool operator==(const DiagnosticSubjectId &,
                         const DiagnosticSubjectId &) = default;

private:
  friend class detail::DiagnosticsAccess;
  DiagnosticSubjectId(DiagnosticLevel level, std::uint64_t primary_ordinal,
                      std::optional<std::uint64_t> member_ordinal,
                      std::string canonical_identity);

  DiagnosticLevel level_;
  std::uint64_t primary_ordinal_;
  std::optional<std::uint64_t> member_ordinal_;
  std::string canonical_identity_;
};

using DiagnosticRawValue = std::variant<double, std::uint64_t>;

class DiagnosticUnavailableReason final {
public:
  [[nodiscard]] DiagnosticUnavailableReasonCode value() const noexcept {
    return value_;
  }
  [[nodiscard]] std::string_view reason_code() const noexcept;
  [[nodiscard]] std::string_view message() const noexcept;

private:
  friend class detail::DiagnosticsAccess;
  explicit constexpr DiagnosticUnavailableReason(
      DiagnosticUnavailableReasonCode value)
      : value_(value) {}

  DiagnosticUnavailableReasonCode value_;
};

class DiagnosticProvenance final {
public:
  [[nodiscard]] DiagnosticProvenanceClass provenance_class() const noexcept {
    return provenance_class_;
  }
  [[nodiscard]] const std::string &identity_sha256() const noexcept {
    return identity_sha256_;
  }

private:
  friend class detail::DiagnosticsAccess;
  DiagnosticProvenance(DiagnosticProvenanceClass provenance_class,
                       std::string identity_sha256);

  DiagnosticProvenanceClass provenance_class_;
  std::string identity_sha256_;
};

class DiagnosticMetric final {
public:
  [[nodiscard]] const DiagnosticSubjectId &subject_id() const noexcept {
    return subject_id_;
  }
  [[nodiscard]] const DiagnosticFieldDefinition &field() const noexcept {
    return field_;
  }
  [[nodiscard]] DiagnosticEvidenceDisposition disposition() const noexcept {
    return disposition_;
  }
  [[nodiscard]] const std::optional<std::vector<DiagnosticRawValue>> &
  raw_numbers() const noexcept {
    return raw_numbers_;
  }
  [[nodiscard]] const std::optional<DiagnosticProvenance> &
  provenance() const noexcept {
    return provenance_;
  }
  [[nodiscard]] const std::optional<DiagnosticUnavailableReason> &
  unavailable_reason() const noexcept {
    return unavailable_reason_;
  }
  [[nodiscard]] const std::string &evaluation_identity_sha256() const noexcept {
    return evaluation_identity_sha256_;
  }

private:
  friend class detail::DiagnosticsAccess;
  DiagnosticMetric(
      DiagnosticSubjectId subject_id, DiagnosticFieldDefinition field,
      DiagnosticEvidenceDisposition disposition,
      std::optional<std::vector<DiagnosticRawValue>> raw_numbers,
      std::optional<DiagnosticProvenance> provenance,
      std::optional<DiagnosticUnavailableReason> unavailable_reason,
      std::string evaluation_identity_sha256);

  DiagnosticSubjectId subject_id_;
  DiagnosticFieldDefinition field_;
  DiagnosticEvidenceDisposition disposition_;
  std::optional<std::vector<DiagnosticRawValue>> raw_numbers_;
  std::optional<DiagnosticProvenance> provenance_;
  std::optional<DiagnosticUnavailableReason> unavailable_reason_;
  std::string evaluation_identity_sha256_;
};

class DiagnosticInspection final {
public:
  [[nodiscard]] std::string_view registry_version() const noexcept {
    return registry_version_;
  }
  [[nodiscard]] const std::string &configuration_sha256() const noexcept {
    return configuration_sha256_;
  }
  [[nodiscard]] const std::string &snapshot_identity_sha256() const noexcept {
    return snapshot_identity_sha256_;
  }
  [[nodiscard]] std::span<const DiagnosticMetric> metrics() const noexcept {
    return metrics_;
  }
  [[nodiscard]] const std::string &inspection_identity_sha256() const noexcept {
    return inspection_identity_sha256_;
  }

private:
  friend class detail::DiagnosticsAccess;
  DiagnosticInspection(std::string configuration_sha256,
                       std::string snapshot_identity_sha256,
                       std::vector<DiagnosticMetric> metrics,
                       std::string inspection_identity_sha256);

  std::string_view registry_version_ = diagnostic_field_contract_id;
  std::string configuration_sha256_;
  std::string snapshot_identity_sha256_;
  std::vector<DiagnosticMetric> metrics_;
  std::string inspection_identity_sha256_;
};

/** Evaluates every frozen raw field over authenticated read-only snapshots. */
[[nodiscard]] DiagnosticInspection inspect(
    const configuration::AdmittedConfiguration &configuration,
    const ReadOnlyDiagnosticEngineSnapshot &engine_snapshot,
    const ReadOnlyDiagnosticOptimizerSnapshot *optimizer_snapshot = nullptr);

} // namespace kamerton::diagnostics
