#pragma once

#include <compare>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "kamerton/diagnostics/error.hpp"
#include "kamerton/diagnostics/inspection.hpp"

namespace kamerton::diagnostics {
namespace detail {
class DiagnosticsAccess;
}

class DiagnosticNeuronCoordinate final {
public:
  // Coordinate API orders block number before intermediate index.
  // Owner: CPP shared.
  // NOLINTBEGIN(bugprone-easily-swappable-parameters)
  constexpr DiagnosticNeuronCoordinate(std::uint64_t block_number,
                                       std::uint64_t intermediate_index)
      // NOLINTEND(bugprone-easily-swappable-parameters)
      : block_number_(block_number), intermediate_index_(intermediate_index) {}

  [[nodiscard]] std::uint64_t block_number() const noexcept {
    return block_number_;
  }
  [[nodiscard]] std::uint64_t intermediate_index() const noexcept {
    return intermediate_index_;
  }

  friend auto operator<=>(const DiagnosticNeuronCoordinate &,
                          const DiagnosticNeuronCoordinate &) = default;

private:
  std::uint64_t block_number_;
  std::uint64_t intermediate_index_;
};

/** Caller-owned advisory selection boundary. */
class DiagnosticResetPolicy : public DiagnosticPolymorphicPort {
public:
  [[nodiscard]] virtual std::string_view policy_identity_sha256() const = 0;
  [[nodiscard]] virtual std::vector<DiagnosticNeuronCoordinate>
  select(const DiagnosticInspection &inspection) const = 0;
};

class DiagnosticResetPlan final {
public:
  // Preserve the established const instance API. Owner: CPP shared.
  // NOLINTNEXTLINE(readability-convert-member-functions-to-static)
  [[nodiscard]] bool advisory_only() const noexcept { return true; }
  [[nodiscard]] const std::string &configuration_sha256() const noexcept {
    return configuration_sha256_;
  }
  [[nodiscard]] const std::string &inspection_identity_sha256() const noexcept {
    return inspection_identity_sha256_;
  }
  [[nodiscard]] const std::string &policy_identity_sha256() const noexcept {
    return policy_identity_sha256_;
  }
  [[nodiscard]] std::span<const DiagnosticNeuronCoordinate>
  selections() const noexcept {
    return selections_;
  }

private:
  friend class detail::DiagnosticsAccess;
  DiagnosticResetPlan(std::string configuration_sha256,
                      std::string inspection_identity_sha256,
                      std::string policy_identity_sha256,
                      std::vector<DiagnosticNeuronCoordinate> selections);

  std::string configuration_sha256_;
  std::string inspection_identity_sha256_;
  std::string policy_identity_sha256_;
  std::vector<DiagnosticNeuronCoordinate> selections_;
};

/** Validates and canonicalizes policy output without executing a reset. */
[[nodiscard]] DiagnosticResetPlan
propose_reset_plan(const DiagnosticInspection &inspection,
                   const DiagnosticResetPolicy &policy);

} // namespace kamerton::diagnostics
