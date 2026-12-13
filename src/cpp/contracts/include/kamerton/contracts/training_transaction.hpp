#pragma once

#include <cstdint>
#include <memory>
#include <string_view>

#include "kamerton/configuration/optimizer_configuration.hpp"

namespace kamerton::contracts::training {

/**
 * Opaque process-local authority for one immutable optimizer-state snapshot.
 * Retained ownership keeps a candidate's source authority live and prevents
 * address reuse from authenticating a different snapshot.
 */
class OptimizerStateIdentity final {
public:
  OptimizerStateIdentity(const OptimizerStateIdentity &) noexcept = default;
  OptimizerStateIdentity &
  operator=(const OptimizerStateIdentity &) noexcept = default;
  OptimizerStateIdentity(OptimizerStateIdentity &&) noexcept = default;
  OptimizerStateIdentity &
  operator=(OptimizerStateIdentity &&) noexcept = default;
  ~OptimizerStateIdentity() = default;

  /** Mints a fresh non-serializable authority for a newly produced state. */
  [[nodiscard]] static OptimizerStateIdentity fresh();

  friend bool operator==(const OptimizerStateIdentity &,
                         const OptimizerStateIdentity &) noexcept = default;

private:
  struct Authority;
  explicit OptimizerStateIdentity(std::shared_ptr<const Authority> authority);

  std::shared_ptr<const Authority> authority_;
};

/** Lightweight engine-neutral identities for one live runner training state. */
struct LiveStateReceipt final {
  std::string_view parameter_generation;
  std::string_view optimizer_generation;
  std::uint64_t optimizer_update_count;
  configuration::OptimizerVariant optimizer_variant;
  OptimizerStateIdentity optimizer_state_identity;
};

/** Borrowed source identity attached to one complete gradient inventory. */
struct GradientReceipt final {
  std::string_view parameter_generation;
};

/** Lightweight before/after identities attached to one optimizer candidate. */
struct OptimizerCandidateReceipt final {
  std::string_view source_parameter_generation;
  std::uint64_t source_update_count;
  std::string_view result_parameter_generation;
  std::string_view result_optimizer_generation;
  std::uint64_t result_update_count;
  configuration::OptimizerVariant optimizer_variant;
  OptimizerStateIdentity source_optimizer_state_identity;
  OptimizerStateIdentity result_optimizer_state_identity;
};

/** Closed result of backend-free runner transaction validation. */
enum class ValidationResult : std::uint8_t {
  valid,
  live_optimizer_generation_mismatch,
  stale_source_receipt,
  invalid_transition_receipt,
};

/** Validates that live parameters and optimizer state share one generation. */
[[nodiscard]] ValidationResult
validate_live_state(const LiveStateReceipt &live) noexcept;

/** Validates that gradients and live optimizer state share one generation. */
[[nodiscard]] ValidationResult
validate_gradient_source(const LiveStateReceipt &live,
                         const GradientReceipt &gradient) noexcept;

/** Validates a one-update optimizer transition before runner-owned adoption. */
[[nodiscard]] ValidationResult validate_optimizer_candidate(
    const LiveStateReceipt &live,
    const OptimizerCandidateReceipt &candidate) noexcept;

} // namespace kamerton::contracts::training
