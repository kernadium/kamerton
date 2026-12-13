#pragma once

#include <algorithm>
#include <span>
#include <string_view>

#include "kamerton/artifacts/filesystem.hpp"
#include "kamerton/configuration/configuration.hpp"
#include "kamerton/configuration/initialization.hpp"

namespace kamerton::runner {

/** Cross-artifact lineage fields extracted from an authenticated reset event.
 */
struct ResetEventLineageFields final {
  std::string_view optimizer_variant;
  std::string_view initialization_event_identity_sha256;
  std::string_view parameter_seed;
  std::string_view post_generation_ledger_sha256;
};

/** Locate the optional `last_reset_event` input and enforce that its presence
 * matches whether the neuron reset generation ledger is nonempty. Returns
 * nullptr when no reset history exists. */
template <typename OnMismatch>
[[nodiscard]] const artifacts::ArtifactPayload *
find_required_reset_event(std::span<const artifacts::ArtifactPayload> inputs,
                          bool ledger_is_empty, const OnMismatch &on_mismatch) {
  const auto found = std::ranges::find_if(inputs, [](const auto &payload) {
    return payload.reference().name() == "last_reset_event";
  });
  const bool has_reset = found != inputs.end();
  if (has_reset == ledger_is_empty) {
    on_mismatch(
        "last_reset_event is required exactly for nonempty reset history");
  }
  return has_reset ? &*found : nullptr;
}

/** Verify that an authenticated reset event joins the admitted optimizer
 * variant, initialization record identity and parameter seed, and current
 * ledger SHA-256. */
[[nodiscard]] inline bool reset_event_joins_lineage(
    const configuration::OptimizerConfiguration &optimizer,
    const configuration::AuthenticatedInitializationRecord &initialization,
    std::string_view expected_ledger_sha256,
    const ResetEventLineageFields &event) noexcept {
  return event.optimizer_variant ==
             configuration::identifier(optimizer.optimizer_variant()) &&
         event.initialization_event_identity_sha256 ==
             initialization.sha256() &&
         event.parameter_seed == initialization.parameter_seed_identity() &&
         event.post_generation_ledger_sha256 == expected_ledger_sha256;
}

} // namespace kamerton::runner
