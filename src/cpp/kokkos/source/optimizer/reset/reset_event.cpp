#include "kamerton/kokkos/optimizer/reset.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../optimizer_internal.hpp"
#include "kamerton/cryptography/sha256.hpp"
#include "kamerton/kokkos/configuration/parameter_shape_plan.hpp"
#include "kamerton/optimizer/representation/neuron_reset_artifact.hpp"

#include "reset_execution_internal.hpp"

namespace kamerton::kokkos::optimizer::inline reset_execution_internal {
namespace artifact = ::kamerton::optimizer::representation;
namespace {
constexpr std::string_view reset_generation_domain =
    "kamerton:cpp_kokkos:optimizer-reset-generation:v1";
} // namespace
// Rule: bugprone-easily-swappable-parameters
// Reason: Generation transcripts order independently bound pre- and post-
// ledger digests.
// Owner: CPP Kokkos
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
[[nodiscard]] std::string derive_generation(
    const configuration::AdmittedConfiguration &configuration,
    const engine::ParameterRegistry &parameters, const OptimizerState &state,
    std::string_view pre_ledger_sha256, std::string_view post_ledger_sha256,
    const OptimizerResetRequest &request,
    std::span<const AuthenticatedSlice> slices) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  cryptography::Sha256 digest;
  detail::append_text(digest, reset_generation_domain);
  detail::append_text(digest, configuration.configuration_sha256());
  detail::append_text(digest, parameters.generation_identity().value());
  detail::append_text(digest, state.parameter_generation_identity().value());
  detail::append_text(digest, pre_ledger_sha256);
  detail::append_text(digest, post_ledger_sha256);
  detail::append_text(digest, request.action_identity_sha256());
  detail::append_u32(digest, std::to_underlying(state.optimizer_variant()));
  detail::append_u64(digest, state.cohort_ages().update_count());
  detail::append_u64(digest, static_cast<std::uint64_t>(slices.size()));
  for (const AuthenticatedSlice &slice : slices) {
    detail::append_u64(digest, slice.selection.coordinate.block_number);
    detail::append_u64(digest, slice.selection.coordinate.intermediate_index);
    detail::append_u64(digest, slice.selection.update_cohort_ordinal);
    detail::append_u32(digest, slice.selection.neuron_reset_generation);
    detail::append_text(digest,
                        artifact::slice_sha256(slice.up_name, slice.up));
    detail::append_text(digest,
                        artifact::slice_sha256(slice.gate_name, slice.gate));
    detail::append_text(digest,
                        artifact::slice_sha256(slice.down_name, slice.down));
  }
  return digest.finalize_hex();
}
[[nodiscard]] reset_contract::Event build_event(
    const configuration::AuthenticatedInitializationInput &initialization,
    const OptimizerState &state, const NeuronResetLedgerState &prior,
    const NeuronResetLedgerState &next, const OptimizerResetRequest &request,
    std::string_view pre_generation, std::string_view post_generation,
    std::span<const AuthenticatedSlice> slices) {
  std::vector<reset_contract::EventSlice> event_slices;
  event_slices.reserve(slices.size());
  for (const AuthenticatedSlice &slice : slices) {
    event_slices.push_back({
        .selection = slice.selection,
        .up_projection_row_sha256 =
            artifact::slice_sha256(slice.up_name, slice.up),
        .gate_projection_row_sha256 =
            artifact::slice_sha256(slice.gate_name, slice.gate),
        .down_projection_column_sha256 =
            artifact::slice_sha256(slice.down_name, slice.down),
    });
  }
  return {
      .action_identity_sha256 = request.action_identity_sha256(),
      .initialization_event_identity_sha256 =
          prior.ledger().initialization_event_identity_sha256,
      .policy_identity_sha256 = request.policy_identity_sha256(),
      .parameter_seed =
          artifact::parameter_seed_identity(initialization.parameter_seed()),
      .optimizer_variant =
          std::string(configuration::identifier(state.optimizer_variant())),
      .selected_slices = std::move(event_slices),
      .pre_parameter_generation_id = std::string(pre_generation),
      .post_parameter_generation_id = std::string(post_generation),
      .pre_generation_ledger_sha256 = prior.sha256(),
      .post_generation_ledger_sha256 = next.sha256(),
  };
}
} // namespace kamerton::kokkos::optimizer::inline reset_execution_internal
