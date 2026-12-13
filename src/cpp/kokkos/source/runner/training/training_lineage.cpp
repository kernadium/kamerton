#include "training_request.hpp"

#include <algorithm>
#include <utility>

#include "kamerton/kokkos/runner/runner_error.hpp"
#include "kamerton/optimizer/representation/neuron_reset_artifact.hpp"
#include "kamerton/runner/training_lineage.hpp"

namespace kamerton::kokkos::runner::detail {
namespace reset = contracts::optimizer_reset;
namespace {

[[noreturn]] void mismatch(std::string_view message) {
  throw RunnerError(RunnerErrorCode::invalid_artifact, message);
}

void require_slice(const reset::EventSlice &slice, const reset::Ledger &ledger,
                   const configuration::ModelConfiguration &model) {
  const auto coordinate = slice.selection.coordinate;
  const auto width = static_cast<std::uint64_t>(model.model_width());
  const auto intermediate =
      static_cast<std::uint64_t>(model.intermediate_width());
  const auto expected_cohort =
      width + (coordinate.block_number * (width + intermediate)) + width +
      coordinate.intermediate_index;
  const auto entry = std::ranges::find(ledger.entries, coordinate,
                                       &reset::LedgerEntry::coordinate);
  if (std::cmp_greater_equal(coordinate.block_number, model.block_count()) ||
      coordinate.intermediate_index >= intermediate ||
      slice.selection.update_cohort_ordinal != expected_cohort ||
      entry == ledger.entries.end() ||
      entry->neuron_reset_generation !=
          slice.selection.neuron_reset_generation) {
    mismatch("last reset selection does not join the current model and ledger");
  }
}

} // namespace

void validate_reset_history(
    const configuration::AdmittedConfiguration &configuration,
    const optimizer::NeuronResetLedgerState &ledger,
    const ::kamerton::configuration::AuthenticatedInitializationRecord
        &initialization,
    std::span<const artifacts::ArtifactPayload> inputs) {
  const auto *const found = ::kamerton::runner::find_required_reset_event(
      inputs, ledger.ledger().entries.empty(), mismatch);
  if (found == nullptr) {
    return;
  }
  static_cast<void>(canonical_control(*found));
  const auto event = ::kamerton::optimizer::representation::decode_event(
      found->bytes(), found->bytes().size(), found->reference().sha256());
  const auto &optimizer = configuration.optimizer_configuration();
  if (!optimizer.has_value()) {
    throw RunnerError(
        RunnerErrorCode::invalid_operation_shape,
        "reset lineage requires an admitted optimizer configuration");
  }
  if (!::kamerton::runner::reset_event_joins_lineage(
          *optimizer, initialization, ledger.sha256(),
          {
              .optimizer_variant = event.optimizer_variant,
              .initialization_event_identity_sha256 =
                  event.initialization_event_identity_sha256,
              .parameter_seed = event.parameter_seed,
              .post_generation_ledger_sha256 =
                  event.post_generation_ledger_sha256,
          }) ||
      event.selected_slices.empty()) {
    mismatch("last reset event does not join current initialization, policy "
             "and ledger");
  }
  for (const auto &slice : event.selected_slices) {
    require_slice(slice, ledger.ledger(), configuration.model_configuration());
  }
  // Historical optimizer updates may advance the parameter generation, but
  // cannot rewrite this event or its unchanged sparse reset ledger.
}

} // namespace kamerton::kokkos::runner::detail
