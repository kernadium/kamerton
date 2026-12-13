#include "completed_reset_internal.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <utility>

#include "kamerton/configuration/initialization.hpp"

namespace kamerton::diagnostics::detail {
namespace {

[[nodiscard]] std::string parameter_seed(std::uint64_t seed) {
  return ::kamerton::configuration::format_parameter_seed(seed);
}

void require_plan_bindings(const CompletedResetContext &context) {
  const auto &fields = context.reset_event.fields();
  if (!lowercase_sha256(context.expected_action_identity_sha256) ||
      fields.action_identity_sha256 !=
          context.expected_action_identity_sha256) {
    fail(CompletedResetValidationRule::event_action_identity);
  }
  if (!context.configuration.optimizer_configuration().has_value()) {
    fail(CompletedResetValidationRule::input_authentication);
  }
  const std::string expected_seed =
      parameter_seed(context.initialization.get().parameter_seed());
  const bool plan_matches =
      context.initialization.get().initial_state_tensorpack().has_value() &&
      context.initialization.get().model_sha256() ==
          configuration::model_sha256(
              context.configuration.model_configuration()) &&
      context.initialization.get().sha256() ==
          fields.initialization_identity_sha256 &&
      context.reset_event.selected_slices().size() ==
          context.reset_plan.selections().size() &&
      fields.policy_identity_sha256.has_value() &&
      *fields.policy_identity_sha256 ==
          context.reset_plan.policy_identity_sha256() &&
      fields.parameter_seed == expected_seed &&
      context.reset_plan.configuration_sha256() ==
          context.configuration.configuration_sha256();
  const std::string_view expected_variant = configuration::identifier(
      context.configuration.optimizer_configuration()->optimizer_variant());
  const bool optimizer_matches =
      fields.optimizer_variant_id == expected_variant &&
      fields.optimizer_variant_id ==
          context.before.fields().optimizer_variant_id &&
      fields.optimizer_variant_id ==
          context.after.fields().optimizer_variant_id;
  if (!plan_matches || !optimizer_matches) {
    fail(CompletedResetValidationRule::event_plan_binding);
  }
}

void require_generation_bindings(const CompletedResetContext &context) {
  const auto &fields = context.reset_event.fields();
  const bool valid =
      fields.pre_parameter_generation_id ==
          context.before.fields().parameter_generation_id &&
      fields.post_parameter_generation_id ==
          context.after.fields().parameter_generation_id &&
      fields.pre_ledger_sha256 ==
          context.before.ledger().canonical_payload().sha256() &&
      fields.post_ledger_sha256 ==
          context.after.ledger().canonical_payload().sha256() &&
      fields.initialization_identity_sha256 ==
          context.before.ledger().initialization_identity_sha256() &&
      fields.initialization_identity_sha256 ==
          context.after.ledger().initialization_identity_sha256();
  if (!valid) {
    fail(CompletedResetValidationRule::event_generation_binding);
  }
}

void require_slice_digests(const CompletedResetEventSliceSnapshot &slice) {
  const bool valid = lowercase_sha256(slice.up_projection_row_sha256()) &&
                     lowercase_sha256(slice.gate_projection_row_sha256()) &&
                     lowercase_sha256(slice.down_projection_column_sha256());
  if (!valid) {
    fail(CompletedResetValidationRule::event_slice_digest);
  }
}

void require_selections(const CompletedResetContext &context) {
  const auto slices = context.reset_event.selected_slices();
  const auto selections = context.reset_plan.selections();
  if (slices.empty() || slices.size() != selections.size()) {
    fail(CompletedResetValidationRule::event_slice_inventory);
  }
  const auto &model = context.configuration.model_configuration();
  for (std::size_t index = 0U; index < slices.size(); ++index) {
    const auto &slice = slices[index];
    const auto &coordinate = selections[index];
    const bool in_domain =
        slice.block_number() <
            static_cast<std::uint64_t>(model.block_count()) &&
        slice.intermediate_index() <
            static_cast<std::uint64_t>(model.intermediate_width()) &&
        slice.reset_generation() != 0U &&
        slice.reset_generation() <= maximum_reset_generation;
    if (slice.block_number() != coordinate.block_number() ||
        slice.intermediate_index() != coordinate.intermediate_index() ||
        !in_domain) {
      fail(CompletedResetValidationRule::event_slice_inventory);
    }
    require_slice_digests(slice);
  }
}

using Coordinate = std::pair<std::uint64_t, std::uint64_t>;
using LedgerGenerations = std::map<Coordinate, std::uint32_t>;

[[nodiscard]] LedgerGenerations
ledger_generations(const CompletedResetLedgerSnapshot &ledger) {
  LedgerGenerations result;
  for (const auto &entry : ledger.entries()) {
    result.emplace(Coordinate{entry.block_number(), entry.intermediate_index()},
                   entry.reset_generation());
  }
  return result;
}

void apply_reset_slices(
    LedgerGenerations &expected,
    std::span<const CompletedResetEventSliceSnapshot> slices) {
  for (const auto &slice : slices) {
    const Coordinate coordinate{slice.block_number(),
                                slice.intermediate_index()};
    const auto found = expected.find(coordinate);
    const std::uint32_t prior = found == expected.end() ? 0U : found->second;
    if (prior == maximum_reset_generation) {
      fail(CompletedResetValidationRule::ledger_advance);
    }
    expected[coordinate] = prior + 1U;
  }
}

void require_ledger_image(const LedgerGenerations &expected,
                          const CompletedResetLedgerSnapshot &actual_ledger) {
  if (expected.size() != actual_ledger.entries().size()) {
    fail(CompletedResetValidationRule::ledger_advance);
  }
  std::size_t index = 0U;
  for (const auto &[coordinate, generation] : expected) {
    const auto &actual = actual_ledger.entries()[index++];
    if (coordinate !=
            Coordinate{actual.block_number(), actual.intermediate_index()} ||
        generation != actual.reset_generation()) {
      fail(CompletedResetValidationRule::ledger_advance);
    }
  }
}

void require_ledger_advance(const CompletedResetContext &context) {
  auto expected = ledger_generations(context.before.ledger());
  apply_reset_slices(expected, context.reset_event.selected_slices());
  require_ledger_image(expected, context.after.ledger());
}

void require_cohort_bindings(const CompletedResetContext &context) {
  const auto &model = context.configuration.model_configuration();
  const auto ledger = context.after.ledger().entries();
  for (const auto &slice : context.reset_event.selected_slices()) {
    const std::uint64_t expected = intermediate_cohort_ordinal(
        model, slice.block_number(), slice.intermediate_index());
    const auto coordinate =
        std::pair{slice.block_number(), slice.intermediate_index()};
    const auto found =
        std::ranges::lower_bound(ledger, coordinate, {}, [](const auto &entry) {
          return std::pair{entry.block_number(), entry.intermediate_index()};
        });
    const bool bound =
        found != ledger.end() &&
        found->block_number() == slice.block_number() &&
        found->intermediate_index() == slice.intermediate_index() &&
        found->reset_generation() == slice.reset_generation();
    if (slice.update_cohort_ordinal() != expected || !bound) {
      fail(CompletedResetValidationRule::event_cohort_binding);
    }
  }
}

} // namespace

void authenticate_event(const CompletedResetContext &context) {
  const auto &fields = context.reset_event.fields();
  if (fields.pre_parameter_generation_id ==
      fields.post_parameter_generation_id) {
    fail(CompletedResetValidationRule::event_generation_binding);
  }
  require_plan_bindings(context);
  require_generation_bindings(context);
  require_selections(context);
  require_ledger_advance(context);
  require_cohort_bindings(context);
}

} // namespace kamerton::diagnostics::detail
