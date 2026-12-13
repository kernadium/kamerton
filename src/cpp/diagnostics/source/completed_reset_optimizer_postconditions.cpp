#include "completed_reset_internal.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

namespace kamerton::diagnostics::detail {
namespace {

void require_binary32_moment(std::span<const std::uint8_t> selected,
                             const CompletedResetMomentSnapshot &before,
                             const CompletedResetMomentSnapshot &after) {
  if (!before.binary32().has_value() || !after.binary32().has_value()) {
    fail(CompletedResetValidationRule::snapshot_representation);
  }
  const auto before_bits = before.binary32()->bits();
  const auto after_bits = after.binary32()->bits();
  for (std::size_t index = 0U; index < selected.size(); ++index) {
    const std::uint32_t expected =
        selected[index] == 0U ? before_bits[index] : 0U;
    if (after_bits[index] != expected) {
      fail(CompletedResetValidationRule::binary32_moment_image);
    }
  }
}

void require_replayed_q8(
    const CompletedResetMomentSnapshot &replayed,
    const configuration::ParameterShapeDescriptor &descriptor) {
  if (replayed.representation_id() != blockwise_q8_representation ||
      replayed.binary32().has_value() || !replayed.codes().has_value() ||
      !replayed.scales().has_value()) {
    fail(CompletedResetValidationRule::q8_moment_replay);
  }
  const std::uint64_t extent = descriptor.shape().checked_element_count();
  const std::uint64_t scales =
      (extent + blockwise_q8_block_size - 1U) / blockwise_q8_block_size;
  if (extent > std::numeric_limits<std::size_t>::max() ||
      scales > std::numeric_limits<std::size_t>::max()) {
    fail(CompletedResetValidationRule::input_authentication);
  }
  require_byte_payload(*replayed.codes(), static_cast<std::size_t>(extent),
                       CompletedResetValidationRule::q8_moment_replay);
  require_binary32_payload(*replayed.scales(), static_cast<std::size_t>(scales),
                           CompletedResetValidationRule::q8_moment_replay);
}

// Q8 postcondition compares before/after moments in temporal order.
// Owner: CPP shared.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
void require_q8_moment(
    const CompletedResetContext &context,
    const configuration::ParameterShapeDescriptor &descriptor,
    std::span<const std::uint8_t> selected,
    const CompletedResetMomentSnapshot &before,
    const CompletedResetMomentSnapshot &after, CompletedResetMomentKind kind) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const auto request =
      CompletedResetAccess::q8_request(descriptor, kind, before, selected);
  const auto replayed = context.q8_replay.replay(request);
  if (!replayed.has_value()) {
    fail(CompletedResetValidationRule::q8_moment_replay);
  }
  require_replayed_q8(*replayed, descriptor);
  // Const-reference getters expose the same owned optionals checked by
  // require_replayed_q8 and validate_core's authenticate_snapshot(after).
  // Neither snapshot changes before these comparisons.
  // Owner: CPP shared.
  // NOLINTBEGIN(bugprone-unchecked-optional-access)
  const bool codes =
      replayed->codes()->bytes().size() == after.codes()->bytes().size() &&
      std::ranges::equal(replayed->codes()->bytes(), after.codes()->bytes());
  const bool scales =
      replayed->scales()->bits().size() == after.scales()->bits().size() &&
      std::ranges::equal(replayed->scales()->bits(), after.scales()->bits());
  // NOLINTEND(bugprone-unchecked-optional-access)
  if (!codes || !scales) {
    fail(CompletedResetValidationRule::q8_moment_image);
  }
}

void require_moment(const CompletedResetContext &context,
                    const configuration::ParameterShapeDescriptor &descriptor,
                    std::span<const std::uint8_t> selected,
                    const CompletedResetMomentSnapshot &before,
                    const CompletedResetMomentSnapshot &after,
                    CompletedResetMomentKind kind) {
  if (before.representation_id() == binary32_representation) {
    require_binary32_moment(selected, before, after);
  } else {
    require_q8_moment(context, descriptor, selected, before, after, kind);
  }
}

} // namespace

void require_optimizer_postconditions(
    const CompletedResetContext &context,
    const configuration::ParameterShapePlan &parameter_plan) {
  for (std::uint64_t ordinal = 0U; ordinal < parameter_plan.size(); ++ordinal) {
    const auto descriptor = parameter_plan.at(ordinal);
    const auto index = static_cast<std::size_t>(ordinal);
    const auto selected =
        selected_elements(descriptor, context.reset_event.selected_slices());
    const auto &before = context.before.parameters()[index];
    const auto &after = context.after.parameters()[index];
    require_moment(context, descriptor, selected, before.first_moment(),
                   after.first_moment(), CompletedResetMomentKind::first);
    require_moment(context, descriptor, selected, before.second_moment(),
                   after.second_moment(), CompletedResetMomentKind::second);
  }
}

} // namespace kamerton::diagnostics::detail
