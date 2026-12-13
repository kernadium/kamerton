#include "completed_reset_internal.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace kamerton::diagnostics::detail {
namespace {

[[nodiscard]] std::vector<std::uint64_t>
selected_cohorts(const CompletedResetEventSnapshot &event) {
  std::vector<std::uint64_t> selected;
  selected.reserve(event.selected_slices().size());
  for (const auto &slice : event.selected_slices()) {
    selected.push_back(slice.update_cohort_ordinal());
  }
  return selected;
}

// Postcondition compares before/after products in temporal order.
// Owner: CPP shared.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
void require_product_values(std::span<const std::uint32_t> before,
                            std::span<const std::uint32_t> after,
                            std::span<const std::uint64_t> selected) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  for (std::size_t index = 0U; index < before.size(); ++index) {
    const bool is_selected =
        std::ranges::binary_search(selected, static_cast<std::uint64_t>(index));
    const std::uint32_t expected = is_selected ? 0x3f80'0000U : before[index];
    if (after[index] != expected) {
      fail(CompletedResetValidationRule::cohort_values);
    }
  }
}

} // namespace

void require_cohort_postconditions(const CompletedResetContext &context) {
  const auto before_first =
      context.before.cohorts().first_beta_product().bits();
  const auto before_second =
      context.before.cohorts().second_beta_product().bits();
  const auto after_first = context.after.cohorts().first_beta_product().bits();
  const auto after_second =
      context.after.cohorts().second_beta_product().bits();
  const bool inventory_matches = before_first.size() == after_first.size() &&
                                 before_second.size() == after_second.size() &&
                                 context.before.cohorts().update_count() ==
                                     context.after.cohorts().update_count();
  if (!inventory_matches) {
    fail(CompletedResetValidationRule::cohort_inventory);
  }
  const auto selected = selected_cohorts(context.reset_event);
  require_product_values(before_first, after_first, selected);
  require_product_values(before_second, after_second, selected);
}

} // namespace kamerton::diagnostics::detail
