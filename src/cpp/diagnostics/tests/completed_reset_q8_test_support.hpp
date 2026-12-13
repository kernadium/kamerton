#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>

#include "completed_reset_test_support.hpp"

namespace kamerton::diagnostics::completed_reset_test_support {

enum class SelectedQ8ReplayMode : std::uint8_t {
  valid,
  unavailable,
  stale_image,
};

class SelectedQ8Replay final : public CompletedResetQ8Replay {
public:
  explicit SelectedQ8Replay(
      SelectedQ8ReplayMode mode = SelectedQ8ReplayMode::valid)
      : mode_(mode) {}

  [[nodiscard]] std::optional<CompletedResetMomentSnapshot>
  replay(const CompletedResetQ8ReplayRequest &request) const override {
    ++call_count_;
    const bool selected_parameter =
        is_selected_role(request.parameter().graph_role());
    const std::uint8_t expected = selected_parameter ? 1U : 0U;
    const bool bitmap_matches = std::ranges::all_of(
        request.selected_elements(),
        [expected](std::uint8_t value) { return value == expected; });
    requests_match_ =
        requests_match_ && bitmap_matches &&
        request.parameter().shape().checked_element_count() == 4096U;
    if (!selected_parameter) {
      return request.before();
    }
    ++selected_call_count_;
    if (mode_ == SelectedQ8ReplayMode::unavailable) {
      return std::nullopt;
    }
    if (mode_ == SelectedQ8ReplayMode::stale_image) {
      return request.before();
    }
    return q8_moment(request.selected_elements().size(), std::byte{0U});
  }

  [[nodiscard]] std::size_t call_count() const noexcept { return call_count_; }
  [[nodiscard]] std::size_t selected_call_count() const noexcept {
    return selected_call_count_;
  }
  [[nodiscard]] bool requests_match() const noexcept { return requests_match_; }

private:
  SelectedQ8ReplayMode mode_;
  mutable std::size_t call_count_ = 0U;
  mutable std::size_t selected_call_count_ = 0U;
  mutable bool requests_match_ = true;
};

} // namespace kamerton::diagnostics::completed_reset_test_support
