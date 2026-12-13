#pragma once

#include <utility>

namespace kamerton::kokkos::runner::detail {

/** Scoped native negative control. No request, environment or protocol knob
 * can enable this planted cached return. The production witness must refuse it.
 */
class ResidentProbeCachedReturnControl final {
public:
  ResidentProbeCachedReturnControl()
      : previous_(std::exchange(pending, true)) {}
  ~ResidentProbeCachedReturnControl() { pending = previous_; }
  ResidentProbeCachedReturnControl(const ResidentProbeCachedReturnControl &) =
      delete;
  ResidentProbeCachedReturnControl &
  operator=(const ResidentProbeCachedReturnControl &) = delete;
  ResidentProbeCachedReturnControl(ResidentProbeCachedReturnControl &&) =
      delete;
  ResidentProbeCachedReturnControl &
  operator=(ResidentProbeCachedReturnControl &&) = delete;
  [[nodiscard]] static bool consume() { return std::exchange(pending, false); }

private:
  inline static thread_local bool pending = false;
  bool previous_;
};

} // namespace kamerton::kokkos::runner::detail
