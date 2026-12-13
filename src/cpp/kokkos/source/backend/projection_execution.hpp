#pragma once

#include <cstdint>
#include <optional>
#include <utility>

#include "kamerton/kokkos/backend/device_tensor.hpp"

namespace kamerton::kokkos::backend::detail {

/** Per-call host witness of successful real projection launches and fences.
 * Only the low-level projection completion sites record work. No clocks or
 * changes to device arithmetic, launches or synchronization are introduced. */
class ProjectionExecutionWitness final {
public:
  ProjectionExecutionWitness() : previous_(std::exchange(active, this)) {}
  ~ProjectionExecutionWitness() { active = previous_; }
  ProjectionExecutionWitness(const ProjectionExecutionWitness &) = delete;
  ProjectionExecutionWitness &
  operator=(const ProjectionExecutionWitness &) = delete;
  ProjectionExecutionWitness(ProjectionExecutionWitness &&) = delete;
  ProjectionExecutionWitness &operator=(ProjectionExecutionWitness &&) = delete;

  void expect_input(contracts::StorageIdentity identity) {
    expected_ = identity;
  }
  static void completed(contracts::StorageIdentity input) {
    if (active != nullptr) {
      if (active->count_ == 0U) {
        active->first_ = input;
      }
      ++active->count_;
    }
  }
  // derived from GRAPH-001: one input projection, three projections per
  // residual block (up, gate and down) and one output projection.
  void require_complete(std::uint64_t blocks) const {
    if (!expected_ || first_ != expected_ || count_ != 2U + (3U * blocks)) {
      throw DeviceError(
          DeviceErrorCode::runtime_failure,
          "resident prediction did not execute every input-bound projection");
    }
  }
  [[nodiscard]] std::uint64_t count() const noexcept { return count_; }

private:
  inline static thread_local ProjectionExecutionWitness *active = nullptr;
  ProjectionExecutionWitness *previous_;
  std::optional<contracts::StorageIdentity> expected_;
  std::optional<contracts::StorageIdentity> first_;
  std::uint64_t count_ = 0U;
};

} // namespace kamerton::kokkos::backend::detail
