#pragma once

#include "kamerton/contracts/capability_snapshot.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <string>

namespace kamerton::kokkos::engine::detail {

struct DeviceStoreAddWitness final {
  std::uint32_t initial_binary32_bits;
  std::uint32_t increment_binary32_bits;
  std::uint32_t stored_binary_width;
  std::uint32_t expected_stored_bits;
  std::uint32_t observed_stored_bits;

  [[nodiscard]] bool passed() const noexcept {
    return expected_stored_bits == observed_stored_bits;
  }
};

struct RuntimeCapabilityObservation final {
  std::string runtime_architecture;
  std::string device_name;
  int device_ordinal;
  int hip_runtime_version;
  int hip_driver_version;
  int kokkos_version;
  std::uint64_t compute_unit_count;
  std::uint64_t wave_width;
  std::uint64_t shared_memory_per_block;
  DeviceStoreAddWitness binary32_store_add;
  std::array<DeviceStoreAddWitness, 2U> bfloat16_store_add;
  std::uint64_t openmp_concurrency = 0U;

  [[nodiscard]] contracts::CapabilityAnswer
  binary32_type_answer() const noexcept {
    if (runtime_architecture.empty() || device_ordinal < 0 ||
        binary32_store_add.stored_binary_width != 32U) {
      return contracts::CapabilityAnswer::not_claimed;
    }
    return contracts::capability_answer(binary32_store_add.passed());
  }
  [[nodiscard]] contracts::CapabilityAnswer
  bfloat16_type_answer() const noexcept {
    if (runtime_architecture.empty() || device_ordinal < 0 ||
        !std::ranges::all_of(
            bfloat16_store_add,
            [](const auto &witness) {
              return witness.stored_binary_width == 16U;
            })) {
      return contracts::CapabilityAnswer::not_claimed;
    }
    return contracts::capability_answer(std::ranges::all_of(
        bfloat16_store_add, &DeviceStoreAddWitness::passed));
  }
  [[nodiscard]] bool binary32_type_present() const noexcept {
    return binary32_type_answer() == contracts::CapabilityAnswer::proven_true;
  }
  [[nodiscard]] bool bfloat16_type_present() const noexcept {
    return bfloat16_type_answer() == contracts::CapabilityAnswer::proven_true;
  }
};

/** Engine-owned observation hook implemented by the selected backend. */
[[nodiscard]] RuntimeCapabilityObservation query_runtime_capability();

} // namespace kamerton::kokkos::engine::detail
