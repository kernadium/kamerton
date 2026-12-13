#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace kamerton::hip::optimizer {

inline constexpr std::uint32_t maximum_neuron_reset_generation = 30'023'997U;

/** One committed positive reset generation for one block-intermediate slice. */
class NeuronResetGenerationEntry final {
public:
  NeuronResetGenerationEntry(std::uint64_t block_number,
                             std::uint64_t intermediate_index,
                             std::uint32_t neuron_reset_generation);

  [[nodiscard]] std::uint64_t block_number() const noexcept {
    return block_number_;
  }
  [[nodiscard]] std::uint64_t intermediate_index() const noexcept {
    return intermediate_index_;
  }
  [[nodiscard]] std::uint32_t neuron_reset_generation() const noexcept {
    return neuron_reset_generation_;
  }

  friend bool operator==(const NeuronResetGenerationEntry &,
                         const NeuronResetGenerationEntry &) = default;

private:
  std::uint64_t block_number_;
  std::uint64_t intermediate_index_;
  std::uint32_t neuron_reset_generation_;
};

/** Immutable sparse reset-continuity ledger for one initialization lineage. */
class NeuronResetGenerationLedger final {
public:
  NeuronResetGenerationLedger(std::string initialization_event_identity_sha256,
                              std::vector<NeuronResetGenerationEntry> entries);

  [[nodiscard]] static NeuronResetGenerationLedger
  root(std::string initialization_event_identity_sha256);

  [[nodiscard]] const std::string &
  initialization_event_identity_sha256() const & noexcept {
    return initialization_event_identity_sha256_;
  }
  [[nodiscard]] std::span<const NeuronResetGenerationEntry>
  entries() const & noexcept {
    return entries_;
  }

  friend bool operator==(const NeuronResetGenerationLedger &,
                         const NeuronResetGenerationLedger &) = default;

private:
  std::string initialization_event_identity_sha256_;
  std::vector<NeuronResetGenerationEntry> entries_;
};

} // namespace kamerton::hip::optimizer
