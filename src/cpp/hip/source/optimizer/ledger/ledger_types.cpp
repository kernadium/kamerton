#include "kamerton/hip/optimizer/ledger.hpp"

#include <cstddef>
#include <utility>
#include <vector>

#include "../optimizer_internal.hpp"

namespace kamerton::hip::optimizer {

// Rule: bugprone-easily-swappable-parameters
// Reason: Ledger API orders block, member, then generation.
// Owner: CPP HIP
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
NeuronResetGenerationEntry::NeuronResetGenerationEntry(
    std::uint64_t block_number, std::uint64_t intermediate_index,
    std::uint32_t neuron_reset_generation)
    // NOLINTEND(bugprone-easily-swappable-parameters)
    : block_number_(block_number), intermediate_index_(intermediate_index),
      neuron_reset_generation_(neuron_reset_generation) {
  if (neuron_reset_generation_ == 0U ||
      neuron_reset_generation_ > maximum_neuron_reset_generation) {
    throw OptimizerError(OptimizerErrorCode::invalid_state,
                         "neuron reset ledger generation is outside PRNG-001");
  }
}

NeuronResetGenerationLedger::NeuronResetGenerationLedger(
    std::string initialization_event_identity_sha256,
    std::vector<NeuronResetGenerationEntry> entries)
    : initialization_event_identity_sha256_(
          std::move(initialization_event_identity_sha256)),
      entries_(std::move(entries)) {
  if (!detail::lowercase_sha256(initialization_event_identity_sha256_)) {
    throw OptimizerError(
        OptimizerErrorCode::invalid_state,
        "neuron reset ledger lineage is not lowercase SHA-256");
  }
  for (std::size_t index = 1U; index < entries_.size(); ++index) {
    const auto previous = std::pair(entries_[index - 1U].block_number(),
                                    entries_[index - 1U].intermediate_index());
    const auto current = std::pair(entries_[index].block_number(),
                                   entries_[index].intermediate_index());
    if (previous >= current) {
      throw OptimizerError(
          OptimizerErrorCode::invalid_state,
          "neuron reset ledger coordinates are not unique and sorted");
    }
  }
}

NeuronResetGenerationLedger NeuronResetGenerationLedger::root(
    std::string initialization_event_identity_sha256) {
  return NeuronResetGenerationLedger(
      std::move(initialization_event_identity_sha256), {});
}

} // namespace kamerton::hip::optimizer
