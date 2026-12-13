#include "../persistence/persistence_internal.hpp"
#include "../reset/reset_representation.hpp"
#include "kamerton/optimizer/representation/neuron_reset_artifact.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "../optimizer_internal.hpp"

namespace kamerton::hip::optimizer::detail {
namespace {

constexpr std::string_view ledger_prefix =
    "{\"initialization_event_identity_sha256\":";
constexpr std::string_view entries_prefix =
    ",\"neuron_reset_generation_entries\":[";
constexpr std::string_view entry_prefix = "{\"block_number\":";
constexpr std::string_view entry_middle = ",\"intermediate_index\":";
constexpr std::string_view generation_prefix = ",\"neuron_reset_generation\":";
constexpr std::string_view ledger_suffix =
    "],\"schema\":\"kamerton.neuron-reset-generation-ledger/v1\"}";

[[nodiscard]] std::uint64_t decimal_digits(std::uint64_t value) noexcept {
  std::uint64_t digits = 1U;
  while (value >= 10U) {
    value /= 10U;
    ++digits;
  }
  return digits;
}

[[nodiscard]] std::uint64_t
maximum_ledger_bytes(const configuration::ModelConfiguration &model) {
  const std::uint64_t blocks = static_cast<std::uint64_t>(model.block_count());
  const std::uint64_t intermediate =
      static_cast<std::uint64_t>(model.intermediate_width());
  if (blocks > std::numeric_limits<std::uint64_t>::max() / intermediate) {
    throw OptimizerError(OptimizerErrorCode::extent_unrepresentable,
                         "neuron reset ledger coordinate count overflowed");
  }
  const std::uint64_t entry_count = blocks * intermediate;
  const std::uint64_t fixed =
      static_cast<std::uint64_t>(ledger_prefix.size() + 2U + 64U +
                                 entries_prefix.size() + ledger_suffix.size());
  const std::uint64_t entry_fixed =
      static_cast<std::uint64_t>(entry_prefix.size() + entry_middle.size() +
                                 generation_prefix.size() + 5U);
  const std::uint64_t entry_size =
      entry_fixed + decimal_digits(blocks - 1U) +
      decimal_digits(intermediate - 1U) +
      decimal_digits(maximum_neuron_reset_generation);
  if (entry_count != 0U &&
      entry_size > (std::numeric_limits<std::uint64_t>::max() - fixed -
                    (entry_count - 1U)) /
                       entry_count) {
    throw OptimizerError(OptimizerErrorCode::extent_unrepresentable,
                         "neuron reset ledger byte bound overflowed");
  }
  return fixed + (entry_count * entry_size) + (entry_count - 1U);
}

} // namespace

void validate_ledger(const configuration::ModelConfiguration &model,
                     const NeuronResetGenerationLedger &ledger) {
  const std::uint64_t blocks = static_cast<std::uint64_t>(model.block_count());
  const std::uint64_t intermediate =
      static_cast<std::uint64_t>(model.intermediate_width());
  for (const auto &entry : ledger.entries()) {
    if (entry.block_number() >= blocks ||
        entry.intermediate_index() >= intermediate ||
        entry.neuron_reset_generation() == 0U ||
        entry.neuron_reset_generation() > maximum_neuron_reset_generation) {
      throw OptimizerError(OptimizerErrorCode::artifact_mismatch,
                           "neuron reset ledger is outside the live graph");
    }
  }
}

std::vector<std::byte>
encode_ledger(const configuration::ModelConfiguration &model,
              const NeuronResetGenerationLedger &ledger) {
  validate_ledger(model, ledger);
  auto bytes = ::kamerton::optimizer::representation::encode_ledger(
      ledger_representation(ledger));
  if (bytes.size() > maximum_ledger_bytes(model) ||
      bytes.size() > maximum_member_byte_count) {
    throw OptimizerError(OptimizerErrorCode::artifact_mismatch,
                         "neuron reset ledger exceeds its bound");
  }
  return bytes;
}

NeuronResetGenerationLedger
decode_ledger(const configuration::ModelConfiguration &model,
              std::span<const std::byte> bytes,
              const PayloadIdentity &identity) {
  if (identity.byte_count() > maximum_ledger_bytes(model) ||
      identity.byte_count() > maximum_member_byte_count) {
    throw OptimizerError(OptimizerErrorCode::artifact_mismatch,
                         "neuron reset ledger exceeds its bound");
  }
  try {
    auto ledger = ledger_from_representation(
        ::kamerton::optimizer::representation::decode_ledger(
            bytes, identity.byte_count(), identity.sha256()));
    validate_ledger(model, ledger);
    return ledger;
  } catch (const ::kamerton::optimizer::representation::ArtifactError &error) {
    throw OptimizerError(OptimizerErrorCode::artifact_mismatch, error.what());
  }
}

} // namespace kamerton::hip::optimizer::detail
