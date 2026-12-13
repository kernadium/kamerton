#pragma once

#include "kamerton/contracts/optimizer_reset.hpp"
#include "reset_internal.hpp"

namespace kamerton::hip::optimizer::detail {
namespace reset_contract = ::kamerton::contracts::optimizer_reset;

/** cpp_hip validated state projects to backend-free artifact values at the
 * boundary. */
inline reset_contract::Ledger
ledger_representation(const NeuronResetGenerationLedger &ledger) {
  reset_contract::Ledger result{
      .initialization_event_identity_sha256 =
          ledger.initialization_event_identity_sha256(),
      .entries = {},
  };
  for (const auto &entry : ledger.entries()) {
    result.entries.push_back({
        .coordinate =
            {
                .block_number = entry.block_number(),
                .intermediate_index = entry.intermediate_index(),
            },
        .neuron_reset_generation = entry.neuron_reset_generation(),
    });
  }
  return result;
}

inline NeuronResetGenerationLedger
ledger_from_representation(const reset_contract::Ledger &ledger) {
  std::vector<NeuronResetGenerationEntry> entries;
  entries.reserve(ledger.entries.size());
  for (const auto &entry : ledger.entries) {
    entries.emplace_back(entry.coordinate.block_number,
                         entry.coordinate.intermediate_index,
                         entry.neuron_reset_generation);
  }
  return {ledger.initialization_event_identity_sha256, std::move(entries)};
}

inline reset_contract::Event
event_representation(const OptimizerResetEvent &event) {
  std::vector<reset_contract::EventSlice> slices;
  for (const auto &slice : event.selected_slices()) {
    slices.push_back({
        .selection = slice.selection(),
        .up_projection_row_sha256 = slice.up_projection_row_sha256(),
        .gate_projection_row_sha256 = slice.gate_projection_row_sha256(),
        .down_projection_column_sha256 = slice.down_projection_column_sha256(),
    });
  }
  return {
      .action_identity_sha256 = event.action_identity_sha256(),
      .initialization_event_identity_sha256 =
          event.initialization_event_identity_sha256(),
      .policy_identity_sha256 = event.policy_identity_sha256(),
      .parameter_seed = event.parameter_seed(),
      .optimizer_variant =
          std::string(configuration::identifier(event.optimizer_variant())),
      .selected_slices = std::move(slices),
      .pre_parameter_generation_id = event.pre_parameter_generation().value(),
      .post_parameter_generation_id = event.post_parameter_generation().value(),
      .pre_generation_ledger_sha256 = event.pre_generation_ledger_sha256(),
      .post_generation_ledger_sha256 = event.post_generation_ledger_sha256(),
  };
}

} // namespace kamerton::hip::optimizer::detail
