#pragma once

#include <cstdint>
#include <span>
#include <stdexcept>

#include "kamerton/configuration/configuration.hpp"
#include "kamerton/contracts/optimizer_reset.hpp"

namespace kamerton::optimizer::representation {

/**
 * Advance an authenticated ledger for canonical block-intermediate
 * coordinates. This leaf owns only the closed cohort/generation derivation;
 * engines retain authority authentication, reset policy, storage, and
 * adoption.
 */
[[nodiscard]] contracts::optimizer_reset::LedgerAdvance
advance_neuron_reset_ledger(
    const contracts::optimizer_reset::ModelDimensions &dimensions,
    const contracts::optimizer_reset::Ledger &prior,
    std::span<const contracts::optimizer_reset::Coordinate> coordinates);

[[nodiscard]] inline contracts::optimizer_reset::ModelDimensions
reset_model_dimensions(
    const configuration::ModelConfiguration &model) noexcept {
  return {
      .block_count = static_cast<std::uint64_t>(model.block_count()),
      .model_width = static_cast<std::uint64_t>(model.model_width()),
      .intermediate_width =
          static_cast<std::uint64_t>(model.intermediate_width()),
  };
}

template <typename ErrorType, auto InvalidCode, auto OverflowCode>
[[nodiscard]] contracts::optimizer_reset::LedgerAdvance
advance_neuron_reset_ledger_or_throw(
    const configuration::ModelConfiguration &model,
    const contracts::optimizer_reset::Ledger &prior,
    std::span<const contracts::optimizer_reset::Coordinate> coordinates) {
  try {
    return advance_neuron_reset_ledger(reset_model_dimensions(model), prior,
                                       coordinates);
  } catch (const std::invalid_argument &error) {
    throw ErrorType(InvalidCode, error.what());
  } catch (const std::overflow_error &error) {
    throw ErrorType(OverflowCode, error.what());
  }
}

} // namespace kamerton::optimizer::representation
