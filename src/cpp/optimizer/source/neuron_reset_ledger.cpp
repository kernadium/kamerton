#include "kamerton/optimizer/representation/neuron_reset_ledger.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include "kamerton/configuration/checked_arithmetic.hpp"

namespace kamerton::optimizer::representation {
namespace reset_contract = ::kamerton::contracts::optimizer_reset;
namespace {

using ::kamerton::configuration::checked_add_u64;
using ::kamerton::configuration::checked_multiply_u64;
using reset_contract::Coordinate;
using reset_contract::Ledger;
using reset_contract::LedgerEntry;
using reset_contract::ModelDimensions;
using reset_contract::Selection;

constexpr std::string_view add_overflow_message =
    "reset cohort ordinal addition overflowed";
constexpr std::string_view multiply_overflow_message =
    "reset cohort ordinal multiplication overflowed";

void validate_dimensions(const ModelDimensions &dimensions) {
  if (dimensions.block_count == 0U || dimensions.model_width == 0U ||
      dimensions.intermediate_width == 0U) {
    throw std::invalid_argument("reset model dimensions must be positive");
  }
}

void validate_coordinate(const ModelDimensions &dimensions,
                         const Coordinate &coordinate) {
  if (coordinate.block_number >= dimensions.block_count ||
      coordinate.intermediate_index >= dimensions.intermediate_width) {
    throw std::invalid_argument("reset coordinate is outside the model");
  }
}

void validate_prior(const ModelDimensions &dimensions, const Ledger &prior) {
  for (std::size_t index = 0U; index < prior.entries.size(); ++index) {
    const LedgerEntry &entry = prior.entries[index];
    validate_coordinate(dimensions, entry.coordinate);
    if (entry.neuron_reset_generation == 0U ||
        entry.neuron_reset_generation >
            reset_contract::maximum_neuron_reset_generation ||
        (index != 0U &&
         !(prior.entries[index - 1U].coordinate < entry.coordinate))) {
      throw std::invalid_argument("reset ledger is outside its closed bounds");
    }
  }
}

void validate_selection(const ModelDimensions &dimensions,
                        std::span<const Coordinate> coordinates) {
  if (coordinates.empty()) {
    throw std::invalid_argument("reset coordinate selection is empty");
  }
  for (std::size_t index = 0U; index < coordinates.size(); ++index) {
    validate_coordinate(dimensions, coordinates[index]);
    if (index != 0U && !(coordinates[index - 1U] < coordinates[index])) {
      throw std::invalid_argument(
          "reset coordinates are not unique and canonical");
    }
  }
}

[[nodiscard]] std::uint64_t cohort_ordinal(const ModelDimensions &dimensions,
                                           const Coordinate &coordinate) {
  const std::uint64_t block_width =
      checked_add_u64(dimensions.model_width, dimensions.intermediate_width,
                      add_overflow_message);
  const std::uint64_t block_base =
      checked_add_u64(dimensions.model_width,
                      checked_multiply_u64(coordinate.block_number, block_width,
                                           multiply_overflow_message),
                      add_overflow_message);
  return checked_add_u64(
      checked_add_u64(block_base, dimensions.model_width, add_overflow_message),
      coordinate.intermediate_index, add_overflow_message);
}

[[nodiscard]] Selection advance_entry(std::vector<LedgerEntry> &entries,
                                      const ModelDimensions &dimensions,
                                      const Coordinate &coordinate) {
  const auto position = std::ranges::lower_bound(entries, coordinate, {},
                                                 &LedgerEntry::coordinate);
  const bool present =
      position != entries.end() && position->coordinate == coordinate;
  if (present && position->neuron_reset_generation ==
                     reset_contract::maximum_neuron_reset_generation) {
    throw std::invalid_argument("reset generation is exhausted");
  }
  const std::uint32_t generation =
      present ? position->neuron_reset_generation + 1U : 1U;
  const LedgerEntry next{
      .coordinate = coordinate,
      .neuron_reset_generation = generation,
  };
  if (present) {
    *position = next;
  } else {
    entries.insert(position, next);
  }
  return {
      .coordinate = coordinate,
      .update_cohort_ordinal = cohort_ordinal(dimensions, coordinate),
      .neuron_reset_generation = generation,
  };
}

} // namespace

reset_contract::LedgerAdvance
advance_neuron_reset_ledger(const ModelDimensions &dimensions,
                            const Ledger &prior,
                            std::span<const Coordinate> coordinates) {
  validate_dimensions(dimensions);
  validate_prior(dimensions, prior);
  validate_selection(dimensions, coordinates);
  std::vector<LedgerEntry> entries = prior.entries;
  std::vector<Selection> selections;
  selections.reserve(coordinates.size());
  for (const Coordinate &coordinate : coordinates) {
    selections.push_back(advance_entry(entries, dimensions, coordinate));
  }
  return {
      .ledger =
          {
              .initialization_event_identity_sha256 =
                  prior.initialization_event_identity_sha256,
              .entries = std::move(entries),
          },
      .selections = std::move(selections),
  };
}

} // namespace kamerton::optimizer::representation
