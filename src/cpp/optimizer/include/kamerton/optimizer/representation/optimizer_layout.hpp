#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <type_traits>

#include "kamerton/configuration/configuration.hpp"
#include "kamerton/configuration/parameter_shape_plan.hpp"
#include "kamerton/tensorpack/tensorpack.hpp"

namespace kamerton::optimizer::representation {

/** OPT-STATE-001 blockwise q8 block size and codebook entry count. */
inline constexpr std::uint64_t q8_block_element_count = 256U;
inline constexpr std::uint64_t q8_codebook_entry_count = 256U;

/** How a flat row-major element index maps to its OPT-AGE-001 update cohort:
 * flat: base + index; row: base + index / divisor; column: base + index %
 * divisor. */
enum class CohortIndexKind : std::uint8_t {
  flat,
  row,
  column,
};

struct CohortLayout final {
  std::uint64_t base;
  std::uint64_t divisor;
  CohortIndexKind kind;

  [[nodiscard]] std::uint64_t ordinal(std::uint64_t flat_index) const noexcept {
    if (kind == CohortIndexKind::row) {
      return base + (flat_index / divisor);
    }
    if (kind == CohortIndexKind::column) {
      return base + (flat_index % divisor);
    }
    return base + flat_index;
  }

  friend bool operator==(const CohortLayout &, const CohortLayout &) = default;
};

/** OPT-AGE-001 cohort partition formula for one GRAPH-001 parameter. */
[[nodiscard]] CohortLayout
cohort_layout(const configuration::ModelConfiguration &model,
              const configuration::ParameterShapeDescriptor &descriptor);

/** OPT-AGE-001 update cohort ordinal of one flat row-major element. */
[[nodiscard]] std::uint64_t
cohort_ordinal(const configuration::ModelConfiguration &model,
               const configuration::ParameterShapeDescriptor &descriptor,
               std::uint64_t flat_index);

/** OPT-STATE-001 tensor-local eligibility for blockwise q8 moment storage. */
[[nodiscard]] bool
q8_eligible(configuration::OptimizerVariant optimizer_variant,
            const configuration::ParameterShapeDescriptor &descriptor);

/** OPT-STATE-001 ceil(elements / 256) scale count without integer overflow. */
[[nodiscard]] std::uint64_t
q8_block_count(std::uint64_t element_count) noexcept;

/** OPT-STATE-001 q8 block count for one validated tensor shape. */
[[nodiscard]] std::uint64_t
q8_block_count(const configuration::TensorShape &shape);

/** O(1) model-derived TensorPack resource upper bound for optimizer state. */
[[nodiscard]] tensorpack::ResourceBudget optimizer_state_resource_budget(
    const configuration::ModelConfiguration &model,
    const configuration::OptimizerConfiguration &optimizer);

/** Diagnostic messages for generation and entry-count alignment checks. */
struct ParameterAlignmentMessages final {
  std::string_view generation_mismatch;
  std::string_view count_mismatch;
};

namespace detail {

template <typename ErrorType, typename Code>
[[noreturn]] void throw_alignment_error(Code code, std::string_view message) {
  if constexpr (std::is_constructible_v<ErrorType, Code, std::string_view>) {
    throw ErrorType(code, message);
  } else {
    throw ErrorType(code, std::string(message));
  }
}

} // namespace detail

/** Verify that a generation-bound parameter-indexed sequence matches a
 * parameter registry in generation and length, then visit each aligned slot. */
template <typename ErrorType, auto GenerationCode, auto InventoryCode,
          typename ParameterRegistry, typename GenerationIdentity,
          typename Entries, typename ValidateSlot>
void for_each_aligned_parameter_slot(
    const ParameterRegistry &parameter_registry,
    const GenerationIdentity &source_generation, const Entries &entries,
    const ParameterAlignmentMessages &messages,
    const ValidateSlot &validate_slot) {
  if (source_generation != parameter_registry.generation_identity()) {
    detail::throw_alignment_error<ErrorType>(GenerationCode,
                                             messages.generation_mismatch);
  }
  if (entries.size() != parameter_registry.entries().size()) {
    detail::throw_alignment_error<ErrorType>(InventoryCode,
                                             messages.count_mismatch);
  }
  for (std::size_t index = 0U; index < parameter_registry.entries().size();
       ++index) {
    validate_slot(parameter_registry.entries()[index], entries[index]);
  }
}

} // namespace kamerton::optimizer::representation
