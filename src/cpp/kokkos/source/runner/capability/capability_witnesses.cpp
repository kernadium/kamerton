#include "capability_witnesses.hpp"

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace kamerton::kokkos::runner::detail {
namespace {

using ::kamerton::configuration::json_fields::text;

// Rule: bugprone-easily-swappable-parameters
// Reason: Witness serialization independently admits width before encoding
// the observed word.
// Owner: CPP Kokkos
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
[[nodiscard]] std::string word_text(std::uint64_t word, std::uint32_t width) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  if (width != 16U && width != 32U && width != 64U) {
    throw std::logic_error("capability witness has an invalid bit width");
  }
  constexpr std::string_view digits = "0123456789abcdef";
  const std::size_t count = width / 4U;
  std::string result(count + 2U, '0');
  result[1U] = 'x';
  for (std::size_t index = 0U; index < count; ++index) {
    result.at(count + 1U - index) = digits.at((word >> (index * 4U)) & 0xfU);
  }
  return result;
}

// Retained battery_v1 identities and order, shared with the installed .NET
// evidence shape. These are witness names, never capability predicate IDs.
constexpr std::array<std::string_view, 25U> witness_names{
    "binary64_operation_store",
    "binary32_operation_store",
    "plain_multiply_add_binary64",
    "explicit_fused_multiply_add_binary64",
    "plain_square_sum_binary32",
    "explicit_fused_square_sum_binary32",
    "round_to_nearest_even_lower",
    "round_to_nearest_even_upper",
    "divide_one_third",
    "divide_minimum_subnormal_tie_to_zero",
    "divide_minimum_subnormal_tie_to_even",
    "square_root_minimum_subnormal",
    "square_root_below_one",
    "log_minimum_subnormal",
    "log_maximum_subnormal",
    "log_minimum_normal",
    "log_minimum_normal_successor",
    "log_one_half",
    "log_inverse_square_root_two",
    "log_one_predecessor",
    "log_one",
    "log_one_successor",
    "log_two",
    "log_ten_successor",
    "log_maximum_finite",
};

[[nodiscard]] JsonValue
scalar_results(const determinism::StrictScalarWitnessResults &witnesses) {
  JsonValue::Array rows;
  for (std::size_t index = 0U; index < witnesses.size(); ++index) {
    const auto &witness = witnesses[index];
    JsonObject row;
    append(row, "witness_id", text(witness_names.at(index)));
    append(row, "expected_bits",
           text(word_text(witness.expected_bits, 64U).substr(2U)));
    append(row, "observed_bits",
           text(word_text(witness.observed_bits, 64U).substr(2U)));
    append(row, "passed", {.storage = witness.passed()});
    rows.push_back({.storage = std::move(row)});
  }
  return {.storage = std::move(rows)};
}

[[nodiscard]] JsonValue
store_add_result(const engine::detail::DeviceStoreAddWitness &witness) {
  JsonObject row;
  append(row, "initial_binary32_bits",
         text(word_text(witness.initial_binary32_bits, 32U)));
  append(row, "increment_binary32_bits",
         text(word_text(witness.increment_binary32_bits, 32U)));
  append(row, "stored_binary_width",
         text(std::to_string(witness.stored_binary_width)));
  append(row, "expected_stored_bits",
         text(word_text(witness.expected_stored_bits,
                        witness.stored_binary_width)));
  append(row, "observed_stored_bits",
         text(word_text(witness.observed_stored_bits,
                        witness.stored_binary_width)));
  append(row, "passed", {.storage = witness.passed()});
  return {.storage = std::move(row)};
}

} // namespace

JsonValue capability_witness_results(
    const engine::detail::CapabilityAssessment &assessment) {
  return scalar_results(assessment.scalar_witnesses);
}

JsonValue device_store_add_witness_results(
    const engine::detail::CapabilityAssessment &assessment) {
  JsonValue::Array bf16;
  for (const auto &witness : assessment.runtime.bfloat16_store_add) {
    bf16.push_back(store_add_result(witness));
  }
  JsonObject results;
  append(results, "device_binary32_store_add",
         store_add_result(assessment.runtime.binary32_store_add));
  append(results, "device_bfloat16_store_add", {.storage = std::move(bf16)});
  return {.storage = std::move(results)};
}

} // namespace kamerton::kokkos::runner::detail
