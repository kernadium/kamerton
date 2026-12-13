#pragma once

#include "doctest/doctest.h"

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "kernel_test_support.hpp"

namespace kamerton::hip::kernel_tests {

struct SoftmaxFloatComparison final {
  float actual;
  float expected;
};

struct SoftmaxBinary64Reference final {
  float loss;
  std::vector<float> probability;
};

[[nodiscard]] inline std::uint32_t
nonnegative_float_ulp_distance(SoftmaxFloatComparison pair) {
  if (!(pair.actual >= 0.0F) || !(pair.expected >= 0.0F)) {
    throw std::runtime_error("ULP distance requires finite nonnegative floats");
  }
  const auto actual_bits = std::bit_cast<std::uint32_t>(pair.actual);
  const auto expected_bits = std::bit_cast<std::uint32_t>(pair.expected);
  return actual_bits >= expected_bits ? actual_bits - expected_bits
                                      : expected_bits - actual_bits;
}

[[nodiscard]] inline SoftmaxBinary64Reference
softmax_binary64_reference(std::span<const float> logits,
                           std::span<const std::uint32_t> class_index,
                           std::size_t columns) {
  const std::size_t rows = class_index.size();
  std::vector<float> probability(logits.size(), 0.0F);
  double loss_sum = 0.0;
  for (std::size_t row = 0U; row < rows; ++row) {
    const std::size_t base = row * columns;
    double row_max = static_cast<double>(logits[base]);
    std::size_t first_max = 0U;
    for (std::size_t col = 1U; col < columns; ++col) {
      const double value = static_cast<double>(logits[base + col]);
      if (value > row_max) {
        row_max = value;
        first_max = col;
      }
    }
    double non_max_sum = 0.0;
    for (std::size_t col = 0U; col < columns; ++col) {
      if (col != first_max) {
        non_max_sum +=
            std::exp(static_cast<double>(logits[base + col]) - row_max);
      }
    }
    const double denominator = 1.0 + non_max_sum;
    for (std::size_t col = 0U; col < columns; ++col) {
      probability[base + col] = static_cast<float>(
          std::exp(static_cast<double>(logits[base + col]) - row_max) /
          denominator);
    }
    const double selected = static_cast<double>(
        logits[base + static_cast<std::size_t>(class_index[row])]);
    loss_sum += std::log1p(non_max_sum) + (row_max - selected);
  }
  return {.loss = static_cast<float>(loss_sum / static_cast<double>(rows)),
          .probability = std::move(probability)};
}

inline void expect_softmax_matches_binary64(
    float actual_loss, std::span<const float> actual_probability,
    const SoftmaxBinary64Reference &reference, std::uint32_t max_ulps) {
  CHECK(nonnegative_float_ulp_distance(
            {.actual = actual_loss, .expected = reference.loss}) <= max_ulps);
  REQUIRE(actual_probability.size() == reference.probability.size());
  for (std::size_t index = 0U; index < reference.probability.size(); ++index) {
    CHECK(nonnegative_float_ulp_distance(
              {.actual = actual_probability[index],
               .expected = reference.probability[index]}) <= max_ulps);
  }
}

template <typename RunForward>
inline void verify_four_column_log1p_softmax(const RunForward &run_forward) {
  const std::array<float, 4U> confident_logits{12.0F, 0.0F, -1.0F, -2.0F};
  const std::array<std::uint32_t, 1U> confident_class{0U};
  const std::array<float, 4U> tied_logits{5.0F, -1.0F, 5.0F, -2.0F};
  const std::array<std::uint32_t, 1U> tied_class{2U};
  const std::array<float, 8U> batch_logits{12.0F, 0.0F,  -1.0F, -2.0F,
                                           5.0F,  -1.0F, 5.0F,  -2.0F};
  const std::array<std::uint32_t, 2U> batch_classes{0U, 2U};

  const auto confident = run_forward(
      contiguous(confident_logits, std::array<std::uint64_t, 2U>{1U, 4U}),
      contiguous(confident_class, std::array<std::uint64_t, 1U>{1U}));
  const auto tied = run_forward(
      contiguous(tied_logits, std::array<std::uint64_t, 2U>{1U, 4U}),
      contiguous(tied_class, std::array<std::uint64_t, 1U>{1U}));
  const auto batch = run_forward(
      contiguous(batch_logits, std::array<std::uint64_t, 2U>{2U, 4U}),
      contiguous(batch_classes, std::array<std::uint64_t, 1U>{2U}));

  expect_softmax_matches_binary64(
      confident.loss().values()[0U], confident.softmax_probability().values(),
      softmax_binary64_reference(confident_logits, confident_class, 4U), 2U);
  expect_softmax_matches_binary64(
      tied.loss().values()[0U], tied.softmax_probability().values(),
      softmax_binary64_reference(tied_logits, tied_class, 4U), 2U);
  CHECK(std::bit_cast<std::uint32_t>(tied.softmax_probability().values()[0U]) ==
        std::bit_cast<std::uint32_t>(tied.softmax_probability().values()[2U]));
  expect_softmax_matches_binary64(
      batch.loss().values()[0U], batch.softmax_probability().values(),
      softmax_binary64_reference(batch_logits, batch_classes, 4U), 2U);
}

} // namespace kamerton::hip::kernel_tests
