#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

#include "../../../source/optimizer/optimizer_internal.hpp"
#include "doctest/doctest.h"
#include "hip_optimizer_test_support.hpp"

namespace kamerton::hip::backend::optimizer_program_test_support {

namespace optimizer = kamerton::hip::optimizer;

namespace port = optimizer::device_port;

namespace device_support = optimizer_test_support;

using Program = port::ProgramIdentity;

[[nodiscard]] inline port::ProgramScalars product_scalars(float beta_one,
                                                          float beta_two) {
  return {.learning_rate = 0.0F,
          .beta_one = beta_one,
          .beta_two = beta_two,
          .optimizer_epsilon = 0.0F,
          .weight_decay = 0.0F,
          .decays = false,
          .cohort_layout = {
              .base = 0U, .divisor = 1U, .kind = port::CohortIndexKind::flat}};
}

struct ProductOutcome final {
  port::DeviceView first;
  port::DeviceView second;
};

[[nodiscard]] inline ProductOutcome advance(const port::DeviceView &first,
                                            const port::DeviceView &second,
                                            const port::DeviceView &frozen,
                                            float beta_one, float beta_two) {
  const auto cohorts = first.shape().element_count;
  auto receipt = device_support::run(
      Program::advance_cohort_products, {first, second, frozen},
      product_scalars(beta_one, beta_two),
      {device_support::binary32(cohorts), device_support::binary32(cohorts)});
  REQUIRE(receipt.status == 0U);
  return {.first = receipt.outputs[0U], .second = receipt.outputs[1U]};
}

struct Binary32Row final {
  std::string_view case_id;
  bool decays;
  std::array<std::uint32_t, 4U> parameter;
};

/** One hybrid program over one tensor. */
struct HybridCase final {
  std::vector<float> parameter;
  std::vector<float> gradient;
  std::vector<std::uint8_t> first_code;
  std::vector<float> first_scale;
  std::vector<std::uint8_t> second_code;
  std::vector<float> second_scale;
  std::vector<float> next_first_product;
  std::vector<float> next_second_product;
  std::vector<std::uint8_t> frozen;
  port::ProgramScalars scalars;
};

struct HybridOutcome final {
  std::vector<float> parameter;
  std::vector<std::uint8_t> first_code;
  std::vector<float> first_scale;
  std::vector<std::uint8_t> second_code;
  std::vector<float> second_scale;
};

[[nodiscard]] inline HybridOutcome run_hybrid(const HybridCase &hybrid) {
  const auto elements = hybrid.parameter.size();
  const auto blocks = hybrid.first_scale.size();
  auto receipt = device_support::run(
      Program::update_hybrid_q8_parameter,
      {device_support::upload(hybrid.parameter),
       device_support::upload(hybrid.gradient),
       device_support::upload(hybrid.first_code),
       device_support::upload(hybrid.first_scale),
       device_support::upload(hybrid.second_code),
       device_support::upload(hybrid.second_scale),
       device_support::upload(hybrid.next_first_product),
       device_support::upload(hybrid.next_second_product),
       device_support::upload(hybrid.frozen),
       device_support::upload(optimizer::detail::q8_codebook(
           optimizer::OptimizerMomentKind::first)),
       device_support::upload(optimizer::detail::q8_codebook(
           optimizer::OptimizerMomentKind::second))},
      hybrid.scalars,
      {device_support::binary32(elements), device_support::unsigned8(elements),
       device_support::binary32(blocks), device_support::unsigned8(elements),
       device_support::binary32(blocks)});
  REQUIRE(receipt.status == 0U);
  return {.parameter = device_support::download<float>(receipt.outputs[0U]),
          .first_code =
              device_support::download<std::uint8_t>(receipt.outputs[1U]),
          .first_scale = device_support::download<float>(receipt.outputs[2U]),
          .second_code =
              device_support::download<std::uint8_t>(receipt.outputs[3U]),
          .second_scale = device_support::download<float>(receipt.outputs[4U])};
}

/** beta_one = beta_two = 0 makes the new logical moments exactly g and
 * R32(g*g), so the program encodes chosen values from fresh state. */
[[nodiscard]] inline HybridCase codec_case(std::vector<float> gradient) {
  const auto elements = gradient.size();
  const auto blocks = (elements + 255U) / 256U;
  return {.parameter = std::vector<float>(elements, 1.0F),
          .gradient = std::move(gradient),
          .first_code = std::vector<std::uint8_t>(elements, 127U),
          .first_scale = std::vector<float>(blocks, 0.0F),
          .second_code = std::vector<std::uint8_t>(elements, 0U),
          .second_scale = std::vector<float>(blocks, 0.0F),
          .next_first_product = {0.0F},
          .next_second_product = {0.0F},
          .frozen = {0U},
          .scalars = {.learning_rate = 0.5F,
                      .beta_one = 0.0F,
                      .beta_two = 0.0F,
                      .optimizer_epsilon = 1.0F,
                      .weight_decay = 0.0F,
                      .decays = false,
                      .cohort_layout = {.base = 0U,
                                        .divisor = elements,
                                        .kind = port::CohortIndexKind::row}}};
}

template <typename Element>
[[nodiscard]] std::vector<Element> pick(std::span<const Element> values,
                                        std::span<const std::size_t> indices) {
  std::vector<Element> picked;
  for (const std::size_t index : indices) {
    picked.push_back(values[index]);
  }
  return picked;
}

struct TieRow final {
  std::string_view case_id;
  std::uint32_t gradient;
  std::array<std::uint8_t, 2U> first_code;
  std::array<std::uint8_t, 2U> second_code;
  std::uint32_t parameter;
};

/** Codes, parameters (and the caller's scales) of every element from
 * `start` keep their retained bytes. */
inline void require_retained(const HybridOutcome &outcome,
                             const HybridCase &hybrid, std::size_t start) {
  CHECK(std::ranges::equal(std::span(outcome.first_code).subspan(start),
                           std::span(hybrid.first_code).subspan(start)));
  CHECK(std::ranges::equal(std::span(outcome.second_code).subspan(start),
                           std::span(hybrid.second_code).subspan(start)));
  CHECK(device_support::words(std::span(outcome.parameter).subspan(start)) ==
        device_support::words(std::span(hybrid.parameter).subspan(start)));
}

inline void require_binary32_moment_update(
    std::span<const float> parameter, std::span<const float> gradient,
    std::span<const float> first, std::span<const float> second,
    std::span<const float> next_first, std::span<const float> next_second,
    std::span<const std::uint8_t> frozen, const port::ProgramScalars &scalars,
    std::span<const std::uint32_t> expected_parameter,
    std::span<const std::uint32_t> expected_first,
    std::span<const std::uint32_t> expected_second) {
  const auto count = parameter.size();
  auto receipt = device_support::run(
      Program::update_binary32_moment_parameter,
      {device_support::upload(parameter), device_support::upload(gradient),
       device_support::upload(first), device_support::upload(second),
       device_support::upload(next_first), device_support::upload(next_second),
       device_support::upload(frozen)},
      scalars,
      {device_support::binary32(count), device_support::binary32(count),
       device_support::binary32(count)});
  REQUIRE(receipt.status == 0U);
  device_support::require_words(
      device_support::download<float>(receipt.outputs[0U]), expected_parameter,
      "parameter");
  device_support::require_words(
      device_support::download<float>(receipt.outputs[1U]), expected_first,
      "first_moment");
  device_support::require_words(
      device_support::download<float>(receipt.outputs[2U]), expected_second,
      "second_moment");
}

} // namespace kamerton::hip::backend::optimizer_program_test_support
