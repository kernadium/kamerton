#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <array>
#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "../../../test/test_assertion_support.hpp"
#include "kamerton/configuration/parameter_shape_plan.hpp"
#include "kamerton/configuration/tensor_shape.hpp"

namespace configuration = kamerton::configuration;
namespace test_support = kamerton::test;

static_assert(
    std::forward_iterator<configuration::ParameterShapePlan::ConstIterator>);
static_assert(std::ranges::forward_range<configuration::ParameterShapePlan>);
static_assert(std::is_standard_layout_v<configuration::ParameterShapePlan>);
static_assert(sizeof(configuration::ParameterShapePlan) ==
              sizeof(configuration::ModelConfiguration));

namespace {

struct ExpectedDescriptor final {
  std::string_view name;
  std::vector<std::uint64_t> dimensions;
  configuration::ParameterKind kind;
  configuration::GraphParameterRole graph_role;
  std::optional<std::uint32_t> block_ordinal;
};

using test_support::execute_data_driven_case;
using test_support::expect;

[[nodiscard]] configuration::ModelConfiguration
small_configuration(bool output_bias) {
  return configuration::ModelConfiguration(2, 3, 4, 2, 5, output_bias, 1.0e-6);
}

[[nodiscard]] std::vector<ExpectedDescriptor> expected_small_inventory() {
  using enum configuration::GraphParameterRole;
  using enum configuration::ParameterKind;
  return {
      {"input_projection.weight",
       {3U, 2U},
       matrix_weight,
       input_projection_weight,
       std::nullopt},
      {"blocks.00000000.normalization_scale",
       {3U},
       normalization_scale,
       block_normalization_scale,
       0U},
      {"blocks.00000000.up_projection.weight",
       {4U, 3U},
       matrix_weight,
       block_up_projection_weight,
       0U},
      {"blocks.00000000.gate_projection.weight",
       {4U, 3U},
       matrix_weight,
       block_gate_projection_weight,
       0U},
      {"blocks.00000000.down_projection.weight",
       {3U, 4U},
       matrix_weight,
       block_down_projection_weight,
       0U},
      {"blocks.00000001.normalization_scale",
       {3U},
       normalization_scale,
       block_normalization_scale,
       1U},
      {"blocks.00000001.up_projection.weight",
       {4U, 3U},
       matrix_weight,
       block_up_projection_weight,
       1U},
      {"blocks.00000001.gate_projection.weight",
       {4U, 3U},
       matrix_weight,
       block_gate_projection_weight,
       1U},
      {"blocks.00000001.down_projection.weight",
       {3U, 4U},
       matrix_weight,
       block_down_projection_weight,
       1U},
      {"final_normalization.normalization_scale",
       {3U},
       normalization_scale,
       final_normalization_scale,
       std::nullopt},
      {"output_projection.weight",
       {5U, 3U},
       matrix_weight,
       output_projection_weight,
       std::nullopt},
      {"output_projection.bias",
       {5U},
       bias,
       output_projection_bias,
       std::nullopt},
  };
}

void expect_descriptor(const configuration::ParameterShapeDescriptor &observed,
                       const ExpectedDescriptor &expected) {
  expect(observed.name().canonical_name() == expected.name,
         "parameter name mismatch");
  expect(observed.kind() == expected.kind, "parameter kind mismatch");
  expect(observed.graph_role() == expected.graph_role,
         "parameter graph role mismatch");
  expect(observed.block_ordinal() == expected.block_ordinal,
         "parameter block ordinal mismatch");
  const auto observed_dimensions = observed.shape().dimensions();
  expect(observed_dimensions.size() == expected.dimensions.size(),
         "parameter shape rank mismatch");
  for (std::size_t axis = 0U; axis < observed_dimensions.size(); ++axis) {
    expect(observed_dimensions[axis] == expected.dimensions[axis],
           "parameter shape dimension mismatch");
  }
}

TEST_CASE("Should match graph inventory when parameter shapes are planned") {
  // Given: a validated two-block model with the conditional output bias
  const configuration::ModelConfiguration model = small_configuration(true);
  const std::vector<ExpectedDescriptor> expected = expected_small_inventory();
  // When: the configuration concern derives indexed and iterated descriptors
  const configuration::ParameterShapePlan plan =
      configuration::plan_parameter_shapes(model);
  std::uint64_t iterated_count = 0U;
  // Then: both routes reproduce every exact GRAPH-001 descriptor in order
  expect(plan.size() == expected.size(), "parameter plan length mismatch");
  for (const configuration::ParameterShapeDescriptor &descriptor : plan) {
    execute_data_driven_case(expected[iterated_count].name, [&] {
      expect_descriptor(descriptor, expected[iterated_count]);
      expect(plan[iterated_count] == descriptor,
             "indexed descriptor differs from iteration");
      expect(plan[iterated_count] == plan[iterated_count],
             "repeated indexed descriptor is unstable");
    });
    ++iterated_count;
  }
  expect(iterated_count == plan.size(), "parameter iteration terminated early");
}

TEST_CASE("Should omit only head bias when output bias is disabled") {
  // Given: otherwise identical validated models with opposite bias routes
  const configuration::ParameterShapePlan with_bias =
      configuration::plan_parameter_shapes(small_configuration(true));
  const configuration::ParameterShapePlan without_bias =
      configuration::plan_parameter_shapes(small_configuration(false));
  // When: their complete GRAPH-001 inventories are compared
  // Then: only the final conditional bias descriptor is absent
  expect(with_bias.size() == without_bias.size() + 1U,
         "bias route did not change the plan by exactly one descriptor");
  for (std::uint64_t logical_index = 0U; logical_index < without_bias.size();
       ++logical_index) {
    expect(with_bias[logical_index] == without_bias[logical_index],
           "bias route changed an unconditional descriptor");
  }
  expect(with_bias[with_bias.size() - 1U].graph_role() ==
             configuration::GraphParameterRole::output_projection_bias,
         "conditional output bias is not the final descriptor");
}

TEST_CASE("Should keep constant memory when block count is maximum") {
  // Given: the protected maximum block count and unit parameter dimensions
  const configuration::ModelConfiguration model(1, 1, 1, 100'000'000, 1, false,
                                                1.0e-6);
  // When: the plan is constructed and sparse maximum-range indices are read
  const configuration::ParameterShapePlan plan =
      configuration::plan_parameter_shapes(model);
  const configuration::ParameterShapeDescriptor last_block = plan[400'000'000U];
  const configuration::ParameterShapeDescriptor final = plan[plan.size() - 1U];
  // Then: no eager inventory exists and exact eight-digit order remains stable
  expect(plan.size() == 400'000'003U, "maximum-depth parameter count mismatch");
  expect(last_block.name().canonical_name() ==
             "blocks.99999999.down_projection.weight",
         "maximum block name mismatch");
  expect(final.name().canonical_name() == "output_projection.weight",
         "maximum-depth final descriptor mismatch");
}

TEST_CASE(
    "Should reject malformed or non ascii name when parameter name is built") {
  // Given: malformed fixed/block names and a byte outside canonical ASCII
  std::string non_ascii = "input_projection.we";
  non_ascii.push_back(static_cast<char>(0xc3U));
  non_ascii.push_back(static_cast<char>(0xafU));
  non_ascii += "ght";
  const std::vector<std::pair<std::string_view, std::string>> cases{
      {"empty", ""},
      {"unknown-fixed", "input_projection.bias"},
      {"short-ordinal", "blocks.0000000.up_projection.weight"},
      {"non-digit-ordinal", "blocks.0000000x.up_projection.weight"},
      {"unknown-suffix", "blocks.00000000.up_projection.bias"},
      {"non-ascii", std::move(non_ascii)},
  };
  // When: each candidate crosses the strong-name boundary
  // Then: every value outside the exact GRAPH-001 grammar receives refusal
  for (const auto &[case_id, canonical_name] : cases) {
    execute_data_driven_case(case_id, [&] {
      test_support::expect_throws<configuration::ConfigurationError>(
          [&] {
            static_cast<void>(configuration::ParameterName(canonical_name));
          },
          "malformed parameter name was admitted");
    });
  }
}

TEST_CASE("Should reject unknown values when parameter enums are used") {
  // Given: values outside both closed GRAPH-001 enum registries
  const auto invalid_kind = static_cast<configuration::ParameterKind>(0xffU);
  const auto invalid_role =
      static_cast<configuration::GraphParameterRole>(0xffU);
  // When: callers request their canonical identifiers
  // Then: both unknown values receive typed refusal
  test_support::expect_throws<configuration::ConfigurationError>(
      [&] { static_cast<void>(configuration::identifier(invalid_kind)); },
      "unknown parameter kind was admitted");
  test_support::expect_throws<configuration::ConfigurationError>(
      [&] { static_cast<void>(configuration::identifier(invalid_role)); },
      "unknown graph parameter role was admitted");
}

TEST_CASE("Should refuse access when default iterator is unbound") {
  // Given: the standard-required default forward-iterator state
  configuration::ParameterShapePlan::ConstIterator iterator;
  // When: a caller tries to read or advance that unbound sentinel state
  // Then: both operations fail safely through the typed configuration boundary
  test_support::expect_throws<configuration::ConfigurationError>(
      [&] { static_cast<void>(*iterator); },
      "unbound iterator dereference was admitted");
  test_support::expect_throws<configuration::ConfigurationError>(
      [&] { ++iterator; }, "unbound iterator advance was admitted");
}

TEST_CASE(
    "Should reject mutation when descriptor relationship is inconsistent") {
  using configuration::GraphParameterRole;
  using configuration::ParameterKind;
  const configuration::TensorShape matrix_shape(
      std::array<std::uint64_t, 2U>{3U, 2U});
  const configuration::TensorShape vector_shape(
      std::array<std::uint64_t, 1U>{3U});
  // Given: adjacent mutations of every descriptor relationship field
  const std::vector<std::pair<std::string_view, std::function<void()>>> cases{
      {"name",
       [&] {
         configuration::ParameterShapeDescriptor(
             configuration::ParameterName("output_projection.weight"),
             matrix_shape, ParameterKind::matrix_weight,
             GraphParameterRole::input_projection_weight, std::nullopt);
       }},
      {"shape",
       [&] {
         configuration::ParameterShapeDescriptor(
             configuration::ParameterName("input_projection.weight"),
             vector_shape, ParameterKind::matrix_weight,
             GraphParameterRole::input_projection_weight, std::nullopt);
       }},
      {"kind",
       [&] {
         configuration::ParameterShapeDescriptor(
             configuration::ParameterName("input_projection.weight"),
             matrix_shape, ParameterKind::normalization_scale,
             GraphParameterRole::input_projection_weight, std::nullopt);
       }},
      {"graph-role",
       [&] {
         configuration::ParameterShapeDescriptor(
             configuration::ParameterName("input_projection.weight"),
             matrix_shape, ParameterKind::matrix_weight,
             GraphParameterRole::output_projection_weight, std::nullopt);
       }},
      {"block-ordinal",
       [&] {
         configuration::ParameterShapeDescriptor(
             configuration::ParameterName(
                 "blocks.00000000.up_projection.weight"),
             matrix_shape, ParameterKind::matrix_weight,
             GraphParameterRole::block_up_projection_weight, 1U);
       }},
  };
  // When: each mutation reaches the descriptor constructor
  // Then: every malformed five-field record receives typed refusal
  for (const auto &[case_id, operation] : cases) {
    execute_data_driven_case(case_id, [&] {
      test_support::expect_throws<configuration::ConfigurationError>(
          operation, "inconsistent descriptor was admitted");
    });
  }
}

TEST_CASE("Should reject invalid dimensions when tensor shape is constructed") {
  // Given: zero, excessive-rank, overflowing, and out-of-range shape requests
  const std::array<std::uint64_t, 1U> zero{0U};
  const std::array<std::uint64_t, 9U> excessive_rank{1U, 1U, 1U, 1U, 1U,
                                                     1U, 1U, 1U, 1U};
  const std::array<std::uint64_t, 2U> overflow{
      std::numeric_limits<std::uint64_t>::max(), 2U};
  const configuration::TensorShape scalar(std::array<std::uint64_t, 0U>{});
  // When: each invalid value crosses the shape boundary
  // Then: checked arithmetic refuses it and scalar semantics remain exact
  test_support::expect_throws<std::invalid_argument, std::overflow_error,
                              std::out_of_range>(
      [&] { static_cast<void>(configuration::TensorShape(zero)); },
      "zero dimension was admitted");
  test_support::expect_throws<std::invalid_argument, std::overflow_error,
                              std::out_of_range>(
      [&] { static_cast<void>(configuration::TensorShape(excessive_rank)); },
      "rank-nine shape was admitted");
  test_support::expect_throws<std::invalid_argument, std::overflow_error,
                              std::out_of_range>(
      [&] { static_cast<void>(configuration::TensorShape(overflow)); },
      "overflowing shape was admitted");
  test_support::expect_throws<std::invalid_argument, std::overflow_error,
                              std::out_of_range>(
      [&] { static_cast<void>(scalar.dimension(0U)); },
      "scalar axis access was admitted");
  expect(scalar.rank() == 0U && scalar.checked_element_count() == 1U,
         "rank-zero scalar semantics mismatch");
}

TEST_CASE("Should refuse out of range access when plan is indexed") {
  // Given: one complete validated parameter plan and its end iterator
  const configuration::ParameterShapePlan plan =
      configuration::plan_parameter_shapes(small_configuration(false));
  auto end = plan.end();
  // When: callers request the first absent index or advance beyond the end
  // Then: both invalid accesses receive typed refusal
  test_support::expect_throws<configuration::ConfigurationError>(
      [&] { static_cast<void>(plan[plan.size()]); },
      "first absent parameter index was admitted");
  test_support::expect_throws<configuration::ConfigurationError>(
      [&] { ++end; }, "parameter end iterator was advanced");
}

} // namespace
