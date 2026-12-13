#include "doctest/doctest.h"

#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "kamerton/configuration/configuration.hpp"
#include "kamerton/configuration/optimizer_state_compatibility.hpp"
#include "kamerton/configuration/parameter_shape_plan.hpp"
#include "kamerton/optimizer/representation/neuron_reset_artifact.hpp"
#include "kamerton/optimizer/representation/optimizer_layout.hpp"
#include "kamerton/tensorpack/serialization.hpp"
#include "kamerton/tensorpack/tensorpack.hpp"
#include "optimizer_test_support.hpp"

namespace {

namespace config = kamerton::configuration;
namespace repr = kamerton::optimizer::representation;
using kamerton::optimizer::test_support::expect_artifact_error;

struct ExpectedCohort final {
  std::string name;
  repr::CohortLayout layout;
  std::uint64_t first_ordinal;
  std::uint64_t last_ordinal;
};

[[nodiscard]] std::vector<ExpectedCohort> two_block_expectations() {
  std::vector<ExpectedCohort> rows{
      {
          .name = "input_projection.weight",
          .layout =
              {
                  .base = 0U,
                  .divisor = 3U,
                  .kind = repr::CohortIndexKind::row,
              },
          .first_ordinal = 0U,
          .last_ordinal = 3U,
      },
  };
  for (std::uint64_t block = 0U; block < 2U; ++block) {
    const std::string prefix = "blocks.0000000" + std::to_string(block) + ".";
    const std::uint64_t norm_base = 4U + (block * 9U);
    const std::uint64_t mid_base = norm_base + 4U;
    rows.push_back({
        .name = prefix + "normalization_scale",
        .layout =
            {
                .base = norm_base,
                .divisor = 1U,
                .kind = repr::CohortIndexKind::flat,
            },
        .first_ordinal = norm_base,
        .last_ordinal = norm_base + 3U,
    });
    rows.push_back({
        .name = prefix + "up_projection.weight",
        .layout =
            {
                .base = mid_base,
                .divisor = 4U,
                .kind = repr::CohortIndexKind::row,
            },
        .first_ordinal = mid_base,
        .last_ordinal = mid_base + 4U,
    });
    rows.push_back({
        .name = prefix + "gate_projection.weight",
        .layout =
            {
                .base = mid_base,
                .divisor = 4U,
                .kind = repr::CohortIndexKind::row,
            },
        .first_ordinal = mid_base,
        .last_ordinal = mid_base + 4U,
    });
    rows.push_back({
        .name = prefix + "down_projection.weight",
        .layout =
            {
                .base = mid_base,
                .divisor = 5U,
                .kind = repr::CohortIndexKind::column,
            },
        .first_ordinal = mid_base,
        .last_ordinal = mid_base + 4U,
    });
  }
  rows.push_back({
      .name = "final_normalization.normalization_scale",
      .layout =
          {
              .base = 22U,
              .divisor = 1U,
              .kind = repr::CohortIndexKind::flat,
          },
      .first_ordinal = 22U,
      .last_ordinal = 25U,
  });
  rows.push_back({
      .name = "output_projection.weight",
      .layout =
          {
              .base = 26U,
              .divisor = 4U,
              .kind = repr::CohortIndexKind::row,
          },
      .first_ordinal = 26U,
      .last_ordinal = 27U,
  });
  rows.push_back({
      .name = "output_projection.bias",
      .layout =
          {
              .base = 26U,
              .divisor = 1U,
              .kind = repr::CohortIndexKind::flat,
          },
      .first_ordinal = 26U,
      .last_ordinal = 27U,
  });
  return rows;
}

TEST_CASE("Should partition GRAPH-001 roles into OPT-AGE-001 cohorts when a "
          "multi-block model is mapped") {
  // Given: a two-block model with distinct widths and an output bias.
  const config::ModelConfiguration model(3, 4, 5, 2, 2, true, 1e-6);
  const auto plan = config::plan_parameter_shapes(model);
  // Cohort spans: input[0..3], b0_norm[4..7], b0_mid[8..12], b1_norm[13..16],
  // b1_mid[17..21], final_norm[22..25], output[26..27] -> 28 total cohorts.
  REQUIRE(config::update_cohort_count(model) == 28U);
  const auto expectations = two_block_expectations();
  REQUIRE(plan.size() == expectations.size());

  // When: each planned parameter descriptor is mapped to its cohort layout and
  // boundary ordinals, and a block-role descriptor without block_ordinal is
  // constructed.
  for (std::size_t index = 0U; index < expectations.size(); ++index) {
    const auto descriptor = plan.at(index);
    const auto &expected = expectations[index];
    CAPTURE(expected.name);
    const auto layout = repr::cohort_layout(model, descriptor);
    const auto last = descriptor.shape().checked_element_count() - 1U;
    const auto first_ord = repr::cohort_ordinal(model, descriptor, 0U);
    const auto last_ord = repr::cohort_ordinal(model, descriptor, last);

    // Then: every descriptor matches its closed layout and boundary ordinals.
    CHECK(descriptor.name().canonical_name() == expected.name);
    CHECK(layout == expected.layout);
    CHECK(first_ord == expected.first_ordinal);
    CHECK(last_ord == expected.last_ordinal);
  }

  bool block_refused = false;
  try {
    static_cast<void>(config::ParameterShapeDescriptor(
        config::ParameterName("blocks.00000000.normalization_scale"),
        config::TensorShape(std::array<std::uint64_t, 1U>{4U}),
        config::ParameterKind::normalization_scale,
        config::GraphParameterRole::block_normalization_scale, std::nullopt));
  } catch (const config::ConfigurationError &error) {
    block_refused = true;
    CHECK(std::string_view(error.what()) ==
          "block parameter descriptor must carry a block ordinal");
  }
  CHECK(block_refused);
}

TEST_CASE("Should enforce OPT-STATE-001 q8 eligibility and block counts when "
          "boundaries and non-matrix roles are evaluated") {
  // Given: boundary counts around 4096 and non-matrix parameter roles.
  constexpr auto hybrid = config::OptimizerVariant::hybrid_blockwise_adamw8bit;
  constexpr auto adamw32 = config::OptimizerVariant::adamw32;
  const config::ParameterShapeDescriptor scale(
      config::ParameterName("final_normalization.normalization_scale"),
      config::TensorShape(std::array<std::uint64_t, 1U>{4096U}),
      config::ParameterKind::normalization_scale,
      config::GraphParameterRole::final_normalization_scale, std::nullopt);
  const config::ParameterShapeDescriptor bias(
      config::ParameterName("output_projection.bias"),
      config::TensorShape(std::array<std::uint64_t, 1U>{4096U}),
      config::ParameterKind::bias,
      config::GraphParameterRole::output_projection_bias, std::nullopt);

  // When: q8 eligibility and block counts are evaluated across thresholds.
  const bool scale_eligible = repr::q8_eligible(hybrid, scale);
  const bool bias_eligible = repr::q8_eligible(hybrid, bias);
  constexpr auto max_u64 = std::numeric_limits<std::uint64_t>::max();

  // Then: only >=4096 hybrid matrix weights qualify and block counts never
  // wrap.
  for (const std::uint64_t elements : {4095U, 4096U, 4097U}) {
    const config::ParameterShapeDescriptor weight(
        config::ParameterName("output_projection.weight"),
        config::TensorShape(std::array<std::uint64_t, 2U>{1U, elements}),
        config::ParameterKind::matrix_weight,
        config::GraphParameterRole::output_projection_weight, std::nullopt);
    CHECK(repr::q8_eligible(hybrid, weight) == (elements >= 4096U));
    CHECK_FALSE(repr::q8_eligible(adamw32, weight));
  }
  CHECK_FALSE(scale_eligible);
  CHECK_FALSE(bias_eligible);
  CHECK(repr::q8_block_count(0U) == 0U);
  CHECK(repr::q8_block_count(1U) == 1U);
  CHECK(repr::q8_block_count(255U) == 1U);
  CHECK(repr::q8_block_count(256U) == 1U);
  CHECK(repr::q8_block_count(257U) == 2U);
  CHECK(repr::q8_block_count(config::TensorShape(
            std::array<std::uint64_t, 2U>{64U, 64U})) == 16U);
  CHECK(repr::q8_block_count(max_u64) == (max_u64 / 256U) + 1U);
}

TEST_CASE("Should compute O(1) optimizer-state budgets and refuse byte "
          "overflow when model dimensions are bounded") {
  // Given: valid adamw32 and hybrid configurations beside a uint64-overflowing
  // model whose single parameter image fits in uint64_t.
  const config::OptimizerConfiguration adamw32(
      config::OptimizerVariant::adamw32, 1e-3, 0.9, 0.999, 1e-8, 0.01);
  const config::OptimizerConfiguration hybrid(
      config::OptimizerVariant::hybrid_blockwise_adamw8bit, 1e-3, 0.9, 0.999,
      1e-8, 0.01);
  const config::ModelConfiguration valid_model(64, 64, 128, 1, 16, true, 1e-6);
  const config::ModelConfiguration deep_model(4, 4, 4, 100000, 4, true, 1e-6);
  const config::ModelConfiguration huge_payload(4, 1000000, 1000000, 1000000, 4,
                                                false, 1e-6);

  // When: O(1) state resource budgets are derived for valid and overflowing
  // optimizer variants.
  const auto fp32_budget =
      repr::optimizer_state_resource_budget(valid_model, adamw32);
  const auto hybrid_budget =
      repr::optimizer_state_resource_budget(valid_model, hybrid);
  const auto deep_budget =
      repr::optimizer_state_resource_budget(deep_model, adamw32);
  const auto huge_hybrid_budget =
      repr::optimizer_state_resource_budget(huge_payload, hybrid);

  // Then: exact tensor counts are produced in O(1) and AdamW32's 24e18-byte
  // dual-moment total refuses with ArtifactErrorCode::extent_unrepresentable.
  CHECK(fp32_budget.maximum_tensor_count == 19U);
  CHECK(hybrid_budget.maximum_tensor_count == 27U);
  CHECK(hybrid_budget.maximum_total_payload_bytes <
        fp32_budget.maximum_total_payload_bytes);
  CHECK(deep_budget.maximum_tensor_count == 800011U);
  CHECK(huge_hybrid_budget.maximum_tensor_count == 14000013U);
  expect_artifact_error(
      [&] {
        static_cast<void>(
            repr::optimizer_state_resource_budget(huge_payload, adamw32));
      },
      repr::ArtifactErrorCode::extent_unrepresentable,
      "TensorPack size arithmetic overflow");
}

TEST_CASE("Should validate freeze cohorts and activation-cache budgets when "
          "valid and overflowing inputs are supplied") {
  // Given: strictly increasing, unsorted, and duplicate cohort lists plus a
  // small model/workload and an overflowing record-count bound.
  using Freeze =
      config::BasicFreezeSelection<repr::ArtifactError,
                                   repr::ArtifactErrorCode::invalid_artifact>;
  const config::ModelConfiguration model(4, 8, 12, 2, 4, true, 1e-6);
  const config::WorkloadConfiguration workload(
      3, config::LossIdentity::mean_squared_error);
  const config::ActivationCachePlanBounds overflow_bounds{
      .record_count = static_cast<std::uint64_t>(
                          std::numeric_limits<std::uint32_t>::max()) +
                      1U,
      .maximum_elements = 16U,
      .maximum_name_bytes = 64U,
  };

  // When: freeze selections and activation-cache budgets are derived.
  const Freeze valid_freeze({0U, 2U, 5U});
  const auto hip_bounds =
      config::activation_cache_plan_bounds(model, workload, 7U);
  const auto kokkos_bounds =
      config::activation_cache_plan_bounds(model, workload, 8U);
  const auto hip_budget =
      kamerton::tensorpack::activation_cache_resource_budget<
          repr::ArtifactError, repr::ArtifactErrorCode::extent_unrepresentable>(
          hip_bounds, "native cache record count exceeds TensorPack width",
          kamerton::tensorpack::serialization::checked_add,
          kamerton::tensorpack::serialization::checked_multiply);

  // Then: valid values are preserved and unsorted, duplicate, or overflowing
  // inputs refuse with the exact typed code and literal message.
  CHECK(valid_freeze.update_cohort_ordinals().size() == 3U);
  CHECK(hip_bounds.record_count == 32U);
  CHECK(kokkos_bounds.record_count == 34U);
  CHECK(hip_budget.maximum_tensor_count == 32U);
  expect_artifact_error([] { static_cast<void>(Freeze({2U, 1U})); },
                        repr::ArtifactErrorCode::invalid_artifact,
                        "freeze cohorts must be strictly increasing");
  expect_artifact_error([] { static_cast<void>(Freeze({1U, 1U})); },
                        repr::ArtifactErrorCode::invalid_artifact,
                        "freeze cohorts must be strictly increasing");
  expect_artifact_error(
      [&] {
        static_cast<void>(
            kamerton::tensorpack::activation_cache_resource_budget<
                repr::ArtifactError,
                repr::ArtifactErrorCode::extent_unrepresentable>(
                overflow_bounds,
                "native cache record count exceeds TensorPack width",
                kamerton::tensorpack::serialization::checked_add,
                kamerton::tensorpack::serialization::checked_multiply));
      },
      repr::ArtifactErrorCode::extent_unrepresentable,
      "native cache record count exceeds TensorPack width");
}

TEST_CASE(
    "Should validate parameter registry inventory and preserve custom "
    "refusal messages when require_parameter_registry_inventory executes") {
  // Given: a planned parameter registry beside truncated and mismatched copies
  // plus custom RegistryInventoryMessages.
  struct FakeEntry final {
    config::ParameterShapeDescriptor value;
    [[nodiscard]] const config::ParameterShapeDescriptor &
    descriptor() const noexcept {
      return value;
    }
  };
  struct FakeRegistry final {
    std::vector<FakeEntry> items;
    [[nodiscard]] std::span<const FakeEntry> entries() const noexcept {
      return items;
    }
  };
  const config::ModelConfiguration model(4, 8, 12, 1, 4, false, 1e-6);
  const auto plan = config::plan_parameter_shapes(model);
  FakeRegistry valid_registry;
  for (const auto descriptor : plan) {
    valid_registry.items.push_back({.value = descriptor});
  }
  FakeRegistry short_registry = valid_registry;
  short_registry.items.pop_back();
  FakeRegistry wrong_order_registry = valid_registry;
  std::swap(wrong_order_registry.items.front(),
            wrong_order_registry.items.back());
  constexpr config::RegistryInventoryMessages custom_messages{
      .count_mismatch = "custom count mismatch",
      .descriptor_mismatch = "custom descriptor mismatch",
  };

  // When: matching inventory is validated.
  config::require_parameter_registry_inventory<
      FakeRegistry, repr::ArtifactError,
      repr::ArtifactErrorCode::invalid_artifact>(plan, valid_registry,
                                                 custom_messages);

  // Then: valid entries match plan size while count and descriptor defects
  // raise the exact custom refusal messages.
  CHECK(valid_registry.entries().size() == plan.size());
  expect_artifact_error(
      [&] {
        config::require_parameter_registry_inventory<
            FakeRegistry, repr::ArtifactError,
            repr::ArtifactErrorCode::invalid_artifact>(plan, short_registry,
                                                       custom_messages);
      },
      repr::ArtifactErrorCode::invalid_artifact, "custom count mismatch");
  expect_artifact_error(
      [&] {
        config::require_parameter_registry_inventory<
            FakeRegistry, repr::ArtifactError,
            repr::ArtifactErrorCode::invalid_artifact>(
            plan, wrong_order_registry, custom_messages);
      },
      repr::ArtifactErrorCode::invalid_artifact, "custom descriptor mismatch");
}

} // namespace
