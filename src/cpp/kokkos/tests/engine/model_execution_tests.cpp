// One oracle; owner=Kokkos
// One complete resident-model fixture keeps the independent scalar graph oracle
// beside initialization, cache consumption and stale-generation refusals.
// Splitting this fixture would duplicate its shared setup or separate coupled
// authority and exact-store assertions.
#include "doctest/doctest.h"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "../../../test/current_configuration_test_support.hpp"
#include "engine_test_support.hpp"
#include "kamerton/contracts/element_data_type.hpp"
#include "kamerton/contracts/tensor_view_descriptor.hpp"
#include "kamerton/determinism/normal_sampling.hpp"
#include "kamerton/determinism/philox4x32.hpp"
#include "kamerton/kokkos/configuration/model_configuration.hpp"
#include "kamerton/kokkos/engine/engine.hpp"
#include "kamerton/kokkos/engine/error.hpp"
#include "kokkos_device_test_support.hpp"

namespace backend = kamerton::kokkos::backend;
namespace configuration = kamerton::kokkos::configuration;
namespace contracts = kamerton::contracts;
namespace determinism = kamerton::determinism;
namespace engine = kamerton::kokkos::engine;
namespace engine_support = kamerton::kokkos::engine::test_support;
namespace support = kamerton::kokkos::backend::test_support;
namespace input_support = kamerton::configuration::test_support;

namespace {

static_assert(!std::copy_constructible<engine::InitializedEngine>);
static_assert(std::movable<engine::InitializedEngine>);
static_assert(!std::copy_constructible<engine::GraphBackwardResult>);
static_assert(std::copy_constructible<engine::GraphForwardResult>);
static_assert(std::is_same_v<typename backend::DeviceFloatStorage::memory_space,
                             backend::DeviceMemorySpace>);

[[nodiscard]] configuration::ModelConfiguration cross_entropy_model() {
  return configuration::ModelConfiguration(2, 2, 3, 2, 2, false, 1.0e-6);
}

[[nodiscard]] float
parameter_value(const engine::InitializedEngine &initialized,
                std::string_view name) {
  const engine::ParameterRegistryEntry *entry =
      initialized.parameter_registry().find(name);
  REQUIRE(entry != nullptr);
  return engine_support::scalar_fp32_value(entry->view());
}

struct ScalarReference final {
  float output;
  float loss;
  float input_gradient;
  std::map<std::string, float> gradients;
};

[[nodiscard]] float stable_sigmoid(float value) {
  if (value >= 0.0F) {
    const float exponential = std::exp(-value);
    return 1.0F / (1.0F + exponential);
  }
  const float exponential = std::exp(value);
  return exponential / (1.0F + exponential);
}

[[nodiscard]] ScalarReference
scalar_reference(const engine::InitializedEngine &initialized,
                 float input_value, float target_value) {
#ifdef __clang__
#pragma clang fp contract(off)
#endif
  const auto parameter = [&](std::string_view name) {
    return parameter_value(initialized, name);
  };
  const float input_weight = parameter("input_projection.weight");
  const float block_scale = parameter("blocks.00000000.normalization_scale");
  const float up_weight = parameter("blocks.00000000.up_projection.weight");
  const float gate_weight = parameter("blocks.00000000.gate_projection.weight");
  const float down_weight = parameter("blocks.00000000.down_projection.weight");
  const float final_scale =
      parameter("final_normalization.normalization_scale");
  const float output_weight = parameter("output_projection.weight");
  const float output_bias = parameter("output_projection.bias");
  const float epsilon =
      static_cast<float>(initialized.model_configuration().rms_epsilon());

  const float input_projection = input_value * input_weight;
  const float block_inverse =
      1.0F / std::sqrt(input_projection * input_projection + epsilon);
  const float normalized = input_projection * block_inverse * block_scale;
  const float up_projection = normalized * up_weight;
  const float gate_projection = normalized * gate_weight;
  const float sigmoid_gate = stable_sigmoid(gate_projection);
  const float silu_gate = gate_projection * sigmoid_gate;
  const float gated_activation = up_projection * silu_gate;
  const float down_projection = gated_activation * down_weight;
  const float next_residual_stream = input_projection + down_projection;
  const float final_inverse =
      1.0F / std::sqrt(next_residual_stream * next_residual_stream + epsilon);
  const float final_normalized =
      next_residual_stream * final_inverse * final_scale;
  const float output = final_normalized * output_weight + output_bias;
  const float difference = output - target_value;
  const float loss = difference * difference;

  const float output_gradient = 2.0F * difference;
  const float output_weight_gradient = output_gradient * final_normalized;
  const float output_bias_gradient = output_gradient;
  const float final_normalized_gradient = output_gradient * output_weight;
  const float final_scale_gradient =
      final_normalized_gradient * next_residual_stream * final_inverse;
  const float final_inverse_cubed =
      final_inverse * final_inverse * final_inverse;
  const float final_projection =
      final_normalized_gradient * final_scale * next_residual_stream;
  const float next_residual_gradient =
      final_normalized_gradient * final_scale * final_inverse -
      next_residual_stream * final_inverse_cubed * final_projection;
  const float down_weight_gradient = next_residual_gradient * gated_activation;
  const float gated_activation_gradient = next_residual_gradient * down_weight;
  const float up_projection_gradient = gated_activation_gradient * silu_gate;
  const float silu_gate_gradient = gated_activation_gradient * up_projection;
  const float silu_derivative =
      sigmoid_gate + gate_projection * sigmoid_gate * (1.0F - sigmoid_gate);
  const float gate_projection_gradient = silu_gate_gradient * silu_derivative;
  const float up_weight_gradient = up_projection_gradient * normalized;
  const float gate_weight_gradient = gate_projection_gradient * normalized;
  const float normalized_gradient = up_projection_gradient * up_weight +
                                    gate_projection_gradient * gate_weight;
  const float block_scale_gradient =
      normalized_gradient * input_projection * block_inverse;
  const float block_inverse_cubed =
      block_inverse * block_inverse * block_inverse;
  const float block_projection =
      normalized_gradient * block_scale * input_projection;
  const float input_projection_path_gradient =
      normalized_gradient * block_scale * block_inverse -
      input_projection * block_inverse_cubed * block_projection;
  const float input_projection_gradient =
      next_residual_gradient + input_projection_path_gradient;
  const float input_weight_gradient = input_projection_gradient * input_value;
  const float input_gradient = input_projection_gradient * input_weight;

  return ScalarReference{
      output,
      loss,
      input_gradient,
      {{"input_projection.weight", input_weight_gradient},
       {"blocks.00000000.normalization_scale", block_scale_gradient},
       {"blocks.00000000.up_projection.weight", up_weight_gradient},
       {"blocks.00000000.gate_projection.weight", gate_weight_gradient},
       {"blocks.00000000.down_projection.weight", down_weight_gradient},
       {"final_normalization.normalization_scale", final_scale_gradient},
       {"output_projection.weight", output_weight_gradient},
       {"output_projection.bias", output_bias_gradient}}};
}

void require_close(float actual, float expected) {
  CHECK(static_cast<double>(actual) ==
        doctest::Approx(static_cast<double>(expected))
            .epsilon(2.0e-4)
            .scale(1.0e-6));
}

TEST_CASE("Should consume the shared deterministic primitives when cpp_kokkos "
          "initializes") {
  // Given: the official Philox vectors and an explicit first normal word pair.
  struct PhiloxVector final {
    determinism::PhiloxBlock counter;
    std::uint32_t key_low;
    std::uint32_t key_high;
    determinism::PhiloxBlock expected;
  };
  constexpr std::array<PhiloxVector, 3U> vectors{{
      {{0U, 0U, 0U, 0U},
       0U,
       0U,
       {0x6627'e8d5U, 0xe169'c58dU, 0xbc57'ac4cU, 0x9b00'dbd8U}},
      {{0xffff'ffffU, 0xffff'ffffU, 0xffff'ffffU, 0xffff'ffffU},
       0xffff'ffffU,
       0xffff'ffffU,
       {0x408f'276dU, 0x41c8'3b0eU, 0xa20b'c7c6U, 0x6d54'51fdU}},
      {{0x243f'6a88U, 0x85a3'08d3U, 0x1319'8a2eU, 0x0370'7344U},
       0xa409'3822U,
       0x299f'31d0U,
       {0xd16c'fe09U, 0x94fd'ccebU, 0x5001'e420U, 0x2412'6ea1U}},
  }};

  // When: determinism::philox4x32_10 exercises the stated case inputs.
  for (const PhiloxVector &vector : vectors) {
    // Then: cpp_kokkos's linked family leaf matches all permutations exactly.
    CHECK(determinism::philox4x32_10(vector.counter, vector.key_low,
                                     vector.key_high) == vector.expected);
  }
  std::optional<float> first_parameter;
  for (std::uint32_t attempt = 0U;
       attempt < 256U && !first_parameter.has_value(); ++attempt) {
    const std::uint64_t stream_identity =
        0x1800'0000'0000'0000ULL + static_cast<std::uint64_t>(attempt / 2U);
    const determinism::PhiloxBlock words = determinism::philox4x32_10(
        {0U, 0U, static_cast<std::uint32_t>(stream_identity),
         static_cast<std::uint32_t>(stream_identity >> 32U)},
        0U, 0U);
    const std::uint8_t first_lane = (attempt % 2U) == 0U
                                        ? static_cast<std::uint8_t>(0U)
                                        : static_cast<std::uint8_t>(2U);
    first_parameter = determinism::polar_normal_candidate(
        words.word(first_lane),
        words.word(static_cast<std::uint8_t>(first_lane + 1U)));
  }
  REQUIRE(first_parameter.has_value());
  CHECK(std::bit_cast<std::uint32_t>(*first_parameter) == 0xbe9e'2d6bU);
  CHECK_FALSE(determinism::polar_normal_candidate(0U, 0U).has_value());
  CHECK_FALSE(determinism::polar_normal_candidate(0x8000'0000U, 0x8000'0000U)
                  .has_value());
}

TEST_CASE("Should initialize one complete resident generation when the Kokkos "
          "engine starts") {
  // Given: the shared validated one-wide GRAPH-001 model and seed-zero KAT.
  const configuration::ModelConfiguration model = engine_support::unit_model();

  // When: cpp_kokkos owns traversal and uploads every master directly to
  // HIPSpace.
  const engine::InitializedEngine initialized =
      engine::initialize(input_support::graph_configuration(model, 1),
                         input_support::initialization(0U));

  // Then: graph order, exact values, and generation fingerprint match PRNG-001.
  CHECK(initialized.initialization_input().parameter_seed() == 0U);
  CHECK(initialized.initialization_input().sha256() ==
        input_support::initialization(0U).sha256());
  CHECK(initialized.workload_configuration().batch_size() == 1);
  CHECK(initialized.model_configuration() == model);
  constexpr std::array<std::string_view, 8U> names{
      "input_projection.weight",
      "blocks.00000000.normalization_scale",
      "blocks.00000000.up_projection.weight",
      "blocks.00000000.gate_projection.weight",
      "blocks.00000000.down_projection.weight",
      "final_normalization.normalization_scale",
      "output_projection.weight",
      "output_projection.bias"};
  REQUIRE(initialized.parameter_registry().entries().size() == names.size());
  for (std::size_t parameter_index = 0U; parameter_index < names.size();
       ++parameter_index) {
    const auto &entry =
        initialized.parameter_registry().entries()[parameter_index];
    CHECK(entry.canonical_name() == names[parameter_index]);
    CHECK(entry.view().descriptor().view_class() ==
          contracts::TensorViewClass::contiguous_zero_offset_row_major);
  }
  CHECK(std::bit_cast<std::uint32_t>(parameter_value(
            initialized, "input_projection.weight")) == 0xbe9e'2d6bU);
  CHECK(std::bit_cast<std::uint32_t>(parameter_value(
            initialized, "blocks.00000000.up_projection.weight")) ==
        0xbf21'9f10U);
  CHECK(std::bit_cast<std::uint32_t>(parameter_value(
            initialized, "blocks.00000000.gate_projection.weight")) ==
        0x3f98'6b26U);
  CHECK(initialized.parameter_generation_identity().value() ==
        "b4ce620ba9ffc6f93c9601d17ed6dcadbedd69e9e38953e942edc925b48a5bab");
}

TEST_CASE("Should match an independent complete scalar graph when MSE backward "
          "consumes its cache") {
  // Given: a nontrivial initialized graph, device input, and regression target.
  engine::InitializedEngine initialized = engine::initialize(
      input_support::graph_configuration(engine_support::unit_model(), 1),
      input_support::initialization(0U));
  constexpr std::array<float, 1U> input_values{0.75F};
  constexpr std::array<float, 1U> target_values{-0.25F};
  const auto input_storage = support::upload(input_values, "engine_mse_input");
  const auto target_storage =
      support::upload(target_values, "engine_mse_target");
  const ScalarReference expected = scalar_reference(
      initialized, input_values.front(), target_values.front());

  // When: forward retains the exact device graph and backward consumes it once.
  const engine::GraphForwardResult forward_result = engine::forward(
      initialized, support::matrix_view(input_storage, 1U, 1U), "batch.mse.0");
  engine_support::require_engine_error(
      [&] {
        static_cast<void>(engine::forward(
            initialized, support::matrix_view(input_storage, 1U, 1U),
            "batch.mse.1"));
      },
      engine::EngineErrorCode::outstanding_activation_cache);
  engine::GraphBackwardResult backward_result = engine::backward(
      initialized, forward_result,
      engine_support::scalar_target(target_storage), "batch.mse.0");

  // Then: output, loss, raw input, and every canonical parameter gradient
  // agree.
  require_close(engine_support::download_view(forward_result.output()).front(),
                expected.output);
  require_close(engine_support::download_view(backward_result.loss()).front(),
                expected.loss);
  require_close(
      engine_support::download_view(backward_result.input_gradient()).front(),
      expected.input_gradient);
  CHECK(std::get<backend::DeviceTensorView>(forward_result.output())
            .descriptor()
            .shape() == ::kamerton::configuration::TensorShape(
                            std::array<std::uint64_t, 2U>{1U, 1U}));
  CHECK(std::get<backend::DeviceTensorView>(backward_result.input_gradient())
            .descriptor()
            .shape() == ::kamerton::configuration::TensorShape(
                            std::array<std::uint64_t, 2U>{1U, 1U}));
  CHECK(std::get<backend::DeviceTensorView>(forward_result.output())
            .storage()
            .data() != input_storage.data());
  CHECK(std::get<backend::DeviceTensorView>(backward_result.input_gradient())
            .storage()
            .data() != input_storage.data());
  REQUIRE(backward_result.gradient_registry().entries().size() ==
          expected.gradients.size());
  CHECK(backward_result.gradient_registry()
            .source_parameter_generation_identity() ==
        initialized.parameter_generation_identity());
  std::set<const float *> gradient_allocations;
  for (const auto &[name, value] : expected.gradients) {
    const engine::GradientRegistryEntry *entry =
        backward_result.gradient_registry().find(name);
    REQUIRE(entry != nullptr);
    const backend::DeviceTensorView gradient = entry->view();
    const engine::ParameterRegistryEntry *parameter =
        initialized.parameter_registry().find(name);
    REQUIRE(parameter != nullptr);
    CHECK(gradient.descriptor().shape() == parameter->shape());
    CHECK(gradient.storage().data() != parameter->view().storage().data());
    CHECK(gradient_allocations.insert(gradient.storage().data()).second);
    const std::vector<float> actual = engine_support::download_view(gradient);
    REQUIRE(actual.size() == 1U);
    require_close(actual.front(), value);
  }
  engine_support::require_backward_refusal(
      initialized, forward_result,
      engine_support::scalar_target(target_storage), "batch.mse.0");
}

TEST_CASE("Should preserve a retryable cache when graph preflight refuses the "
          "target") {
  // Given: one outstanding MSE graph cache and a mutable nonfinite target.
  engine::InitializedEngine initialized = engine::initialize(
      input_support::graph_configuration(engine_support::unit_model(), 1),
      input_support::initialization(0U));
  constexpr std::array<float, 1U> input_values{0.5F};
  const auto input_storage =
      support::upload(input_values, "engine_retry_input");
  auto target_storage = support::upload(
      std::array<float, 1U>{std::numeric_limits<float>::infinity()},
      "engine_retry_target");
  const engine::GraphForwardResult forward_result =
      engine::forward(initialized, support::matrix_view(input_storage, 1U, 1U),
                      "batch.retry.0");

  // When: identity and finite preflights fail before arithmetic authority
  // moves.
  engine_support::require_backward_refusal(
      initialized, forward_result,
      engine_support::scalar_target(target_storage), "wrong.batch");
  support::require_error(
      [&] {
        static_cast<void>(engine::backward(
            initialized, forward_result,
            engine_support::scalar_target(target_storage), "batch.retry.0"));
      },
      backend::DeviceErrorCode::non_finite);
  Kokkos::deep_copy(target_storage, 0.25F);

  // Then: a corrected target can consume the same authority successfully.
  const engine::GraphBackwardResult retry = engine::backward(
      initialized, forward_result,
      engine_support::scalar_target(target_storage), "batch.retry.0");
  CHECK(std::isfinite(engine_support::scalar_fp32_value(retry.loss())));
}

TEST_CASE(
    "Should execute the complete bias-free class loss when the configured "
    "target is unsigned32") {
  // Given: a two-row, two-class, two-block bias-free graph with resident
  // initialized state.
  engine::InitializedEngine initialized = engine::initialize(
      input_support::graph_configuration(
          cross_entropy_model(), 2,
          configuration::LossIdentity::softmax_cross_entropy),
      input_support::initialization(7U));
  constexpr std::array<float, 4U> input_values{0.25F, -0.5F, 1.0F, 0.75F};
  const auto input_storage = support::upload(input_values, "engine_ce_input");
  backend::DeviceUInt32Storage class_storage("engine_ce_class", 2U);
  auto class_host = Kokkos::create_mirror_view(class_storage);
  class_host(0U) = 0U;
  class_host(1U) = 1U;
  Kokkos::deep_copy(class_storage, class_host);
  const ::kamerton::configuration::TensorShape class_shape(
      std::array<std::uint64_t, 1U>{2U});
  const backend::DeviceUInt32TensorView class_index(
      class_storage,
      contracts::TensorViewDescriptor::contiguous(
          class_shape, 2U, contracts::StorageIdentity::for_owner(class_storage),
          contracts::ElementDataType::unsigned32));

  // When: the graph dispatches the cache-backed cross-entropy pair.
  const engine::GraphForwardResult forward_result =
      engine::forward(initialized, support::matrix_view(input_storage, 2U, 2U),
                      "batch.class.0");
  const engine::GraphBackwardResult backward_result =
      engine::backward(initialized, forward_result,
                       engine::GraphTarget(class_index), "batch.class.0");

  // Then: all publications remain finite, complete, bias-free, and resident.
  const std::vector<float> output =
      engine_support::download_view(forward_result.output());
  const std::vector<float> input_gradient =
      engine_support::download_view(backward_result.input_gradient());
  REQUIRE(output.size() == 4U);
  REQUIRE(input_gradient.size() == input_values.size());
  CHECK(std::ranges::all_of(output,
                            [](float value) { return std::isfinite(value); }));
  CHECK(std::ranges::all_of(input_gradient,
                            [](float value) { return std::isfinite(value); }));
  CHECK(
      std::isfinite(engine_support::scalar_fp32_value(backward_result.loss())));
  CHECK(initialized.parameter_registry().entries().size() == 11U);
  CHECK(backward_result.gradient_registry().entries().size() == 11U);
  CHECK(backward_result.gradient_registry().find("output_projection.bias") ==
        nullptr);
}

} // namespace
