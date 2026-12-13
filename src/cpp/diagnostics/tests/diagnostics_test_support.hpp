#pragma once

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../../test/current_configuration_test_support.hpp"
#include "kamerton/configuration/configuration.hpp"
#include "kamerton/configuration/parameter_shape_plan.hpp"
#include "kamerton/cryptography/sha256.hpp"
#include "kamerton/diagnostics/inspection.hpp"
#include "kamerton/diagnostics/reset_plan.hpp"

namespace kamerton::diagnostics::test_support {

inline constexpr std::string_view engine_identity =
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
inline constexpr std::string_view optimizer_identity =
    "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
inline constexpr std::string_view generation_identity =
    "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc";
inline constexpr std::string_view policy_identity =
    "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd";

class OneCoordinatePolicy final : public DiagnosticResetPolicy {
public:
  [[nodiscard]] std::string_view policy_identity_sha256() const override {
    return policy_identity;
  }
  [[nodiscard]] std::vector<DiagnosticNeuronCoordinate>
  select(const DiagnosticInspection &) const override {
    return {{0U, 0U}};
  }
};

class IdentityOnlyEngineSnapshot final
    : public ReadOnlyDiagnosticEngineSnapshot {
public:
  explicit IdentityOnlyEngineSnapshot(
      const configuration::AdmittedConfiguration &configuration)
      : configuration_sha256_(configuration.configuration_sha256()) {}

  [[nodiscard]] std::string_view configuration_sha256() const override {
    return configuration_sha256_;
  }
  [[nodiscard]] std::string_view parameter_generation_id() const override {
    return generation_identity;
  }
  [[nodiscard]] std::string_view snapshot_identity_sha256() const override {
    return engine_identity;
  }
  [[nodiscard]] const DiagnosticNumericSeries *
  parameter_gradient(std::size_t) const override {
    return nullptr;
  }
  [[nodiscard]] const DiagnosticNumericSeries *
  per_sample_losses() const override {
    return nullptr;
  }
  [[nodiscard]] const DiagnosticNumericMatrix *
  layer_signal(std::size_t, DiagnosticLayerSignal) const override {
    return nullptr;
  }
  [[nodiscard]] const DiagnosticNumericMatrix *
  neuron_signal(std::size_t, DiagnosticNeuronSignal) const override {
    return nullptr;
  }
  [[nodiscard]] const DiagnosticNumericSeries *
  parameter(std::size_t) const override {
    return nullptr;
  }

private:
  std::string configuration_sha256_;
};

using configuration::test_support::replace_once;

[[nodiscard]] inline configuration::AdmittedConfiguration
admit_payload(const std::string &payload) {
  return configuration::test_support::admit(payload);
}

[[nodiscard]] inline configuration::AdmittedConfiguration
diagnostic_configuration(
    std::uint32_t model_width = 2U, std::uint32_t intermediate_width = 2U,
    std::uint32_t input_width = 2U, std::uint32_t output_width = 2U,
    std::uint32_t batch_size = 3U,
    configuration::OptimizerVariant variant =
        configuration::OptimizerVariant::hybrid_blockwise_adamw8bit,
    configuration::NumericDataType accumulation =
        configuration::NumericDataType::fp32) {
  namespace engine_support = kamerton::diagnostics::test_support;
  std::string payload(configuration::test_support::training_text);
  engine_support::replace_once(
      payload, "\"configuration_id\":\"none\"",
      "\"configuration_id\":\"scen001_adamw32_mse_biasless_fp32\"");
  if (accumulation == configuration::NumericDataType::fp64) {
    engine_support::replace_once(payload, "\"accumulation_dtype\":\"fp32\"",
                                 "\"accumulation_dtype\":\"fp64\"");
  } else if (accumulation != configuration::NumericDataType::fp32) {
    throw std::runtime_error("diagnostic fixture accumulation is not admitted");
  }
  engine_support::replace_once(payload, "\"batch_size\":4",
                               "\"batch_size\":" + std::to_string(batch_size));
  engine_support::replace_once(payload, "\"block_count\":2",
                               "\"block_count\":1");
  engine_support::replace_once(payload, "\"input_width\":64",
                               "\"input_width\":" +
                                   std::to_string(input_width));
  engine_support::replace_once(payload, "\"intermediate_width\":170",
                               "\"intermediate_width\":" +
                                   std::to_string(intermediate_width));
  engine_support::replace_once(payload, "\"model_width\":64",
                               "\"model_width\":" +
                                   std::to_string(model_width));
  engine_support::replace_once(payload, "\"output_width\":64",
                               "\"output_width\":" +
                                   std::to_string(output_width));
  if (variant == configuration::OptimizerVariant::hybrid_blockwise_adamw8bit) {
    engine_support::replace_once(
        payload, "\"optimizer_variant\":\"adamw32\"",
        "\"optimizer_variant\":\"hybrid_blockwise_adamw8bit\"");
  }
  return engine_support::admit_payload(payload);
}

[[nodiscard]] inline std::vector<DiagnosticNumericSeries>
zero_series(const configuration::ParameterShapePlan &plan) {
  std::vector<DiagnosticNumericSeries> result;
  result.reserve(static_cast<std::size_t>(plan.size()));
  for (const auto descriptor : plan) {
    result.emplace_back(std::vector<double>(
        static_cast<std::size_t>(descriptor.shape().checked_element_count()),
        0.0));
  }
  return result;
}

[[nodiscard]] inline DiagnosticNumericSeries
sparse(const configuration::ParameterShapePlan &plan, std::uint64_t parameter,
       std::initializer_list<std::pair<std::size_t, double>> nonzero) {
  std::vector<double> values(
      static_cast<std::size_t>(
          plan.at(parameter).shape().checked_element_count()),
      0.0);
  for (const auto &[index, value] : nonzero) {
    values.at(index) = value;
  }
  return DiagnosticNumericSeries(std::move(values));
}

class CompleteEngineSnapshot final : public ReadOnlyDiagnosticEngineSnapshot {
public:
  explicit CompleteEngineSnapshot(
      const configuration::AdmittedConfiguration &configuration)
      : configuration_sha256_(configuration.configuration_sha256()),
        parameters_(zero_series(configuration::plan_parameter_shapes(
            configuration.model_configuration()))),
        gradients_(zero_series(configuration::plan_parameter_shapes(
            configuration.model_configuration()))),
        losses_(std::vector<double>{1.0, 2.0, 4.0}),
        neuron_activation_(3U, 2U, {1.0, 0.0, 0.0, 0.0, 3.0, 0.0}),
        neuron_gradient_(3U, 2U, {2.0, 1.0, -2.0, 0.0, 1.0, -1.0}),
        gate_(3U, 2U, {10.0, -10.0, 10.0, -10.0, 10.0, -10.0}),
        block_activation_(3U, 2U, {3.0, 4.0, 0.0, 0.0, 0.0, 0.0}),
        block_gradient_(3U, 2U, {0.0, 0.0, 6.0, 8.0, 0.0, 0.0}),
        final_activation_(3U, 2U, {1.0, 1.0, 1.0, 1.0, 1.0, 1.0}),
        final_gradient_(3U, 2U, {2.0, 2.0, 2.0, 2.0, 2.0, 2.0}) {
    const auto plan = configuration::plan_parameter_shapes(
        configuration.model_configuration());
    parameters_[0] = sparse(plan, 0U, {{0U, 3.0}, {1U, -4.0}});
    parameters_[2] = sparse(plan, 2U, {{0U, 3.0}, {1U, 4.0}});
    parameters_[4] = sparse(plan, 4U, {{0U, 3.0}, {2U, 4.0}});
    parameters_[6] = sparse(plan, 6U, {{0U, 1.0}, {1U, 2.0}});
    gradients_[0] = sparse(plan, 0U, {{0U, 1.0}, {1U, -3.0}});
    gradients_[2] = sparse(plan, 2U, {{0U, 1.0}});
    gradients_[6] = sparse(plan, 6U, {{0U, 1.0}});
  }

  [[nodiscard]] std::string_view configuration_sha256() const override {
    return configuration_sha256_;
  }
  [[nodiscard]] std::string_view parameter_generation_id() const override {
    return generation_identity;
  }
  [[nodiscard]] std::string_view snapshot_identity_sha256() const override {
    return engine_identity;
  }
  [[nodiscard]] const DiagnosticNumericSeries *
  parameter_gradient(std::size_t index) const override {
    return index < gradients_.size() ? &gradients_[index] : nullptr;
  }
  [[nodiscard]] const DiagnosticNumericSeries *
  per_sample_losses() const override {
    return &losses_;
  }
  [[nodiscard]] const DiagnosticNumericMatrix *
  layer_signal(std::size_t layer, DiagnosticLayerSignal signal) const override {
    if (layer == 0U) {
      return signal == DiagnosticLayerSignal::activation ? &block_activation_
                                                         : &block_gradient_;
    }
    if (layer == 1U) {
      return signal == DiagnosticLayerSignal::activation ? &final_activation_
                                                         : &final_gradient_;
    }
    return nullptr;
  }
  [[nodiscard]] const DiagnosticNumericMatrix *
  neuron_signal(std::size_t block,
                DiagnosticNeuronSignal signal) const override {
    if (block != 0U) {
      return nullptr;
    }
    if (signal == DiagnosticNeuronSignal::activation) {
      return &neuron_activation_;
    }
    if (signal == DiagnosticNeuronSignal::gradient) {
      return &neuron_gradient_;
    }
    return &gate_;
  }
  [[nodiscard]] const DiagnosticNumericSeries *
  parameter(std::size_t index) const override {
    return index < parameters_.size() ? &parameters_[index] : nullptr;
  }

private:
  std::string configuration_sha256_;
  std::vector<DiagnosticNumericSeries> parameters_;
  std::vector<DiagnosticNumericSeries> gradients_;
  DiagnosticNumericSeries losses_;
  DiagnosticNumericMatrix neuron_activation_;
  DiagnosticNumericMatrix neuron_gradient_;
  DiagnosticNumericMatrix gate_;
  DiagnosticNumericMatrix block_activation_;
  DiagnosticNumericMatrix block_gradient_;
  DiagnosticNumericMatrix final_activation_;
  DiagnosticNumericMatrix final_gradient_;
};

class CompleteOptimizerSnapshot final
    : public ReadOnlyDiagnosticOptimizerSnapshot {
public:
  explicit CompleteOptimizerSnapshot(
      const configuration::AdmittedConfiguration &configuration)
      : configuration_sha256_(configuration.configuration_sha256()),
        codebook_(std::vector<double>(256U, 0.0)) {
    const auto plan = configuration::plan_parameter_shapes(
        configuration.model_configuration());
    auto first = zero_series(plan);
    auto second = zero_series(plan);
    first[0] = sparse(plan, 0U, {{0U, 1.0}, {1U, 2.0}, {2U, 2.0}});
    second[0] = sparse(plan, 0U, {{0U, 4.0}});
    states_.reserve(first.size());
    for (std::size_t index = 0U; index < first.size(); ++index) {
      const std::vector<double> products(first[index].size(), 1.0);
      states_.emplace_back(first[index], second[index],
                           DiagnosticNumericSeries(products),
                           DiagnosticNumericSeries(products), index == 0U);
    }
  }

  [[nodiscard]] std::string_view configuration_sha256() const override {
    return configuration_sha256_;
  }
  [[nodiscard]] std::string_view optimizer_variant_id() const override {
    return "hybrid_blockwise_adamw8bit";
  }
  [[nodiscard]] std::string_view parameter_generation_id() const override {
    return generation_identity;
  }
  [[nodiscard]] std::string_view snapshot_identity_sha256() const override {
    return optimizer_identity;
  }
  [[nodiscard]] const DiagnosticNumericSeries *
  first_moment_codebook() const override {
    return &codebook_;
  }
  [[nodiscard]] const DiagnosticOptimizerParameterSnapshot *
  parameter_state(std::size_t index) const override {
    return index < states_.size() ? &states_[index] : nullptr;
  }

private:
  std::string configuration_sha256_;
  std::vector<DiagnosticOptimizerParameterSnapshot> states_;
  DiagnosticNumericSeries codebook_;
};

[[nodiscard]] inline const DiagnosticMetric &
metric(const DiagnosticInspection &inspection, std::string_view subject,
       std::string_view field_suffix) {
  const auto found = std::ranges::find_if(
      inspection.metrics(), [&](const DiagnosticMetric &candidate) {
        return candidate.subject_id().canonical_identity() == subject &&
               candidate.field().field_id().ends_with(field_suffix);
      });
  if (found == inspection.metrics().end()) {
    throw std::runtime_error("required diagnostic metric is absent");
  }
  return *found;
}

[[nodiscard]] inline std::uint64_t finite_bits(const DiagnosticMetric &metric,
                                               std::size_t component = 0U) {
  return std::bit_cast<std::uint64_t>(
      std::get<double>(metric.raw_numbers()->at(component)));
}

} // namespace kamerton::diagnostics::test_support
