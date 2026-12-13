#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "kamerton/configuration/configuration.hpp"
#include "kamerton/cryptography/sha256.hpp"
#include "test_assertion_support.hpp"

namespace kamerton::configuration::test_support {

inline void replace_once(std::string &source, std::string_view before,
                         std::string_view after) {
  const std::size_t position = source.find(before);
  if (position == std::string::npos) {
    throw std::runtime_error("configuration mutation target is missing");
  }
  source.replace(position, before.size(), after);
}

[[nodiscard]] inline std::vector<std::byte>
replace_once(std::span<const std::byte> source, std::string_view before,
             std::string_view after) {
  std::string mutated = test::text_of(source);
  replace_once(mutated, before, after);
  return test::bytes_of(mutated);
}

// Current-format synthetic input, not a golden or registered execution route.
inline constexpr std::string_view training_text =
    R"({"contract_id":"kamerton:configuration:1.0","execution_configuration":{"accumulation_dtype":"fp32","backend_id":"none","compute_dtype":"fp32","configuration_id":"none","device_id":"none","engine_id":"none","master_dtype":"fp32","materialization_permission":"none","provider_id":"none","storage_dtype":"fp32","target_id":"none"},"model_configuration":{"block_count":2,"input_width":64,"intermediate_width":170,"model_width":64,"output_bias":false,"output_width":64,"rms_epsilon":9.999999974752427e-7},"optimizer_configuration":{"beta_one":0.8999999761581421,"beta_two":0.9990000128746033,"learning_rate":0.009999999776482582,"optimizer_epsilon":9.99999993922529e-9,"optimizer_variant":"adamw32","variant_payload":{},"weight_decay":0.10000000149011612},"workload_configuration":{"batch_size":4,"loss_identity":"mean_squared_error"}})";

[[nodiscard]] inline std::span<const std::byte> bytes(std::string_view text) {
  return std::as_bytes(std::span(text.data(), text.size()));
}

[[nodiscard]] inline AdmittedConfiguration admit(std::string_view text) {
  const auto source = bytes(text);
  return validate_configuration(parse_configuration(
      source, source.size(), cryptography::sha256_hex(source)));
}

[[nodiscard]] inline AuthenticatedInitializationInput
initialization(std::uint64_t seed = 0x123U) {
  constexpr std::string_view digits = "0123456789abcdef";
  std::string encoded(16U, '0');
  for (std::size_t index = 0U; index < encoded.size(); ++index) {
    encoded[encoded.size() - index - 1U] =
        digits[static_cast<std::size_t>((seed >> (4U * index)) & 0xfU)];
  }
  const std::string text = "{\"parameter_seed\":\"0x" + encoded + "\"}";
  const auto source = bytes(text);
  return parse_initialization_input(source, source.size(),
                                    cryptography::sha256_hex(source));
}

[[nodiscard]] inline AdmittedConfiguration
graph_configuration(const ModelConfiguration &model, std::int32_t batch_size,
                    LossIdentity loss = LossIdentity::mean_squared_error,
                    NumericDataType compute = NumericDataType::fp32) {
  if (model.rms_epsilon() != 1.0e-6) {
    throw std::runtime_error("graph fixture requires its declared RMS epsilon");
  }
  const std::string text =
      "{\"contract_id\":\"kamerton:configuration:1.0\","
      "\"execution_configuration\":{\"accumulation_dtype\":\"fp32\","
      "\"backend_id\":\"none\",\"compute_dtype\":\"" +
      std::string(identifier(compute)) +
      "\","
      "\"configuration_id\":\"none\",\"device_id\":\"none\","
      "\"engine_id\":\"none\","
      "\"master_dtype\":\"fp32\",\"materialization_permission\":\"none\","
      "\"provider_id\":\"none\",\"storage_dtype\":\"" +
      std::string(identifier(compute)) +
      "\","
      "\"target_id\":\"none\"},\"model_configuration\":{\"block_count\":" +
      std::to_string(model.block_count()) +
      ",\"input_width\":" + std::to_string(model.input_width()) +
      ",\"intermediate_width\":" + std::to_string(model.intermediate_width()) +
      ",\"model_width\":" + std::to_string(model.model_width()) +
      ",\"output_bias\":" + (model.output_bias() ? "true" : "false") +
      ",\"output_width\":" + std::to_string(model.output_width()) +
      ",\"rms_epsilon\":0.000001},\"optimizer_configuration\":null,"
      "\"workload_configuration\":{\"batch_size\":" +
      std::to_string(batch_size) + ",\"loss_identity\":\"" +
      std::string(identifier(loss)) + "\"}}";
  return admit(text);
}

struct NumericOptimizerCase final {
  NumericDataType mode;
  OptimizerVariant variant;
  std::string_view label;
};

[[nodiscard]] inline std::array<NumericOptimizerCase, 4U>
numeric_optimizer_cases() {
  return {{
      {.mode = NumericDataType::fp32,
       .variant = OptimizerVariant::adamw32,
       .label = "fp32__adamw32"},
      {.mode = NumericDataType::fp32,
       .variant = OptimizerVariant::hybrid_blockwise_adamw8bit,
       .label = "fp32__hybrid_blockwise_adamw8bit"},
      {.mode = NumericDataType::bf16,
       .variant = OptimizerVariant::adamw32,
       .label = "bf16__adamw32"},
      {.mode = NumericDataType::bf16,
       .variant = OptimizerVariant::hybrid_blockwise_adamw8bit,
       .label = "bf16__hybrid_blockwise_adamw8bit"},
  }};
}

} // namespace kamerton::configuration::test_support
