#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "../../../test/current_configuration_test_support.hpp"
#include "../../../test/test_assertion_support.hpp"
#include "kamerton/configuration/configuration.hpp"
#include "kamerton/cryptography/sha256.hpp"
#include "kamerton/hip/engine/engine_error.hpp"

namespace kamerton::hip::engine::test_support {

using kamerton::test::expect;

[[nodiscard]] inline std::vector<std::byte> read_bytes(std::string_view path) {
  return kamerton::test::read_bytes(
      path, "cannot open retained configuration object");
}

[[nodiscard]] inline std::string text(std::span<const std::byte> source) {
  return kamerton::test::text_of(source);
}

using configuration::test_support::replace_once;

inline constexpr std::string_view current_graph_payload =
    R"({"contract_id":"kamerton:configuration:1.0","execution_configuration":{"accumulation_dtype":"fp64","backend_id":"none","compute_dtype":"bf16","configuration_id":"scen001_benign_mse_output_bias_bf16","device_id":"none","engine_id":"none","master_dtype":"fp32","materialization_permission":"none","provider_id":"none","storage_dtype":"bf16","target_id":"none"},"model_configuration":{"block_count":2,"input_width":64,"intermediate_width":170,"model_width":64,"output_bias":true,"output_width":64,"rms_epsilon":9.5367431640625e-7},"optimizer_configuration":null,"workload_configuration":{"batch_size":4,"loss_identity":"mean_squared_error"}})";
inline constexpr std::string_view current_optimizer_payload =
    R"({"beta_one":0.8999999761581421,"beta_two":0.9990000128746033,"learning_rate":0.009999999776482582,"optimizer_epsilon":9.99999993922529e-9,"optimizer_variant":"adamw32","variant_payload":{},"weight_decay":0.10000000149011612})";

[[nodiscard]] inline std::vector<std::byte> bytes(std::string_view value) {
  return kamerton::test::bytes_of(value);
}

[[nodiscard]] inline configuration::AuthenticatedInitializationInput
initialization(std::uint64_t parameter_seed) {
  return configuration::test_support::initialization(parameter_seed);
}

[[nodiscard]] inline std::string tiny_payload(bool output_bias,
                                              std::uint64_t output_width) {
  std::string payload(current_graph_payload);
  replace_once(payload, "\"batch_size\":4", "\"batch_size\":1");
  replace_once(payload, "\"block_count\":2", "\"block_count\":1");
  replace_once(payload, "\"input_width\":64", "\"input_width\":1");
  replace_once(payload, "\"intermediate_width\":170",
               "\"intermediate_width\":1");
  replace_once(payload, "\"model_width\":64", "\"model_width\":1");
  replace_once(payload, "\"output_width\":64",
               "\"output_width\":" + std::to_string(output_width));
  if (!output_bias) {
    replace_once(payload, "\"output_bias\":true", "\"output_bias\":false");
  }
  return payload;
}

[[nodiscard]] inline std::string current_training_payload() {
  std::string payload(current_graph_payload);
  replace_once(payload, "scen001_benign_mse_output_bias_bf16",
               "scen001_adamw32_mse_biasless_fp32");
  replace_once(payload, "\"compute_dtype\":\"bf16\"",
               "\"compute_dtype\":\"fp32\"");
  replace_once(payload, "\"storage_dtype\":\"bf16\"",
               "\"storage_dtype\":\"fp32\"");
  replace_once(payload, "\"output_bias\":true", "\"output_bias\":false");
  replace_once(payload, "9.5367431640625e-7", "9.999999974752427e-7");
  replace_once(payload, "\"optimizer_configuration\":null",
               "\"optimizer_configuration\":" +
                   std::string(current_optimizer_payload));
  return payload;
}

[[nodiscard]] inline configuration::AdmittedConfiguration
admit_payload(const std::string &payload) {
  return configuration::test_support::admit(payload);
}

[[nodiscard]] inline configuration::AdmittedConfiguration
tiny_configuration(bool output_bias = true) {
  return admit_payload(tiny_payload(output_bias, 1U));
}

[[nodiscard]] inline configuration::AdmittedConfiguration
tiny_graph_configuration(configuration::NumericDataType compute_data_type,
                         configuration::LossIdentity loss_identity =
                             configuration::LossIdentity::mean_squared_error,
                         bool output_bias = true,
                         std::uint64_t output_width = 1U) {
  std::string payload = tiny_payload(output_bias, output_width);
  replace_once(payload, "\"accumulation_dtype\":\"fp64\"",
               "\"accumulation_dtype\":\"fp32\"");
  if (compute_data_type == configuration::NumericDataType::fp32) {
    replace_once(payload, "\"compute_dtype\":\"bf16\"",
                 "\"compute_dtype\":\"fp32\"");
    replace_once(payload, "\"storage_dtype\":\"bf16\"",
                 "\"storage_dtype\":\"fp32\"");
  }
  if (loss_identity == configuration::LossIdentity::softmax_cross_entropy) {
    replace_once(payload, "\"loss_identity\":\"mean_squared_error\"",
                 "\"loss_identity\":\"softmax_cross_entropy\"");
  }
  return admit_payload(payload);
}

template <typename Operation>
inline void expect_engine_error(Operation &&operation, EngineErrorCode code,
                                std::string_view message) {
  ::kamerton::test::expect_error_code<EngineError>(
      std::forward<Operation>(operation), code, message, message);
}

} // namespace kamerton::hip::engine::test_support
