#include "configuration_internal.hpp"

#include <array>
#include <charconv>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>

namespace kamerton::configuration::detail {
namespace {

constexpr std::array<std::string_view, 5U> top_level_fields{
    "contract_id",
    "execution_configuration",
    "model_configuration",
    "optimizer_configuration",
    "workload_configuration",
};
constexpr std::array<std::string_view, 7U> model_fields{
    "block_count", "input_width",  "intermediate_width", "model_width",
    "output_bias", "output_width", "rms_epsilon",
};
constexpr std::array<std::string_view, 2U> workload_fields{
    "batch_size",
    "loss_identity",
};
constexpr std::array<std::string_view, 7U> training_optimizer_fields{
    "beta_one",          "beta_two",          "learning_rate",
    "optimizer_epsilon", "optimizer_variant", "variant_payload",
    "weight_decay",
};
constexpr std::array<std::string_view, 11U> execution_fields{
    "accumulation_dtype", "backend_id",
    "compute_dtype",      "configuration_id",
    "device_id",          "engine_id",
    "master_dtype",       "materialization_permission",
    "provider_id",        "storage_dtype",
    "target_id",
};

[[nodiscard]] const JsonValue::Object &require_object(const JsonValue &value,
                                                      std::string_view role) {
  return require_json_alternative<JsonValue::Object>(value, [role] {
    return ConfigurationError(std::string(role) + " must be one JSON object");
  });
}

void require_exact_fields(const JsonValue::Object &fields,
                          std::span<const std::string_view> expected,
                          std::string_view role) {
  require_json_ordered_fields(fields, expected, [role] {
    return ConfigurationError(std::string(role) +
                              " fields are incomplete or unknown");
  });
}

[[nodiscard]] const JsonValue &required(const JsonValue::Object &owner,
                                        std::string_view field) {
  return require_json_field(owner, field, [field] {
    return ConfigurationError(std::string(field) + " is missing");
  });
}

[[nodiscard]] std::string read_string(const JsonValue::Object &owner,
                                      std::string_view field) {
  return require_json_alternative<std::string>(required(owner, field), [field] {
    return ConfigurationError(std::string(field) + " must be an exact string");
  });
}

[[nodiscard]] bool read_boolean(const JsonValue::Object &owner,
                                std::string_view field) {
  return require_json_alternative<bool>(required(owner, field), [field] {
    return ConfigurationError(std::string(field) + " must be an exact boolean");
  });
}

[[nodiscard]] const JsonNumber &read_number(const JsonValue::Object &owner,
                                            std::string_view field) {
  return require_json_alternative<JsonNumber>(required(owner, field), [field] {
    return ConfigurationError(std::string(field) +
                              " must be an exact finite JSON number");
  });
}

[[nodiscard]] std::int32_t read_int32(const JsonValue::Object &owner,
                                      std::string_view field) {
  const JsonNumber &number = read_number(owner, field);
  if (number.lexeme.find_first_of(".eE") != std::string::npos) {
    throw ConfigurationError(std::string(field) +
                             " must be an exact signed 32-bit integer");
  }
  std::int32_t value = 0;
  const char *const lexeme_end = std::to_address(number.lexeme.end());
  const auto [end, error] =
      std::from_chars(number.lexeme.data(), lexeme_end, value);
  if (error != std::errc{} || end != lexeme_end) {
    throw ConfigurationError(std::string(field) +
                             " must be an exact signed 32-bit integer");
  }
  return value;
}

[[nodiscard]] LossIdentity parse_loss_identity(std::string_view value) {
  if (value == "mean_squared_error") {
    return LossIdentity::mean_squared_error;
  }
  if (value == "softmax_cross_entropy") {
    return LossIdentity::softmax_cross_entropy;
  }
  throw ConfigurationError("loss_identity is outside the closed registry");
}

[[nodiscard]] OptimizerVariant parse_optimizer_variant(std::string_view value) {
  if (value == "adamw32") {
    return OptimizerVariant::adamw32;
  }
  if (value == "hybrid_blockwise_adamw8bit") {
    return OptimizerVariant::hybrid_blockwise_adamw8bit;
  }
  throw ConfigurationError("optimizer_variant is outside the closed registry");
}

[[nodiscard]] NumericDataType parse_data_type(std::string_view value) {
  if (value == "fp16") {
    return NumericDataType::fp16;
  }
  if (value == "bf16") {
    return NumericDataType::bf16;
  }
  if (value == "fp32") {
    return NumericDataType::fp32;
  }
  if (value == "fp64") {
    return NumericDataType::fp64;
  }
  throw ConfigurationError(
      "execution data type is outside the closed registry");
}

[[nodiscard]] std::uint64_t parse_parameter_seed(std::string_view value) {
  if (value.size() != 18U || !value.starts_with("0x")) {
    throw ConfigurationError(
        "parameter_seed must be 0x plus 16 lowercase hex digits");
  }
  std::uint64_t result = 0U;
  for (const char character : value.substr(2U)) {
    std::uint64_t digit = 0U;
    if (character >= '0' && character <= '9') {
      digit = static_cast<std::uint64_t>(character - '0');
    } else if (character >= 'a' && character <= 'f') {
      digit = static_cast<std::uint64_t>(character - 'a') + 10U;
    } else {
      throw ConfigurationError(
          "parameter_seed must be 0x plus 16 lowercase hex digits");
    }
    result = (result << 4U) | digit;
  }
  return result;
}

[[nodiscard]] ModelConfiguration validate_model(const JsonValue &value) {
  const JsonValue::Object &fields =
      require_object(value, "model_configuration");
  require_exact_fields(fields, model_fields, "model_configuration");
  const std::int32_t block_count = read_int32(fields, "block_count");
  const std::int32_t input_width = read_int32(fields, "input_width");
  const std::int32_t intermediate_width =
      read_int32(fields, "intermediate_width");
  const std::int32_t model_width = read_int32(fields, "model_width");
  const bool output_bias = read_boolean(fields, "output_bias");
  const std::int32_t output_width = read_int32(fields, "output_width");
  const double rms_epsilon = read_number(fields, "rms_epsilon").value;
  return ModelConfiguration(input_width, model_width, intermediate_width,
                            block_count, output_width, output_bias,
                            rms_epsilon);
}

[[nodiscard]] std::optional<WorkloadConfiguration>
validate_workload(const JsonValue &value) {
  if (std::holds_alternative<std::nullptr_t>(value.storage)) {
    return std::nullopt;
  }
  const auto &fields = require_object(value, "workload_configuration");
  require_exact_fields(fields, workload_fields, "workload_configuration");
  std::optional<LossIdentity> loss;
  if (!std::holds_alternative<std::nullptr_t>(
          required(fields, "loss_identity").storage)) {
    loss = parse_loss_identity(read_string(fields, "loss_identity"));
  }
  return WorkloadConfiguration(read_int32(fields, "batch_size"), loss);
}

[[nodiscard]] std::optional<OptimizerConfiguration>
validate_optimizer(const JsonValue &value) {
  if (std::holds_alternative<std::nullptr_t>(value.storage)) {
    return std::nullopt;
  }
  const JsonValue::Object &fields =
      require_object(value, "optimizer_configuration");
  require_exact_fields(fields, training_optimizer_fields,
                       "training configuration");
  const double beta_one = read_number(fields, "beta_one").value;
  const double beta_two = read_number(fields, "beta_two").value;
  const double learning_rate = read_number(fields, "learning_rate").value;
  const double optimizer_epsilon =
      read_number(fields, "optimizer_epsilon").value;
  const OptimizerVariant optimizer_variant =
      parse_optimizer_variant(read_string(fields, "optimizer_variant"));
  const JsonValue::Object &variant_payload =
      require_object(required(fields, "variant_payload"), "variant_payload");
  if (!variant_payload.names.empty()) {
    throw ConfigurationError("variant_payload must be the empty closed record");
  }
  const double weight_decay = read_number(fields, "weight_decay").value;
  return OptimizerConfiguration(optimizer_variant, learning_rate, beta_one,
                                beta_two, optimizer_epsilon, weight_decay);
}

[[nodiscard]] ExecutionConfiguration
validate_execution(const JsonValue &value) {
  const JsonValue::Object &fields =
      require_object(value, "execution_configuration");
  require_exact_fields(fields, execution_fields, "execution_configuration");
  const NumericDataType accumulation_data_type =
      parse_data_type(read_string(fields, "accumulation_dtype"));
  std::string backend_id = read_string(fields, "backend_id");
  const NumericDataType compute_data_type =
      parse_data_type(read_string(fields, "compute_dtype"));
  std::string configuration_id = read_string(fields, "configuration_id");
  std::string device_id = read_string(fields, "device_id");
  std::string engine_id = read_string(fields, "engine_id");
  const NumericDataType master_data_type =
      parse_data_type(read_string(fields, "master_dtype"));
  std::string materialization_permission =
      read_string(fields, "materialization_permission");
  std::string provider_id = read_string(fields, "provider_id");
  const NumericDataType storage_data_type =
      parse_data_type(read_string(fields, "storage_dtype"));
  std::string target_id = read_string(fields, "target_id");
  return ExecutionConfiguration(
      ExecutionTarget{
          .engine_id = std::move(engine_id),
          .backend_id = std::move(backend_id),
          .provider_id = std::move(provider_id),
          .configuration_id = std::move(configuration_id),
          .target_id = std::move(target_id),
          .device_id = std::move(device_id),
      },
      ExecutionDataTypes{
          .master = master_data_type,
          .compute = compute_data_type,
          .accumulation = accumulation_data_type,
          .storage = storage_data_type,
      },
      std::move(materialization_permission));
}

} // namespace

ConfigurationRecord validate_configuration_document(const JsonValue &document) {
  const JsonValue::Object &fields = require_object(document, "configuration");
  if (read_string(fields, "contract_id") !=
      AdmittedConfiguration::contract_id) {
    throw ConfigurationError("configuration contract_id is unsupported");
  }
  require_exact_fields(fields, top_level_fields, "configuration");

  const ModelConfiguration model =
      validate_model(required(fields, "model_configuration"));
  const std::optional<WorkloadConfiguration> workload =
      validate_workload(required(fields, "workload_configuration"));
  const std::optional<OptimizerConfiguration> optimizer =
      validate_optimizer(required(fields, "optimizer_configuration"));
  ExecutionConfiguration execution =
      validate_execution(required(fields, "execution_configuration"));
  return ConfigurationRecord(model, workload, optimizer, std::move(execution));
}

std::uint64_t
validate_initialization_input_document(const JsonValue &document) {
  const auto &fields = require_object(document, "initialization_input");
  constexpr std::array<std::string_view, 1U> names{"parameter_seed"};
  require_exact_fields(fields, names, "initialization_input");
  return parse_parameter_seed(read_string(fields, "parameter_seed"));
}

} // namespace kamerton::configuration::detail
