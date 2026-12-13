#include "kamerton/configuration/configuration.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <utility>

#include "kamerton/configuration/checked_arithmetic.hpp"

namespace kamerton::configuration {
namespace {

constexpr std::int32_t maximum_block_count = 100'000'000;
constexpr std::uint64_t binary32_byte_count = 4U;

void require_positive_dimension(std::int32_t value, std::int32_t maximum,
                                std::string_view role) {
  if (value < 1 || value > maximum) {
    throw ConfigurationError(std::string(role) +
                             " is outside its closed positive range");
  }
}

[[nodiscard]] std::uint64_t checked_multiply(std::uint64_t left,
                                             std::uint64_t right,
                                             std::string_view role) {
  return checked_multiply_u64(left, right, [role] {
    return ConfigurationError(std::string(role) +
                              " overflows unsigned 64-bit arithmetic");
  });
}

[[nodiscard]] std::uint64_t checked_add(std::uint64_t left, std::uint64_t right,
                                        std::string_view role) {
  return checked_add_u64(left, right, [role] {
    return ConfigurationError(std::string(role) +
                              " overflows unsigned 64-bit arithmetic");
  });
}

void validate_parameter_inventory(const ModelConfiguration &value) {
  const auto input_width = value.input_width();
  const auto model_width = value.model_width();
  const auto intermediate_width = value.intermediate_width();
  const auto block_count = value.block_count();
  const auto output_width = value.output_width();
  const auto output_bias = value.output_bias();
  const auto model = static_cast<std::uint64_t>(model_width);
  const auto intermediate = static_cast<std::uint64_t>(intermediate_width);
  const auto blocks = static_cast<std::uint64_t>(block_count);
  const auto output = static_cast<std::uint64_t>(output_width);

  const std::uint64_t input_projection =
      checked_multiply(model, static_cast<std::uint64_t>(input_width),
                       "input projection scalar count");
  const std::uint64_t one_projection = checked_multiply(
      model, intermediate, "one block projection scalar count");
  const std::uint64_t one_block =
      checked_multiply(one_projection, 3U, "one block matrix scalar count");
  const std::uint64_t block_matrices =
      checked_multiply(one_block, blocks, "all block matrix scalar count");
  const std::uint64_t output_projection =
      checked_multiply(output, model, "output projection scalar count");
  const std::uint64_t normalization_scales =
      checked_multiply(model, blocks + 1U, "normalization scale scalar count");

  std::uint64_t total = checked_add(input_projection, block_matrices,
                                    "parameter count after block matrices");
  total = checked_add(total, output_projection,
                      "parameter count after output projection");
  total = checked_add(total, normalization_scales,
                      "parameter count after norm scales");
  total = checked_add(total, output_bias ? output : 0U,
                      "parameter count after output bias");
  static_cast<void>(checked_multiply(total, binary32_byte_count,
                                     "fp32 primary parameter byte count"));
}

enum class NumericDomain : std::uint8_t {
  positive,
  unit_interval,
  nonnegative,
};

[[nodiscard]] float materialize_binary32(double value, NumericDomain domain,
                                         std::string_view role) {
  if (!std::isfinite(value)) {
    throw ConfigurationError(std::string(role) +
                             " must be a finite binary64 number");
  }
  const float materialized = static_cast<float>(value);
  if (!std::isfinite(materialized)) {
    throw ConfigurationError(std::string(role) +
                             " must materialize as finite binary32");
  }
  if (std::bit_cast<std::uint32_t>(materialized) == 0x8000'0000U) {
    throw ConfigurationError(std::string(role) +
                             " must not materialize as negative zero");
  }

  bool valid = materialized >= 0.0F;
  if (domain == NumericDomain::positive) {
    valid = materialized > 0.0F;
  } else if (domain == NumericDomain::unit_interval) {
    valid = materialized >= 0.0F && materialized < 1.0F;
  }
  if (!valid) {
    throw ConfigurationError(std::string(role) +
                             " is outside its closed numeric domain");
  }
  return materialized;
}

[[nodiscard]] bool is_lower_ascii(char value) noexcept {
  return value >= 'a' && value <= 'z';
}

[[nodiscard]] bool is_identifier_character(char value) noexcept {
  return is_lower_ascii(value) || (value >= '0' && value <= '9') ||
         value == '_';
}

[[nodiscard]] bool is_identifier(std::string_view value) {
  if (value.empty() || !is_lower_ascii(value.front())) {
    return false;
  }
  bool follows_separator = false;
  for (std::size_t index = 1U; index < value.size(); ++index) {
    const char character = value[index];
    if (is_identifier_character(character)) {
      follows_separator = false;
    } else if ((character == '.' || character == '-') && !follows_separator) {
      follows_separator = true;
    } else {
      return false;
    }
  }
  return !follows_separator;
}

} // namespace

std::string_view identifier(LossIdentity value) {
  switch (value) {
  case LossIdentity::mean_squared_error:
    return "mean_squared_error";
  case LossIdentity::softmax_cross_entropy:
    return "softmax_cross_entropy";
  }
  throw ConfigurationError("loss identity is outside the closed registry");
}

std::string_view identifier(OptimizerVariant value) {
  switch (value) {
  case OptimizerVariant::adamw32:
    return "adamw32";
  case OptimizerVariant::hybrid_blockwise_adamw8bit:
    return "hybrid_blockwise_adamw8bit";
  }
  throw ConfigurationError("optimizer variant is outside the closed registry");
}

std::string_view identifier(NumericDataType value) {
  switch (value) {
  case NumericDataType::fp16:
    return "fp16";
  case NumericDataType::bf16:
    return "bf16";
  case NumericDataType::fp32:
    return "fp32";
  case NumericDataType::fp64:
    return "fp64";
  }
  throw ConfigurationError("numeric data type is outside the closed registry");
}

ModelConfiguration::ModelConfiguration(std::int32_t input_width,
                                       std::int32_t model_width,
                                       std::int32_t intermediate_width,
                                       std::int32_t block_count,
                                       std::int32_t output_width,
                                       bool output_bias, double rms_epsilon)
    : input_width_(input_width), model_width_(model_width),
      intermediate_width_(intermediate_width), block_count_(block_count),
      output_width_(output_width), output_bias_(output_bias),
      rms_epsilon_(rms_epsilon) {
  require_positive_dimension(
      input_width, std::numeric_limits<std::int32_t>::max(), "input_width");
  require_positive_dimension(
      model_width, std::numeric_limits<std::int32_t>::max(), "model_width");
  require_positive_dimension(intermediate_width,
                             std::numeric_limits<std::int32_t>::max(),
                             "intermediate_width");
  require_positive_dimension(block_count, maximum_block_count, "block_count");
  require_positive_dimension(
      output_width, std::numeric_limits<std::int32_t>::max(), "output_width");
  if (!std::isfinite(rms_epsilon) || rms_epsilon <= 0.0) {
    throw ConfigurationError(
        "rms_epsilon must be finite and greater than zero");
  }
  validate_parameter_inventory(*this);
}

WorkloadConfiguration::WorkloadConfiguration(
    std::int32_t batch_size, std::optional<LossIdentity> loss_identity)
    : batch_size_(batch_size), loss_identity_(loss_identity) {
  require_positive_dimension(
      batch_size, std::numeric_limits<std::int32_t>::max(), "batch_size");
  if (loss_identity.has_value()) {
    static_cast<void>(identifier(*loss_identity));
  }
}

AuthenticatedInitializationInput::AuthenticatedInitializationInput(
    std::uint64_t parameter_seed, std::string sha256)
    : parameter_seed_(parameter_seed), sha256_(std::move(sha256)) {}

OptimizerConfiguration::OptimizerConfiguration(
    OptimizerVariant optimizer_variant, double learning_rate, double beta_one,
    double beta_two, double optimizer_epsilon, double weight_decay)
    : optimizer_variant_(optimizer_variant),
      learning_rate_(materialize_binary32(
          learning_rate, NumericDomain::positive, "learning_rate")),
      beta_one_(materialize_binary32(beta_one, NumericDomain::unit_interval,
                                     "beta_one")),
      beta_two_(materialize_binary32(beta_two, NumericDomain::unit_interval,
                                     "beta_two")),
      optimizer_epsilon_(materialize_binary32(
          optimizer_epsilon, NumericDomain::positive, "optimizer_epsilon")),
      weight_decay_(materialize_binary32(
          weight_decay, NumericDomain::nonnegative, "weight_decay")) {
  static_cast<void>(identifier(optimizer_variant));
  const float decay_fraction = static_cast<float>(
      static_cast<double>(learning_rate_) * static_cast<double>(weight_decay_));
  if (!std::isfinite(decay_fraction) || decay_fraction >= 1.0F) {
    throw ConfigurationError(
        "learning_rate times weight_decay must materialize below one");
  }
}

ExecutionConfiguration::ExecutionConfiguration(
    ExecutionTarget target, ExecutionDataTypes data_types,
    std::string materialization_permission)
    : target_(std::move(target)), data_types_(data_types),
      materialization_permission_(std::move(materialization_permission)) {
  const std::pair<std::string_view, std::string_view> identifiers[]{
      {target_.engine_id, "engine_id"},
      {target_.backend_id, "backend_id"},
      {target_.provider_id, "provider_id"},
      {target_.configuration_id, "configuration_id"},
      {target_.target_id, "target_id"},
      {target_.device_id, "device_id"},
      {materialization_permission_, "materialization_permission"},
  };
  for (const auto &[value, role] : identifiers) {
    if (!is_identifier(value)) {
      throw ConfigurationError(std::string(role) +
                               " must be a registered ASCII identifier");
    }
  }
  static_cast<void>(identifier(data_types_.master));
  static_cast<void>(identifier(data_types_.compute));
  static_cast<void>(identifier(data_types_.accumulation));
  static_cast<void>(identifier(data_types_.storage));
  if (data_types_.master == NumericDataType::fp16 ||
      data_types_.compute == NumericDataType::fp16 ||
      data_types_.accumulation == NumericDataType::fp16 ||
      data_types_.storage == NumericDataType::fp16) {
    throw TrainingRecipeDataTypeError("fp16_not_in_training_recipe");
  }
  if (data_types_.master != NumericDataType::fp32) {
    throw ConfigurationError("master_dtype must be fp32");
  }
  if (data_types_.compute == NumericDataType::fp64 ||
      data_types_.storage == NumericDataType::fp64) {
    throw ConfigurationError("compute and storage data types cannot be fp64");
  }
  if (data_types_.accumulation != NumericDataType::fp32 &&
      data_types_.accumulation != NumericDataType::fp64) {
    throw ConfigurationError("accumulation_dtype must be fp32 or fp64");
  }
}

ConfigurationRecord::ConfigurationRecord(
    ModelConfiguration model_configuration,
    std::optional<WorkloadConfiguration> workload_configuration,
    std::optional<OptimizerConfiguration> optimizer_configuration,
    ExecutionConfiguration execution_configuration)
    : model_configuration_(model_configuration),
      workload_configuration_(workload_configuration),
      optimizer_configuration_(optimizer_configuration),
      execution_configuration_(std::move(execution_configuration)) {}

} // namespace kamerton::configuration
