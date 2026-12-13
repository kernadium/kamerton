#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace kamerton::configuration {

class ConfigurationError : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

/** Training-recipe exclusion, distinct from a capability refusal. */
class TrainingRecipeDataTypeError final : public ConfigurationError {
public:
  using ConfigurationError::ConfigurationError;
};

enum class LossIdentity : std::uint8_t {
  mean_squared_error,
  softmax_cross_entropy,
};

enum class OptimizerVariant : std::uint8_t {
  adamw32,
  hybrid_blockwise_adamw8bit,
};

enum class NumericDataType : std::uint8_t {
  fp16,
  bf16,
  fp32,
  fp64,
};

[[nodiscard]] std::string_view identifier(LossIdentity value);
[[nodiscard]] std::string_view identifier(OptimizerVariant value);
[[nodiscard]] std::string_view identifier(NumericDataType value);

class ModelConfiguration final {
public:
  ModelConfiguration(std::int32_t input_width, std::int32_t model_width,
                     std::int32_t intermediate_width, std::int32_t block_count,
                     std::int32_t output_width, bool output_bias,
                     double rms_epsilon);

  [[nodiscard]] std::int32_t input_width() const noexcept {
    return input_width_;
  }
  [[nodiscard]] std::int32_t model_width() const noexcept {
    return model_width_;
  }
  [[nodiscard]] std::int32_t intermediate_width() const noexcept {
    return intermediate_width_;
  }
  [[nodiscard]] std::int32_t block_count() const noexcept {
    return block_count_;
  }
  [[nodiscard]] std::int32_t output_width() const noexcept {
    return output_width_;
  }
  [[nodiscard]] bool output_bias() const noexcept { return output_bias_; }
  [[nodiscard]] double rms_epsilon() const noexcept { return rms_epsilon_; }

  friend bool operator==(const ModelConfiguration &,
                         const ModelConfiguration &) = default;

private:
  std::int32_t input_width_;
  std::int32_t model_width_;
  std::int32_t intermediate_width_;
  std::int32_t block_count_;
  std::int32_t output_width_;
  bool output_bias_;
  double rms_epsilon_;
};

class WorkloadConfiguration final {
public:
  WorkloadConfiguration(std::int32_t batch_size,
                        std::optional<LossIdentity> loss_identity);

  [[nodiscard]] std::int32_t batch_size() const noexcept { return batch_size_; }
  [[nodiscard]] std::optional<LossIdentity> loss_identity() const noexcept {
    return loss_identity_;
  }

private:
  std::int32_t batch_size_;
  std::optional<LossIdentity> loss_identity_;
};

/** Request-local seed from authenticated, closed initialization_input bytes. */
class AuthenticatedInitializationInput final {
public:
  [[nodiscard]] std::uint64_t parameter_seed() const noexcept {
    return parameter_seed_;
  }
  [[nodiscard]] const std::string &sha256() const noexcept { return sha256_; }

private:
  friend AuthenticatedInitializationInput
  parse_initialization_input(std::span<const std::byte> bytes,
                             std::uint64_t expected_byte_count,
                             std::string_view expected_sha256);
  AuthenticatedInitializationInput(std::uint64_t parameter_seed,
                                   std::string sha256);
  std::uint64_t parameter_seed_;
  std::string sha256_;
};

class OptimizerConfiguration final {
public:
  OptimizerConfiguration(OptimizerVariant optimizer_variant,
                         double learning_rate, double beta_one, double beta_two,
                         double optimizer_epsilon, double weight_decay);

  [[nodiscard]] OptimizerVariant optimizer_variant() const noexcept {
    return optimizer_variant_;
  }
  [[nodiscard]] float learning_rate() const noexcept { return learning_rate_; }
  [[nodiscard]] float beta_one() const noexcept { return beta_one_; }
  [[nodiscard]] float beta_two() const noexcept { return beta_two_; }
  [[nodiscard]] float optimizer_epsilon() const noexcept {
    return optimizer_epsilon_;
  }
  [[nodiscard]] float weight_decay() const noexcept { return weight_decay_; }

private:
  OptimizerVariant optimizer_variant_;
  float learning_rate_;
  float beta_one_;
  float beta_two_;
  float optimizer_epsilon_;
  float weight_decay_;
};

struct ExecutionTarget final {
  std::string engine_id;
  std::string backend_id;
  std::string provider_id;
  std::string configuration_id;
  std::string target_id;
  std::string device_id;

  friend bool operator==(const ExecutionTarget &,
                         const ExecutionTarget &) = default;
};

struct ExecutionDataTypes final {
  NumericDataType master;
  NumericDataType compute;
  NumericDataType accumulation;
  NumericDataType storage;
};

class ExecutionConfiguration final {
public:
  ExecutionConfiguration(ExecutionTarget target, ExecutionDataTypes data_types,
                         std::string materialization_permission);

  [[nodiscard]] const ExecutionTarget &target() const noexcept {
    return target_;
  }
  [[nodiscard]] const ExecutionDataTypes &data_types() const noexcept {
    return data_types_;
  }
  [[nodiscard]] const std::string &materialization_permission() const noexcept {
    return materialization_permission_;
  }

private:
  ExecutionTarget target_;
  ExecutionDataTypes data_types_;
  std::string materialization_permission_;
};

class ConfigurationRecord final {
public:
  ConfigurationRecord(
      ModelConfiguration model_configuration,
      std::optional<WorkloadConfiguration> workload_configuration,
      std::optional<OptimizerConfiguration> optimizer_configuration,
      ExecutionConfiguration execution_configuration);

  [[nodiscard]] const ModelConfiguration &model_configuration() const noexcept {
    return model_configuration_;
  }
  [[nodiscard]] const std::optional<OptimizerConfiguration> &
  optimizer_configuration() const noexcept {
    return optimizer_configuration_;
  }
  [[nodiscard]] const std::optional<WorkloadConfiguration> &
  workload_configuration() const noexcept {
    return workload_configuration_;
  }
  [[nodiscard]] const ExecutionConfiguration &
  execution_configuration() const noexcept {
    return execution_configuration_;
  }

private:
  ModelConfiguration model_configuration_;
  std::optional<WorkloadConfiguration> workload_configuration_;
  std::optional<OptimizerConfiguration> optimizer_configuration_;
  ExecutionConfiguration execution_configuration_;
};

class AdmittedConfiguration;

class ParsedConfiguration final {
public:
  ParsedConfiguration(const ParsedConfiguration &) = default;
  ParsedConfiguration(ParsedConfiguration &&) noexcept = default;
  ParsedConfiguration &operator=(const ParsedConfiguration &) = default;
  ParsedConfiguration &operator=(ParsedConfiguration &&) noexcept = default;
  ~ParsedConfiguration() = default;

private:
  friend ParsedConfiguration
  parse_configuration(std::span<const std::byte> bytes,
                      std::uint64_t expected_byte_count,
                      std::string_view expected_sha256);
  friend AdmittedConfiguration
  validate_configuration(ParsedConfiguration parsed_configuration);

  ParsedConfiguration(std::vector<std::byte> canonical_bytes,
                      std::string configuration_sha256);

  std::vector<std::byte> canonical_bytes_;
  std::string configuration_sha256_;
};

class AdmittedConfiguration final {
public:
  static constexpr std::string_view contract_id = "kamerton:configuration:1.0";

  [[nodiscard]] std::uint64_t byte_count() const noexcept {
    return static_cast<std::uint64_t>(canonical_bytes_.size());
  }
  [[nodiscard]] const std::string &configuration_sha256() const noexcept {
    return configuration_sha256_;
  }
  [[nodiscard]] const ModelConfiguration &model_configuration() const noexcept {
    return record_.model_configuration();
  }
  [[nodiscard]] const std::optional<OptimizerConfiguration> &
  optimizer_configuration() const noexcept {
    return record_.optimizer_configuration();
  }
  [[nodiscard]] const std::optional<WorkloadConfiguration> &
  workload_configuration() const noexcept {
    return record_.workload_configuration();
  }
  [[nodiscard]] const ExecutionConfiguration &
  execution_configuration() const noexcept {
    return record_.execution_configuration();
  }

private:
  friend AdmittedConfiguration
  validate_configuration(ParsedConfiguration parsed_configuration);
  friend std::vector<std::byte>
  serialize_configuration(const AdmittedConfiguration &configuration);

  AdmittedConfiguration(ConfigurationRecord record,
                        std::vector<std::byte> canonical_bytes,
                        std::string configuration_sha256);

  ConfigurationRecord record_;
  std::vector<std::byte> canonical_bytes_;
  std::string configuration_sha256_;
};

/** Authenticates and strictly parses one canonical configuration document. */
[[nodiscard]] ParsedConfiguration
parse_configuration(std::span<const std::byte> bytes,
                    std::uint64_t expected_byte_count,
                    std::string_view expected_sha256);

/** Constructs one immutable validated record from a parser-owned value. */
[[nodiscard]] AdmittedConfiguration
validate_configuration(ParsedConfiguration parsed_configuration);

/** Reproduces the authenticated canonical configuration bytes. */
[[nodiscard]] std::vector<std::byte>
serialize_configuration(const AdmittedConfiguration &configuration);

/** Closed NAMESPACE-001 model projection; excludes all workload and run inputs.
 */
[[nodiscard]] std::string model_sha256(const ModelConfiguration &model);

[[nodiscard]] AuthenticatedInitializationInput
parse_initialization_input(std::span<const std::byte> bytes,
                           std::uint64_t expected_byte_count,
                           std::string_view expected_sha256);

} // namespace kamerton::configuration
