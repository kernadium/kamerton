#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "kamerton/configuration/configuration.hpp"
#include "kamerton/configuration/parameter_shape_plan.hpp"

namespace kamerton::configuration {

enum class InitializationTensorRole : std::uint8_t {
  parameters,
  optimizer_state,
};

/** The fixed TensorPack branch of an ordinary six-field ArtifactReference. */
class InitializationTensorReference final {
public:
  InitializationTensorReference(InitializationTensorRole role, std::string path,
                                std::uint64_t byte_count, std::string sha256);
  [[nodiscard]] InitializationTensorRole role() const noexcept { return role_; }
  [[nodiscard]] std::string_view name() const noexcept;
  [[nodiscard]] const std::string &path() const noexcept { return path_; }
  [[nodiscard]] std::uint64_t byte_count() const noexcept {
    return byte_count_;
  }
  [[nodiscard]] const std::string &sha256() const noexcept { return sha256_; }

private:
  InitializationTensorRole role_;
  std::string path_;
  std::uint64_t byte_count_;
  std::string sha256_;
};

/** Authenticated ordinary lineage; never a golden event or a reconstructed
 * seed. */
class AuthenticatedInitializationRecord final {
public:
  static constexpr std::string_view contract_id = "kamerton:initialization:1.0";
  [[nodiscard]] const std::string &model_sha256() const noexcept {
    return model_sha256_;
  }
  [[nodiscard]] std::uint64_t parameter_seed() const noexcept {
    return parameter_seed_;
  }
  [[nodiscard]] std::string parameter_seed_identity() const;
  [[nodiscard]] const InitializationTensorReference &
  parameter_tensorpack() const noexcept {
    return parameters_;
  }
  [[nodiscard]] const std::optional<InitializationTensorReference> &
  initial_state_tensorpack() const noexcept {
    return initial_state_;
  }
  [[nodiscard]] const std::string &parameter_generation_id() const noexcept {
    return parameter_generation_;
  }
  [[nodiscard]] const std::vector<std::byte> &canonical_bytes() const noexcept {
    return bytes_;
  }
  [[nodiscard]] const std::string &sha256() const noexcept { return sha256_; }

private:
  friend AuthenticatedInitializationRecord make_initialization_record(
      const ModelConfiguration &model,
      const AuthenticatedInitializationInput &initialization,
      InitializationTensorReference parameters,
      std::string parameter_generation,
      std::optional<InitializationTensorReference> initial_state);
  friend AuthenticatedInitializationRecord
  parse_initialization_record(std::span<const std::byte> bytes,
                              std::uint64_t expected_byte_count,
                              std::string_view expected_sha256);
  AuthenticatedInitializationRecord(
      std::string model_sha256, std::uint64_t parameter_seed,
      InitializationTensorReference parameters,
      std::string parameter_generation,
      std::optional<InitializationTensorReference> initial_state);
  std::string model_sha256_;
  std::uint64_t parameter_seed_;
  InitializationTensorReference parameters_;
  std::string parameter_generation_;
  std::optional<InitializationTensorReference> initial_state_;
  std::vector<std::byte> bytes_;
  std::string sha256_;
};

[[nodiscard]] AuthenticatedInitializationRecord make_initialization_record(
    const ModelConfiguration &model,
    const AuthenticatedInitializationInput &initialization,
    InitializationTensorReference parameters, std::string parameter_generation,
    std::optional<InitializationTensorReference> initial_state);
[[nodiscard]] AuthenticatedInitializationRecord
parse_initialization_record(std::span<const std::byte> bytes,
                            std::uint64_t expected_byte_count,
                            std::string_view expected_sha256);

/** The unique canonical initialization input represented by authenticated
 * lineage, not a model-owned or caller-invented seed.
 */
[[nodiscard]] AuthenticatedInitializationInput initialization_input_from_record(
    const AuthenticatedInitializationRecord &record);

[[nodiscard]] std::string format_parameter_seed(std::uint64_t parameter_seed);
[[nodiscard]] std::vector<std::byte> ascii_bytes(std::string_view text);

/** Derive the GRAPH-001 initialization scale for one matrix
 * parameter role using caller-supplied strict scalar math primitives. */
template <typename ErrorType, auto MismatchCode, typename InverseSquareRoot,
          typename MultiplyPositiveNormal>
[[nodiscard]] float
matrix_parameter_scale(const ModelConfiguration &model_configuration,
                       GraphParameterRole role,
                       const InverseSquareRoot &inverse_square_root,
                       const MultiplyPositiveNormal &multiply_positive_normal) {
  using enum GraphParameterRole;
  switch (role) {
  case input_projection_weight:
    return inverse_square_root(model_configuration.input_width());
  case block_up_projection_weight:
  case block_gate_projection_weight:
  case output_projection_weight:
    return inverse_square_root(model_configuration.model_width());
  case block_down_projection_weight:
    return multiply_positive_normal(
        inverse_square_root(model_configuration.intermediate_width()),
        inverse_square_root(model_configuration.block_count()));
  case block_normalization_scale:
  case final_normalization_scale:
  case output_projection_bias:
    throw ErrorType(MismatchCode,
                    "nonmatrix parameter was assigned a matrix scale");
  }
  throw ErrorType(MismatchCode, "parameter role is outside GRAPH-001");
}

/** Dispatch one GRAPH-001 parameter descriptor to its matrix sampler, ones
 * normalization scale, or zero bias vector while advancing `matrix_ordinal`. */
template <typename ErrorType, auto MismatchCode, typename NativeExtent,
          typename MatrixValues>
[[nodiscard]] std::vector<float> initial_parameter_values(
    const ParameterShapeDescriptor &descriptor, std::uint64_t &matrix_ordinal,
    const NativeExtent &native_extent, const MatrixValues &matrix_values) {
  const std::size_t element_count =
      native_extent(descriptor.shape().checked_element_count());
  switch (descriptor.kind()) {
  case ParameterKind::matrix_weight: {
    std::vector<float> values = matrix_values(descriptor, matrix_ordinal);
    ++matrix_ordinal;
    return values;
  }
  case ParameterKind::normalization_scale:
    return std::vector<float>(element_count, 1.0F);
  case ParameterKind::bias:
    return std::vector<float>(element_count, 0.0F);
  }
  throw ErrorType(MismatchCode, "parameter kind is outside GRAPH-001");
}

} // namespace kamerton::configuration
