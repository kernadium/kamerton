#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "kamerton/configuration/configuration.hpp"
#include "kamerton/configuration/optimizer_state_compatibility.hpp"
#include "kamerton/configuration/tensor_shape.hpp"
#include "kamerton/dtypes/tensor.hpp"
#include "kamerton/hip/engine/parameter_registry.hpp"

namespace kamerton::hip::optimizer {
namespace detail {
class OptimizerStateAccess;
}

enum class OptimizerErrorCode : std::uint8_t {
  invalid_state,
  inventory_mismatch,
  parameter_generation_mismatch,
  update_count_overflow,
  nonfinite_value,
  artifact_mismatch,
  incompatible_configuration,
  tensorpack_refused,
  q8_codebook_authentication_failed,
  invalid_freeze_selection,
  invalid_reset_request,
  allocation_failed,
  extent_unrepresentable,
};

class OptimizerError final : public std::runtime_error {
public:
  OptimizerError(OptimizerErrorCode code, const std::string &message)
      : std::runtime_error(message), code_(code) {}

  [[nodiscard]] OptimizerErrorCode code() const noexcept { return code_; }

private:
  OptimizerErrorCode code_;
};

enum class OptimizerMomentKind : std::uint8_t {
  first,
  second,
};

/** Authenticated tensor-local q8 codes and positive binary32 block scales. */
class Q8MomentStorage final {
public:
  [[nodiscard]] std::span<const std::uint8_t> moment_code() const & noexcept {
    return moment_code_;
  }
  [[nodiscard]] std::span<const std::uint8_t> moment_code() const && = delete;
  [[nodiscard]] std::span<const float> moment_scale() const & noexcept {
    return moment_scale_;
  }
  [[nodiscard]] std::span<const float> moment_scale() const && = delete;
  [[nodiscard]] const configuration::TensorShape &shape() const & noexcept {
    return shape_;
  }
  [[nodiscard]] const configuration::TensorShape &shape() const && = delete;

private:
  friend class detail::OptimizerStateAccess;
  Q8MomentStorage(std::vector<std::uint8_t> moment_code,
                  std::vector<float> moment_scale,
                  configuration::TensorShape shape);

  std::vector<std::uint8_t> moment_code_;
  std::vector<float> moment_scale_;
  configuration::TensorShape shape_;
};

using OptimizerMomentStorage =
    std::variant<dtypes::OwnedTensor<float>, Q8MomentStorage>;

/** Both stored moments for one parameter in GRAPH-001 order. */
class OptimizerParameterState final {
public:
  [[nodiscard]] const std::string &canonical_name() const & noexcept {
    return canonical_name_;
  }
  [[nodiscard]] const std::string &canonical_name() const && = delete;
  [[nodiscard]] const OptimizerMomentStorage &first_moment() const & noexcept {
    return first_moment_;
  }
  [[nodiscard]] const OptimizerMomentStorage &first_moment() const && = delete;
  [[nodiscard]] const OptimizerMomentStorage &second_moment() const & noexcept {
    return second_moment_;
  }
  [[nodiscard]] const OptimizerMomentStorage &second_moment() const && = delete;

private:
  friend class detail::OptimizerStateAccess;
  OptimizerParameterState(std::string canonical_name,
                          OptimizerMomentStorage first_moment,
                          OptimizerMomentStorage second_moment);

  std::string canonical_name_;
  OptimizerMomentStorage first_moment_;
  OptimizerMomentStorage second_moment_;
};

/** Dense per-cohort repeated-beta products plus the root apply receipt. */
class UpdateCohortAgeState final {
public:
  [[nodiscard]] std::span<const float> first_beta_product() const & noexcept {
    return first_beta_product_;
  }
  [[nodiscard]] std::span<const float> first_beta_product() const && = delete;
  [[nodiscard]] std::span<const float> second_beta_product() const & noexcept {
    return second_beta_product_;
  }
  [[nodiscard]] std::span<const float> second_beta_product() const && = delete;
  [[nodiscard]] std::uint64_t update_count() const noexcept {
    return update_count_;
  }

private:
  friend class detail::OptimizerStateAccess;
  UpdateCohortAgeState(std::vector<float> first_beta_product,
                       std::vector<float> second_beta_product,
                       std::uint64_t update_count);

  std::vector<float> first_beta_product_;
  std::vector<float> second_beta_product_;
  std::uint64_t update_count_;
};

/** Complete immutable tagged optimizer state bound to one parameter generation.
 */
class OptimizerState final {
public:
  [[nodiscard]] const std::string &configuration_sha256() const noexcept {
    return configuration_sha256_;
  }
  [[nodiscard]] const configuration::OptimizerStateCompatibility &
  compatibility() const noexcept {
    return compatibility_;
  }
  [[nodiscard]] configuration::OptimizerVariant optimizer_variant() const {
    return optimizer_variant_;
  }
  [[nodiscard]] std::span<const OptimizerParameterState>
  parameter_states() const & noexcept {
    return parameter_states_;
  }
  [[nodiscard]] std::span<const OptimizerParameterState>
  parameter_states() const && = delete;
  [[nodiscard]] const UpdateCohortAgeState &cohort_ages() const & noexcept {
    return cohort_ages_;
  }
  [[nodiscard]] const UpdateCohortAgeState &cohort_ages() const && = delete;
  [[nodiscard]] const engine::ParameterGenerationIdentity &
  parameter_generation_identity() const & noexcept {
    return parameter_generation_identity_;
  }
  [[nodiscard]] const engine::ParameterGenerationIdentity &
  parameter_generation_identity() const && = delete;

private:
  friend class detail::OptimizerStateAccess;
  OptimizerState(
      configuration::OptimizerVariant optimizer_variant,
      std::vector<OptimizerParameterState> parameter_states,
      UpdateCohortAgeState cohort_ages,
      engine::ParameterGenerationIdentity parameter_generation_identity,
      std::string configuration_sha256,
      configuration::OptimizerStateCompatibility compatibility);

  configuration::OptimizerVariant optimizer_variant_;
  std::vector<OptimizerParameterState> parameter_states_;
  UpdateCohortAgeState cohort_ages_;
  engine::ParameterGenerationIdentity parameter_generation_identity_;
  std::string configuration_sha256_;
  configuration::OptimizerStateCompatibility compatibility_;
};

[[nodiscard]] OptimizerState
create_state(const configuration::AdmittedConfiguration &configuration,
             const engine::ParameterRegistry &parameter_registry);

} // namespace kamerton::hip::optimizer
