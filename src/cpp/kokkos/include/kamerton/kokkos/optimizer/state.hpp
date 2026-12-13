#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "kamerton/contracts/tensor_view_descriptor.hpp"
#include "kamerton/contracts/training_transaction.hpp"
#include "kamerton/kokkos/configuration/model_configuration.hpp"
#include "kamerton/kokkos/engine/parameter_registry.hpp"

namespace kamerton::kokkos::optimizer {
namespace detail {
class OptimizerDeviceStorage;
struct OptimizerDeviceViewAccess;
class OptimizerStateBuilder;
} // namespace detail

enum class OptimizerErrorCode : std::uint8_t {
  invalid_state,
  inventory_mismatch,
  parameter_generation_mismatch,
  update_count_overflow,
  nonfinite_value,
  unsupported_variant,
  invalid_freeze_selection,
  allocation_failed,
  extent_unrepresentable,
  runtime_failure,
  artifact_mismatch,
  tensorpack_refused,
  invalid_configuration,
  invalid_reset_request,
};

[[nodiscard]] std::string_view identifier(OptimizerErrorCode code);

class OptimizerError final : public std::runtime_error {
public:
  OptimizerError(OptimizerErrorCode code, std::string_view message);

  [[nodiscard]] OptimizerErrorCode code() const noexcept { return code_; }

private:
  OptimizerErrorCode code_;
};

/** An authenticated optimizer-owned view with an opaque adapter lifetime. */
class OptimizerTensorView final {
public:
  OptimizerTensorView(const OptimizerTensorView &) noexcept = default;
  OptimizerTensorView &
  operator=(const OptimizerTensorView &) noexcept = default;
  OptimizerTensorView(OptimizerTensorView &&) noexcept = default;
  OptimizerTensorView &operator=(OptimizerTensorView &&) noexcept = default;
  ~OptimizerTensorView() = default;

  [[nodiscard]] const contracts::TensorViewDescriptor &
  descriptor() const & noexcept {
    return descriptor_;
  }
  [[nodiscard]] const contracts::TensorViewDescriptor &
  descriptor() const && = delete;

private:
  friend struct detail::OptimizerDeviceViewAccess;
  OptimizerTensorView(
      std::shared_ptr<const detail::OptimizerDeviceStorage> storage,
      contracts::TensorViewDescriptor descriptor);

  std::shared_ptr<const detail::OptimizerDeviceStorage> storage_;
  contracts::TensorViewDescriptor descriptor_;
};

enum class OptimizerMomentKind : std::uint8_t {
  first,
  second,
};

/** Authenticated tensor-local q8 codes and resident fp32 block scales. */
class Q8MomentStorage final {
public:
  Q8MomentStorage(const Q8MomentStorage &) noexcept = default;
  Q8MomentStorage &operator=(const Q8MomentStorage &) noexcept = default;
  Q8MomentStorage(Q8MomentStorage &&) noexcept = default;
  Q8MomentStorage &operator=(Q8MomentStorage &&) noexcept = default;
  ~Q8MomentStorage() = default;

  [[nodiscard]] const OptimizerTensorView &moment_code() const & noexcept {
    return moment_code_;
  }
  [[nodiscard]] const OptimizerTensorView &moment_code() const && = delete;
  [[nodiscard]] const OptimizerTensorView &moment_scale() const & noexcept {
    return moment_scale_;
  }
  [[nodiscard]] const OptimizerTensorView &moment_scale() const && = delete;
  [[nodiscard]] const ::kamerton::configuration::TensorShape &
  shape() const & noexcept {
    return shape_;
  }
  [[nodiscard]] const ::kamerton::configuration::TensorShape &
  shape() const && = delete;
  [[nodiscard]] std::uint64_t block_count() const noexcept {
    return moment_scale_.descriptor().shape().dimension(0U);
  }

private:
  friend class detail::OptimizerStateBuilder;
  friend struct detail::OptimizerDeviceViewAccess;
  Q8MomentStorage(OptimizerTensorView moment_code,
                  OptimizerTensorView moment_scale,
                  ::kamerton::configuration::TensorShape shape);

  OptimizerTensorView moment_code_;
  OptimizerTensorView moment_scale_;
  ::kamerton::configuration::TensorShape shape_;
};

using OptimizerMomentStorage =
    std::variant<OptimizerTensorView, Q8MomentStorage>;

/** Both fresh device-resident stored moments for one graph parameter. */
class OptimizerParameterState final {
public:
  OptimizerParameterState(const OptimizerParameterState &) = delete;
  OptimizerParameterState &operator=(const OptimizerParameterState &) = delete;
  OptimizerParameterState(OptimizerParameterState &&) noexcept = default;
  OptimizerParameterState &
  operator=(OptimizerParameterState &&) noexcept = default;
  ~OptimizerParameterState() = default;

  [[nodiscard]] const std::string &canonical_name() const & noexcept {
    return canonical_name_;
  }
  [[nodiscard]] const std::string &canonical_name() const && = delete;
  [[nodiscard]] const ::kamerton::configuration::TensorShape &
  shape() const & noexcept {
    return shape_;
  }
  [[nodiscard]] const ::kamerton::configuration::TensorShape &
  shape() const && = delete;
  [[nodiscard]] bool uses_blockwise_q8() const noexcept {
    return std::holds_alternative<Q8MomentStorage>(first_moment_storage_);
  }
  [[nodiscard]] const OptimizerMomentStorage &
  first_moment_storage() const & noexcept {
    return first_moment_storage_;
  }
  [[nodiscard]] const OptimizerMomentStorage &
  first_moment_storage() const && = delete;
  [[nodiscard]] const OptimizerMomentStorage &
  second_moment_storage() const & noexcept {
    return second_moment_storage_;
  }
  [[nodiscard]] const OptimizerMomentStorage &
  second_moment_storage() const && = delete;
  /** Binary32 view for an fp32-backed moment; q8 storage refuses. */
  [[nodiscard]] const OptimizerTensorView &first_moment() const &;
  [[nodiscard]] const OptimizerTensorView &first_moment() const && = delete;
  [[nodiscard]] const OptimizerTensorView &second_moment() const &;
  [[nodiscard]] const OptimizerTensorView &second_moment() const && = delete;

private:
  friend class detail::OptimizerStateBuilder;
  OptimizerParameterState(std::string canonical_name,
                          ::kamerton::configuration::TensorShape shape,
                          OptimizerMomentStorage first_moment,
                          OptimizerMomentStorage second_moment);

  std::string canonical_name_;
  ::kamerton::configuration::TensorShape shape_;
  OptimizerMomentStorage first_moment_storage_;
  OptimizerMomentStorage second_moment_storage_;
};

/** Dense resident repeated-beta products plus the host-owned root receipt. */
class UpdateCohortAgeState final {
public:
  UpdateCohortAgeState(const UpdateCohortAgeState &) = delete;
  UpdateCohortAgeState &operator=(const UpdateCohortAgeState &) = delete;
  UpdateCohortAgeState(UpdateCohortAgeState &&) noexcept = default;
  UpdateCohortAgeState &operator=(UpdateCohortAgeState &&) noexcept = default;
  ~UpdateCohortAgeState() = default;

  [[nodiscard]] const OptimizerTensorView &
  first_beta_product() const & noexcept {
    return first_beta_product_;
  }
  [[nodiscard]] const OptimizerTensorView &
  first_beta_product() const && = delete;
  [[nodiscard]] const OptimizerTensorView &
  second_beta_product() const & noexcept {
    return second_beta_product_;
  }
  [[nodiscard]] const OptimizerTensorView &
  second_beta_product() const && = delete;
  [[nodiscard]] std::uint64_t update_count() const noexcept {
    return update_count_;
  }
  [[nodiscard]] std::uint64_t cohort_count() const noexcept {
    return first_beta_product_.descriptor().shape().dimension(0U);
  }

private:
  friend class detail::OptimizerStateBuilder;
  UpdateCohortAgeState(OptimizerTensorView first_beta_product,
                       OptimizerTensorView second_beta_product,
                       std::uint64_t update_count);

  OptimizerTensorView first_beta_product_;
  OptimizerTensorView second_beta_product_;
  std::uint64_t update_count_;
};

/** Complete move-only optimizer state bound to one resident generation. */
class OptimizerState final {
public:
  OptimizerState(const OptimizerState &) = delete;
  OptimizerState &operator=(const OptimizerState &) = delete;
  OptimizerState(OptimizerState &&) noexcept = default;
  OptimizerState &operator=(OptimizerState &&) noexcept = default;
  ~OptimizerState() = default;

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
  [[nodiscard]] const contracts::training::OptimizerStateIdentity &
  state_identity() const & noexcept {
    return state_identity_;
  }
  [[nodiscard]] const contracts::training::OptimizerStateIdentity &
  state_identity() const && = delete;

private:
  friend class detail::OptimizerStateBuilder;
  OptimizerState(
      configuration::OptimizerVariant optimizer_variant,
      std::vector<OptimizerParameterState> parameter_states,
      UpdateCohortAgeState cohort_ages,
      engine::ParameterGenerationIdentity parameter_generation_identity);

  configuration::OptimizerVariant optimizer_variant_;
  std::vector<OptimizerParameterState> parameter_states_;
  UpdateCohortAgeState cohort_ages_;
  engine::ParameterGenerationIdentity parameter_generation_identity_;
  contracts::training::OptimizerStateIdentity state_identity_;
};

/** Allocates and validates the selected fresh state directly in HIPSpace. */
[[nodiscard]] OptimizerState create_state(
    const configuration::ModelConfiguration &model_configuration,
    const configuration::OptimizerConfiguration &optimizer_configuration,
    const engine::ParameterRegistry &parameter_registry);

} // namespace kamerton::kokkos::optimizer
