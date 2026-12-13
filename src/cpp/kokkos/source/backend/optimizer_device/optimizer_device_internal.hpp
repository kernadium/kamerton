#pragma once

#include "../../optimizer/device_port.hpp"
#include "../../optimizer/device_program/adamw32_state.hpp"
#include "../../optimizer/device_program/adamw32_step.hpp"
#include "../device_storage/device_tensor_internal.hpp"

#include <Kokkos_Core.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace kamerton::kokkos::optimizer::detail {

using DeviceStatusStorage =
    Kokkos::View<std::uint32_t, backend::DeviceMemorySpace>;
using DeviceFreezeStorage =
    Kokkos::View<std::uint8_t *, backend::DeviceMemorySpace>;
using DeviceByteStorage =
    Kokkos::View<std::uint8_t *, backend::DeviceMemorySpace>;
using ConstDeviceByteStorage =
    Kokkos::View<const std::uint8_t *, backend::DeviceMemorySpace>;
using DeviceIndexStorage =
    Kokkos::View<std::uint64_t *, backend::DeviceMemorySpace>;
using DeviceRange = Kokkos::RangePolicy<backend::DeviceExecutionSpace,
                                        Kokkos::IndexType<std::uint64_t>>;

inline namespace device_adapter_internal {

void record_private_allocation();
void record_explicit_upload();
void record_explicit_download();
void require_completion_control();
void require_runtime();
void require_successful_launch(std::string_view operation);
void require_transfer_purpose(StateTransferPurpose purpose);
void require_clean_status_word(std::uint32_t host_status);
void require_clean_status(const DeviceStatusStorage &status);

/** Single shipping completion sequence for AdamW32 device programs: fence the
 * execution space, validate the downloaded status word, and enforce
 * completion-control checks before returning any candidate receipt. */
template <typename ExecutionSpace, typename StatusReader>
inline void complete_adamw32_program(const ExecutionSpace &execution_space,
                                     StatusReader &&read_status) {
  execution_space.fence("Kamerton AdamW32 program completion");
  require_clean_status_word(std::forward<StatusReader>(read_status)());
  require_completion_control();
}
[[nodiscard]] std::size_t native_extent(std::uint64_t extent,
                                        std::string_view role);
[[nodiscard]] std::uint64_t
byte_count(const ::kamerton::configuration::TensorShape &shape,
           contracts::ElementDataType element_data_type);
[[nodiscard]] OptimizerTensorView
owned_view(backend::DeviceFloatStorage storage,
           const ::kamerton::configuration::TensorShape &shape);
[[nodiscard]] OptimizerTensorView
owned_view(DeviceByteStorage storage,
           const ::kamerton::configuration::TensorShape &shape);
[[nodiscard]] backend::ConstDeviceFloatStorage
authenticated_float_storage(const OptimizerTensorView &view);
[[nodiscard]] ConstDeviceByteStorage
authenticated_byte_storage(const OptimizerTensorView &view);

template <typename Storage>
[[nodiscard]] Storage allocate_tracked_storage(const std::string &label,
                                               std::size_t extent) {
  Storage storage(label, extent);
  record_private_allocation();
  return storage;
}

struct ParameterInputMessages final {
  std::string_view incomplete;
  std::string_view mismatch;
};

template <typename Input>
void validate_parameter_program_input(const Input &input,
                                      const ParameterInputMessages &messages) {
  if (input.parameter == nullptr || input.gradient == nullptr ||
      input.first_moment == nullptr || input.second_moment == nullptr ||
      input.cohort_layout.divisor == 0U) {
    throw OptimizerError(OptimizerErrorCode::invalid_state,
                         messages.incomplete);
  }
  if (input.parameter->canonical_name() != input.gradient->canonical_name() ||
      input.parameter->shape() != input.gradient->shape()) {
    throw OptimizerError(OptimizerErrorCode::inventory_mismatch,
                         messages.mismatch);
  }
}

struct CohortProductViews final {
  const OptimizerTensorView *first;
  const OptimizerTensorView *second;
  std::uint64_t cohort_count;
  std::string_view mismatch_message;
};

struct CohortProductPair final {
  backend::ConstDeviceFloatStorage old_first;
  backend::ConstDeviceFloatStorage old_second;
};

[[nodiscard]] inline CohortProductPair
validate_cohort_products(const CohortProductViews &views) {
  const backend::ConstDeviceFloatStorage old_first =
      authenticated_float_storage(*views.first);
  const backend::ConstDeviceFloatStorage old_second =
      authenticated_float_storage(*views.second);
  if (old_first.extent(0) != views.cohort_count ||
      old_second.extent(0) != views.cohort_count) {
    throw OptimizerError(OptimizerErrorCode::invalid_state,
                         views.mismatch_message);
  }
  return {.old_first = old_first, .old_second = old_second};
}

[[nodiscard]] inline OptimizerMomentStorage
publish_q8_moment(DeviceByteStorage code, backend::DeviceFloatStorage scale,
                  const ::kamerton::configuration::TensorShape &shape) {
  const auto scale_extent = static_cast<std::uint64_t>(scale.extent(0));
  const ::kamerton::configuration::TensorShape scale_shape(
      std::array<std::uint64_t, 1U>{scale_extent});
  return OptimizerDeviceViewAccess::q8(
      owned_view(std::move(code), shape),
      owned_view(std::move(scale), scale_shape), shape);
}

[[nodiscard]] DeviceFreezeStorage
materialize_freeze_control(const backend::DeviceExecutionSpace &execution_space,
                           std::size_t extent,
                           std::span<const std::uint64_t> selected);
[[nodiscard]] backend::DeviceFloatStorage
upload_reset_material(std::span<const float> values, std::string_view label);
[[nodiscard]] DeviceIndexStorage
upload_reset_indices(std::span<const std::uint64_t> values,
                     std::string_view label);
[[nodiscard]] device_program::DeviceCohortLayout
device_layout(CohortLayout layout);

struct CohortProgramContext final {
  backend::DeviceExecutionSpace execution_space;
  DeviceStatusStorage status;
  backend::DeviceFloatStorage first_products;
  backend::DeviceFloatStorage second_products;
};

struct CohortContextLabels final {
  std::string_view status;
  std::string_view first_products;
  std::string_view second_products;
};

inline constexpr CohortContextLabels adamw32_cohort_labels{
    .status = "kamerton_adamw32_step_status",
    .first_products = "kamerton_adamw32_next_first_beta_product",
    .second_products = "kamerton_adamw32_next_second_beta_product",
};

inline constexpr CohortContextLabels reset_cohort_labels{
    .status = "kamerton_optimizer_reset_status",
    .first_products = "kamerton_reset_next_first_beta_product",
    .second_products = "kamerton_reset_next_second_beta_product",
};

[[nodiscard]] inline CohortProgramContext
allocate_cohort_context(const backend::DeviceExecutionSpace &execution_space,
                        std::size_t cohort_extent,
                        const CohortContextLabels &labels) {
  DeviceStatusStorage const status(std::string(labels.status));
  Kokkos::deep_copy(execution_space, status, 0U);
  auto next_first_products =
      allocate_tracked_storage<backend::DeviceFloatStorage>(
          std::string(labels.first_products), cohort_extent);
  auto next_second_products =
      allocate_tracked_storage<backend::DeviceFloatStorage>(
          std::string(labels.second_products), cohort_extent);
  return {
      .execution_space = execution_space,
      .status = status,
      .first_products = std::move(next_first_products),
      .second_products = std::move(next_second_products),
  };
}

struct ApplyProgramContext final {
  CohortProgramContext cohorts;
  DeviceFreezeStorage frozen;
  Adamw32ProgramScalars scalars;
};

[[nodiscard]] Adamw32ParameterProgramReceipt
apply_fp32_parameter(const Adamw32ParameterProgramInput &input,
                     const ApplyProgramContext &context);
[[nodiscard]] Adamw32ParameterProgramReceipt
apply_q8_parameter(const HybridQ8ParameterProgramInput &input,
                   const ApplyProgramContext &context);

struct PendingFp32Moments final {
  backend::DeviceFloatStorage first;
  backend::DeviceFloatStorage second;
};

struct PendingQ8Moments final {
  DeviceByteStorage first_code;
  backend::DeviceFloatStorage first_scale;
  DeviceByteStorage second_code;
  backend::DeviceFloatStorage second_scale;
};

struct Q8MomentBufferSpec final {
  std::string prefix;
  std::size_t element_extent;
  std::size_t block_extent;
};

[[nodiscard]] inline PendingQ8Moments
allocate_q8_moments(const Q8MomentBufferSpec &spec) {
  return {
      .first_code = allocate_tracked_storage<DeviceByteStorage>(
          spec.prefix + ".next_first_code", spec.element_extent),
      .first_scale = allocate_tracked_storage<backend::DeviceFloatStorage>(
          spec.prefix + ".next_first_scale", spec.block_extent),
      .second_code = allocate_tracked_storage<DeviceByteStorage>(
          spec.prefix + ".next_second_code", spec.element_extent),
      .second_scale = allocate_tracked_storage<backend::DeviceFloatStorage>(
          spec.prefix + ".next_second_scale", spec.block_extent),
  };
}

using PendingMoments = std::variant<PendingFp32Moments, PendingQ8Moments>;

struct PendingResetParameter final {
  std::size_t parameter_index;
  const engine::ParameterRegistryEntry *source;
  const OptimizerParameterState *source_state;
  backend::DeviceFloatStorage parameter;
  PendingMoments moments;
  std::vector<std::uint64_t> reset_indices;
  std::uint8_t reset_axis = 0U;
};

[[nodiscard]] PendingResetParameter
copy_reset_parameter(const ResetProgramRequest &request, std::size_t index,
                     const CohortProgramContext &context);
void patch_reset_parameter(
    PendingResetParameter &target, std::span<const float> values,
    std::uint64_t fixed_index, std::uint8_t axis, std::string_view label,
    const CohortProgramContext &context,
    std::vector<backend::DeviceFloatStorage> &material_owners);
void reencode_reset_q8_parameters(
    std::span<PendingResetParameter> pending,
    const CohortProgramContext &context,
    std::vector<DeviceIndexStorage> &selection_owners);
[[nodiscard]] std::vector<Adamw32ParameterProgramReceipt>
publish_reset_parameters(std::span<PendingResetParameter> pending);

} // namespace device_adapter_internal
} // namespace kamerton::kokkos::optimizer::detail
