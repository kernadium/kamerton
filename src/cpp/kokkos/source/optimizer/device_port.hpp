#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "kamerton/contracts/element_data_type.hpp"
#include "kamerton/kokkos/engine/graph.hpp"
#include "kamerton/kokkos/engine/parameter_registry.hpp"
#include "kamerton/kokkos/optimizer/state.hpp"
#include "kamerton/optimizer/representation/optimizer_layout.hpp"

namespace kamerton::kokkos::optimizer::detail {

/** Type-erased lifetime retained by an optimizer-owned authenticated view. */
class OptimizerDeviceStorage {
public:
  OptimizerDeviceStorage(const OptimizerDeviceStorage &) = delete;
  OptimizerDeviceStorage &operator=(const OptimizerDeviceStorage &) = delete;
  OptimizerDeviceStorage(OptimizerDeviceStorage &&) = delete;
  OptimizerDeviceStorage &operator=(OptimizerDeviceStorage &&) = delete;
  virtual ~OptimizerDeviceStorage() = default;

protected:
  OptimizerDeviceStorage() = default;
};

struct OptimizerDeviceViewAccess final {
  [[nodiscard]] static OptimizerTensorView
  view(std::shared_ptr<const OptimizerDeviceStorage> storage,
       contracts::TensorViewDescriptor descriptor) {
    return OptimizerTensorView(std::move(storage), descriptor);
  }

  [[nodiscard]] static const std::shared_ptr<const OptimizerDeviceStorage> &
  storage(const OptimizerTensorView &view) noexcept {
    return view.storage_;
  }

  [[nodiscard]] static Q8MomentStorage
  q8(OptimizerTensorView moment_code, OptimizerTensorView moment_scale,
     ::kamerton::configuration::TensorShape shape) {
    return Q8MomentStorage(std::move(moment_code), std::move(moment_scale),
                           shape);
  }
};

using ::kamerton::optimizer::representation::CohortIndexKind;
using ::kamerton::optimizer::representation::CohortLayout;

struct UniformViewRequest final {
  const engine::ParameterRegistryEntry *device_anchor;
  ::kamerton::configuration::TensorShape shape;
  contracts::ElementDataType element_data_type;
  std::uint32_t fill_storage_bits;
  std::string_view allocation_label;
};

struct Adamw32ParameterProgramInput final {
  std::size_t parameter_index;
  const engine::ParameterRegistryEntry *parameter;
  const engine::GradientRegistryEntry *gradient;
  const OptimizerTensorView *first_moment;
  const OptimizerTensorView *second_moment;
  CohortLayout cohort_layout;
  bool apply_weight_decay;
};

struct HybridQ8ParameterProgramInput final {
  std::size_t parameter_index;
  const engine::ParameterRegistryEntry *parameter;
  const engine::GradientRegistryEntry *gradient;
  const Q8MomentStorage *first_moment;
  const Q8MomentStorage *second_moment;
  CohortLayout cohort_layout;
  bool apply_weight_decay;
};

struct Adamw32ProgramScalars final {
  float beta_one;
  float beta_two;
  float one_minus_beta_one;
  float one_minus_beta_two;
  float learning_rate;
  float epsilon;
  float decay_multiplier;
};

struct Adamw32ProgramRequest final {
  std::span<const Adamw32ParameterProgramInput> parameters;
  std::span<const HybridQ8ParameterProgramInput> q8_parameters;
  const OptimizerTensorView *first_beta_product;
  const OptimizerTensorView *second_beta_product;
  std::uint64_t cohort_count;
  Adamw32ProgramScalars scalars;
  std::span<const std::uint64_t> frozen_cohorts;
};

struct Adamw32ParameterProgramReceipt final {
  std::size_t parameter_index;
  engine::ParameterRegistryEntry parameter_entry;
  OptimizerMomentStorage first_moment;
  OptimizerMomentStorage second_moment;
};

struct Adamw32ProgramReceipt final {
  std::vector<Adamw32ParameterProgramReceipt> parameter_states;
  OptimizerTensorView first_beta_product;
  OptimizerTensorView second_beta_product;
};

struct ResetSliceProgramInput final {
  std::size_t up_parameter_index;
  std::size_t gate_parameter_index;
  std::size_t down_parameter_index;
  std::uint64_t intermediate_index;
  std::uint64_t update_cohort_ordinal;
  std::span<const float> up_projection_row;
  std::span<const float> gate_projection_row;
  std::span<const float> down_projection_column;
};

struct ResetProgramRequest final {
  std::span<const engine::ParameterRegistryEntry> parameters;
  std::span<const OptimizerParameterState> parameter_states;
  const OptimizerTensorView *first_beta_product;
  const OptimizerTensorView *second_beta_product;
  std::uint64_t cohort_count;
  std::span<const ResetSliceProgramInput> slices;
};

struct ResetProgramReceipt final {
  std::vector<Adamw32ParameterProgramReceipt> parameter_states;
  OptimizerTensorView first_beta_product;
  OptimizerTensorView second_beta_product;
};

enum class StateTransferPurpose : std::uint8_t {
  checkpoint,
  diagnostic,
  ordinary_training,
};

struct DevicePortTransferCounts final {
  std::uint64_t explicit_downloads;
  std::uint64_t explicit_uploads;
};

enum class DevicePortFailurePoint : std::uint8_t {
  none,
  after_first_private_allocation,
  before_completion,
};

[[nodiscard]] OptimizerTensorView
materialize_fresh_uniform_view(const UniformViewRequest &request);

void validate_finite_parameter_views(
    std::span<const engine::ParameterRegistryEntry> parameters);

[[nodiscard]] Adamw32ProgramReceipt
execute_adamw32_program(const Adamw32ProgramRequest &request);

/** Builds one complete fresh reset candidate without host state readback. */
[[nodiscard]] ResetProgramReceipt
execute_reset_program(const ResetProgramRequest &request);

/** Device-materialized full codebook payload for the exact physical KAT. */
[[nodiscard]] std::vector<std::byte>
materialize_q8_codebook_for_testing(OptimizerMomentKind kind);

[[nodiscard]] std::vector<std::byte>
download_explicit_state_view(const OptimizerTensorView &view,
                             std::uint64_t expected_byte_count,
                             StateTransferPurpose purpose);

[[nodiscard]] OptimizerTensorView upload_authenticated_state_view(
    const engine::ParameterRegistryEntry &device_anchor,
    ::kamerton::configuration::TensorShape shape,
    contracts::ElementDataType element_data_type,
    std::span<const std::byte> payload, StateTransferPurpose purpose,
    std::string_view allocation_label);

/** Existing-test controls for ARCH-001's two mandatory runtime mutations. */
void set_device_port_failure_for_testing(DevicePortFailurePoint point) noexcept;
void reset_device_port_instrumentation_for_testing() noexcept;
[[nodiscard]] DevicePortTransferCounts
device_port_transfer_counts_for_testing() noexcept;

} // namespace kamerton::kokkos::optimizer::detail
