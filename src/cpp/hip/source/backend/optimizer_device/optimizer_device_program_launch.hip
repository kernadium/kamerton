#include "optimizer_device_program_launch.hpp"

#include <cstdint>
#include <limits>

#include "../../optimizer/device/device_port.hpp"
#include "../../optimizer/device_program/adamw32_program.hpp"
#include "../../optimizer/device_program/hybrid_q8_program.hpp"
#include "../../optimizer/device_program/reset_program.hpp"
#include "../hip_device/hip_device_executor.hpp"

// Static adapter bindings of the cpp_hip optimizer device program: the adapter
// resolves only these statically declared entry points and forwards request
// scalars into them; it never selects a program dynamically.
namespace kamerton::hip::backend::detail {
namespace {

namespace device_program = ::kamerton::hip::optimizer::device_program;
namespace port = ::kamerton::hip::optimizer::device_port;

static_assert(device_program::gradient_nonfinite_status ==
              port::gradient_nonfinite_status);
static_assert(device_program::result_nonfinite_status ==
              port::result_nonfinite_status);
static_assert(device_program::cohort_address_status ==
              port::cohort_address_status);
static_assert(device_program::q8_block_elements ==
              port::q8_block_element_count);
static_assert(device_program::q8_codebook_entries ==
              port::q8_codebook_entry_count);

/** derived: element programs have no cross-lane reduction, so any workgroup
 * extent yields identical words; they reuse the contract q8 block extent
 * instead of introducing a separate tuning literal. */
constexpr std::uint32_t element_workgroup = device_program::q8_block_elements;

[[nodiscard]] std::uint32_t workgroup_count(std::uint64_t element_count) {
  const std::uint64_t count =
      (element_count + element_workgroup - 1U) / element_workgroup;
  if (count == 0U || count > std::numeric_limits<std::uint32_t>::max()) {
    throw DeviceBackendError(DeviceBackendErrorCode::invalid_extent,
                             "optimizer program extent is unrepresentable");
  }
  return static_cast<std::uint32_t>(count);
}

[[nodiscard]] device_program::UpdateScalars
device_scalars(const OptimizerProgramScalars &scalars) {
  if (scalars.cohort_addressing > 2U) {
    throw DeviceBackendError(DeviceBackendErrorCode::invalid_extent,
                             "optimizer cohort addressing is unknown");
  }
  return {
      .learning_rate = scalars.learning_rate,
      .beta_one = scalars.beta_one,
      .beta_two = scalars.beta_two,
      .optimizer_epsilon = scalars.optimizer_epsilon,
      .weight_decay = scalars.weight_decay,
      .decays = scalars.decays,
      .cohort_address =
          {
              .base = scalars.cohort_base,
              .columns = scalars.cohort_columns,
              .addressing = static_cast<device_program::CohortAddressing>(
                  scalars.cohort_addressing),
          },
      .cohort_count = scalars.cohort_count,
  };
}

} // namespace

// Rule: bugprone-easily-swappable-parameters
// Reason: Launch API orders cohort count before the two beta scalars.
// Owner: CPP HIP
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
void launch_advance_cohort_products(const CohortProductBuffers &buffers,
                                    std::uint64_t cohort_count, float beta_one,
                                    float beta_two, std::uint32_t *status,
                                    hipStream_t stream) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const device_program::AdvanceCohortProducts entry{
      .buffers = buffers,
      .beta_one = beta_one,
      .beta_two = beta_two,
      .status = status,
  };
  device_program::run_element_program<device_program::AdvanceCohortProducts>
      <<<workgroup_count(cohort_count), element_workgroup, 0U, stream>>>(
          entry, cohort_count);
}

void launch_update_binary32_moment_parameter(
    const Binary32MomentBuffers &buffers,
    const OptimizerProgramScalars &scalars, std::uint64_t element_count,
    std::uint32_t *status, hipStream_t stream) {
  const device_program::UpdateBinary32MomentParameter entry{
      .buffers = buffers,
      .scalars = device_scalars(scalars),
      .status = status,
  };
  device_program::run_element_program<
      device_program::UpdateBinary32MomentParameter>
      <<<workgroup_count(element_count), element_workgroup, 0U, stream>>>(
          entry, element_count);
}

void launch_update_hybrid_q8_parameter(const HybridQ8Buffers &buffers,
                                       const OptimizerProgramScalars &scalars,
                                       std::uint64_t element_count,
                                       std::uint32_t *status,
                                       hipStream_t stream) {
  const device_program::UpdateHybridQ8Block entry{
      .buffers = buffers,
      .scalars = device_scalars(scalars),
      .element_count = element_count,
      .status = status,
  };
  device_program::run_block_program<device_program::UpdateHybridQ8Block>
      <<<workgroup_count(element_count), device_program::q8_block_elements, 0U,
         stream>>>(entry);
}

void launch_reset_cohort_products(const ResetCohortBuffers &buffers,
                                  std::uint64_t cohort_count,
                                  hipStream_t stream) {
  const device_program::ResetCohortProducts entry{.buffers = buffers};
  device_program::run_element_program<device_program::ResetCohortProducts>
      <<<workgroup_count(cohort_count), element_workgroup, 0U, stream>>>(
          entry, cohort_count);
}

void launch_reset_binary32_moment_parameter(const ResetBinary32Buffers &buffers,
                                            std::uint64_t element_count,
                                            std::uint32_t *status,
                                            hipStream_t stream) {
  const device_program::ResetBinary32MomentParameter entry{
      .buffers = buffers,
      .status = status,
  };
  device_program::run_element_program<
      device_program::ResetBinary32MomentParameter>
      <<<workgroup_count(element_count), element_workgroup, 0U, stream>>>(
          entry, element_count);
}

void launch_reset_hybrid_q8_parameter(const ResetHybridQ8Buffers &buffers,
                                      std::uint64_t element_count,
                                      std::uint32_t *status,
                                      hipStream_t stream) {
  const device_program::ResetHybridQ8Block entry{
      .buffers = buffers,
      .element_count = element_count,
      .status = status,
  };
  device_program::run_block_program<device_program::ResetHybridQ8Block>
      <<<workgroup_count(element_count), device_program::q8_block_elements, 0U,
         stream>>>(entry);
}

} // namespace kamerton::hip::backend::detail
