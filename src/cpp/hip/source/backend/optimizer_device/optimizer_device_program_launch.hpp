#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

#include "../../optimizer/device_program/q8_moment_views.hpp"

namespace kamerton::hip::backend::detail {

/** Scalars forwarded uninterpreted from one optimizer program request. */
struct OptimizerProgramScalars final {
  float learning_rate;
  float beta_one;
  float beta_two;
  float optimizer_epsilon;
  float weight_decay;
  std::uint32_t decays;
  std::uint64_t cohort_base;
  std::uint64_t cohort_columns;
  std::uint32_t cohort_addressing;
  std::uint64_t cohort_count;
};

using optimizer::device_program::Binary32MomentBuffers;
using optimizer::device_program::CohortProductBuffers;
using optimizer::device_program::HybridQ8Buffers;
using optimizer::device_program::ResetBinary32Buffers;
using optimizer::device_program::ResetCohortBuffers;
using optimizer::device_program::ResetHybridQ8Buffers;

void launch_advance_cohort_products(const CohortProductBuffers &buffers,
                                    std::uint64_t cohort_count, float beta_one,
                                    float beta_two, std::uint32_t *status,
                                    hipStream_t stream);

void launch_update_binary32_moment_parameter(
    const Binary32MomentBuffers &buffers,
    const OptimizerProgramScalars &scalars, std::uint64_t element_count,
    std::uint32_t *status, hipStream_t stream);

void launch_update_hybrid_q8_parameter(const HybridQ8Buffers &buffers,
                                       const OptimizerProgramScalars &scalars,
                                       std::uint64_t element_count,
                                       std::uint32_t *status,
                                       hipStream_t stream);

void launch_reset_cohort_products(const ResetCohortBuffers &buffers,
                                  std::uint64_t cohort_count,
                                  hipStream_t stream);
void launch_reset_binary32_moment_parameter(const ResetBinary32Buffers &buffers,
                                            std::uint64_t element_count,
                                            std::uint32_t *status,
                                            hipStream_t stream);
void launch_reset_hybrid_q8_parameter(const ResetHybridQ8Buffers &buffers,
                                      std::uint64_t element_count,
                                      std::uint32_t *status,
                                      hipStream_t stream);

} // namespace kamerton::hip::backend::detail
