#pragma once

#include <cstdint>
#include <type_traits>

namespace kamerton::hip::optimizer::device_program {

/** Borrowed codes and block scales for the current Q8 moments. */
struct Q8MomentInputs final {
  const std::uint8_t *first_code;
  const float *first_scale;
  const std::uint8_t *second_code;
  const float *second_scale;
};

/** Borrowed destinations for the next Q8 moments. */
struct Q8MomentOutputs final {
  std::uint8_t *first_code;
  float *first_scale;
  std::uint8_t *second_code;
  float *second_scale;
};

/** Borrowed device buffer bindings shared between launch adapter and programs.
 */
struct CohortProductBuffers final {
  const float *first_beta_product;
  const float *second_beta_product;
  const std::uint8_t *frozen;
  float *next_first_beta_product;
  float *next_second_beta_product;
};

struct Binary32MomentBuffers final {
  const float *parameter;
  const float *gradient;
  const float *first_moment;
  const float *second_moment;
  const float *next_first_beta_product;
  const float *next_second_beta_product;
  const std::uint8_t *frozen;
  float *next_parameter;
  float *next_first_moment;
  float *next_second_moment;
};

struct HybridQ8Buffers final {
  const float *parameter;
  const float *gradient;
  Q8MomentInputs moment_inputs;
  const float *next_first_beta_product;
  const float *next_second_beta_product;
  const std::uint8_t *frozen;
  const float *signed_codebook;
  const float *unsigned_codebook;
  float *next_parameter;
  Q8MomentOutputs moment_outputs;
};

struct ResetCohortBuffers final {
  const float *first_beta_product;
  const float *second_beta_product;
  const std::uint8_t *selected;
  float *next_first_beta_product;
  float *next_second_beta_product;
};

struct ResetBinary32Buffers final {
  const float *parameter;
  const float *material;
  const float *first_moment;
  const float *second_moment;
  const std::uint8_t *selected;
  float *next_parameter;
  float *next_first_moment;
  float *next_second_moment;
};

struct ResetHybridQ8Buffers final {
  const float *parameter;
  const float *material;
  Q8MomentInputs moment_inputs;
  const std::uint8_t *selected;
  const float *signed_codebook;
  const float *unsigned_codebook;
  float *next_parameter;
  Q8MomentOutputs moment_outputs;
};

static_assert(std::is_trivially_copyable_v<Q8MomentInputs>);
static_assert(std::is_trivially_copyable_v<Q8MomentOutputs>);
static_assert(std::is_trivially_copyable_v<CohortProductBuffers>);
static_assert(std::is_trivially_copyable_v<Binary32MomentBuffers>);
static_assert(std::is_trivially_copyable_v<HybridQ8Buffers>);
static_assert(std::is_trivially_copyable_v<ResetCohortBuffers>);
static_assert(std::is_trivially_copyable_v<ResetBinary32Buffers>);
static_assert(std::is_trivially_copyable_v<ResetHybridQ8Buffers>);

} // namespace kamerton::hip::optimizer::device_program
