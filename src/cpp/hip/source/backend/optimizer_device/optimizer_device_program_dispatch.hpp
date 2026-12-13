#pragma once

#include <cstdint>

#include "../../optimizer/device_program/q8_moment_views.hpp"
#include "optimizer_device_port_internal.hpp"
#include "optimizer_device_program_launch.hpp"

namespace kamerton::hip::backend::inline optimizer_device_port_internal {

/** Binds one validated program's borrowed resolvers to its launch context. */
template <typename Binary32, typename Unsigned8, typename Binary32Output,
          typename Unsigned8Output>
struct OptimizerProgramDispatch final {
  Binary32 binary32;
  Unsigned8 unsigned8;
  Binary32Output binary32_output;
  Unsigned8Output unsigned8_output;
  std::uint64_t element_count;
  std::uint32_t *status;
  hipStream_t stream;

  void launch(const port::ProgramRequest &request) const {
    switch (request.program) {
    case port::ProgramIdentity::advance_cohort_products:
      detail::launch_advance_cohort_products(
          {
              .first_beta_product = binary32(0U),
              .second_beta_product = binary32(1U),
              .frozen = unsigned8(2U),
              .next_first_beta_product = binary32_output(0U),
              .next_second_beta_product = binary32_output(1U),
          },
          element_count, request.scalars.beta_one, request.scalars.beta_two,
          status, stream);
      break;
    case port::ProgramIdentity::reset_cohort_products:
      detail::launch_reset_cohort_products(
          {
              .first_beta_product = binary32(0U),
              .second_beta_product = binary32(1U),
              .selected = unsigned8(2U),
              .next_first_beta_product = binary32_output(0U),
              .next_second_beta_product = binary32_output(1U),
          },
          element_count, stream);
      break;
    case port::ProgramIdentity::update_binary32_moment_parameter:
      detail::launch_update_binary32_moment_parameter(
          {
              .parameter = binary32(0U),
              .gradient = binary32(1U),
              .first_moment = binary32(2U),
              .second_moment = binary32(3U),
              .next_first_beta_product = binary32(4U),
              .next_second_beta_product = binary32(5U),
              .frozen = unsigned8(6U),
              .next_parameter = binary32_output(0U),
              .next_first_moment = binary32_output(1U),
              .next_second_moment = binary32_output(2U),
          },
          forwarded_scalars(request.scalars,
                            request.inputs[6U].shape().element_count),
          element_count, status, stream);
      break;
    case port::ProgramIdentity::reset_binary32_moment_parameter:
      detail::launch_reset_binary32_moment_parameter(
          {
              .parameter = binary32(0U),
              .material = binary32(1U),
              .first_moment = binary32(2U),
              .second_moment = binary32(3U),
              .selected = unsigned8(4U),
              .next_parameter = binary32_output(0U),
              .next_first_moment = binary32_output(1U),
              .next_second_moment = binary32_output(2U),
          },
          element_count, status, stream);
      break;
    case port::ProgramIdentity::update_hybrid_q8_parameter:
      launch_q8_update(request);
      break;
    case port::ProgramIdentity::reset_hybrid_q8_parameter:
      launch_q8_reset();
      break;
    }
  }

private:
  /** Reset and update resolve their moment views from the same request slots.
   */
  [[nodiscard]] optimizer::device_program::Q8MomentInputs
  q8_moment_inputs() const {
    return {
        .first_code = unsigned8(2U),
        .first_scale = binary32(3U),
        .second_code = unsigned8(4U),
        .second_scale = binary32(5U),
    };
  }

  [[nodiscard]] optimizer::device_program::Q8MomentOutputs
  q8_moment_outputs() const {
    return {
        .first_code = unsigned8_output(1U),
        .first_scale = binary32_output(2U),
        .second_code = unsigned8_output(3U),
        .second_scale = binary32_output(4U),
    };
  }

  void launch_q8_update(const port::ProgramRequest &request) const {
    detail::launch_update_hybrid_q8_parameter(
        {
            .parameter = binary32(0U),
            .gradient = binary32(1U),
            .moment_inputs = q8_moment_inputs(),
            .next_first_beta_product = binary32(6U),
            .next_second_beta_product = binary32(7U),
            .frozen = unsigned8(8U),
            .signed_codebook = binary32(9U),
            .unsigned_codebook = binary32(10U),
            .next_parameter = binary32_output(0U),
            .moment_outputs = q8_moment_outputs(),
        },
        forwarded_scalars(request.scalars,
                          request.inputs[8U].shape().element_count),
        element_count, status, stream);
  }

  void launch_q8_reset() const {
    detail::launch_reset_hybrid_q8_parameter(
        {
            .parameter = binary32(0U),
            .material = binary32(1U),
            .moment_inputs = q8_moment_inputs(),
            .selected = unsigned8(6U),
            .signed_codebook = binary32(7U),
            .unsigned_codebook = binary32(8U),
            .next_parameter = binary32_output(0U),
            .moment_outputs = q8_moment_outputs(),
        },
        element_count, status, stream);
  }
};

} // namespace kamerton::hip::backend::inline optimizer_device_port_internal
