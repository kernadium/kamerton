#include "doctest/doctest.h"

#include <array>
#include <bit>
#include <cstdint>
#include <limits>

#include "../../../source/backend/hip_device/hip_device_executor.hpp"
#include "../../../source/backend/hip_device/hip_device_resources.hpp"
#include "../../../source/backend/residual_block/residual_block_backward_kernel.hpp"
#include "../../../source/backend/residual_block/residual_block_forward_kernel.hpp"
#include "../hip_device_execution_test_support.hpp"
#include "../hip_device_test_support.hpp"
#include "hip_residual_block_backward_test_support.hpp"
#include "kamerton/hip/kernels/kernel_contract.hpp"

namespace backend = kamerton::hip::backend;
namespace backward_support = kamerton::hip::backend::backward_test_support;
namespace configuration = kamerton::configuration;
namespace kernels = kamerton::hip::kernels;
namespace support = kamerton::hip::backend::test_support;

namespace {

TEST_CASE("Should execute a device-resident residual block when "
          "positive-stride views run") {
  // Given: one full block whose five inputs exercise striding and offsets,
  // paired with contiguous copies of their exact logical values.
  const backward_support::PositiveStrideBlock block;
  const auto request = block.request();
  const auto contiguous_block =
      backward_support::ContiguousResidualBlockCopy::from_request(request);
  const auto execution = support::bf16_device_execution();

  // When: all block intermediates remain on gfx1151 across two strided
  // executions and one contiguous-copy reference execution.
  const auto first =
      support::device_executor().residual_block_forward(request, execution);
  const auto second =
      support::device_executor().residual_block_forward(request, execution);
  const auto contiguous = support::device_executor().residual_block_forward(
      contiguous_block.request(), execution);

  // Then: the full block is finite, matches the contiguous-copy GPU run
  // bitwise, self-repeats bitwise, and names its physical BF16 route.
  support::require_finite_and_repeats(first.next_residual_stream().values(),
                                      second.next_residual_stream().values(),
                                      "residual-block output");
  support::require_bitwise_repeat(
      first.next_residual_stream().values(),
      contiguous.next_residual_stream().values(),
      "residual-block output strided vs contiguous");
  support::require_route(
      first.route(),
      "vendor_bf16_fp32_accumulation_native_fp32_statistics_residual_block_"
      "forward",
      "actual_per_product_vendor_matrix_reduction_fixed_binary_tree_256_rms_"
      "norm_and_ascending_projection_no_floating_atomics");
}

TEST_CASE(
    "Should refuse a residual block when the device profile is unsupported") {
  // Given: one valid one-element block and unsupported route bindings.
  const std::array<float, 1U> scalar_storage{1};
  const auto matrix = support::contiguous(scalar_storage, {1, 1});
  const auto scale = support::contiguous(scalar_storage, {1});
  const backend::DeviceResidualBlockForwardRequest request{
      .residual_stream = matrix,
      .normalization_scale = scale,
      .up_projection_weight = matrix,
      .gate_projection_weight = matrix,
      .down_projection_weight = matrix,
      .rms_epsilon = 1.0};
  const auto unknown_fp32_route = support::device_execution(
      "unknown_provider_a", configuration::NumericDataType::fp32);
  const auto wrong_dtype = support::device_execution(
      "hipblaslt", configuration::NumericDataType::fp32);
  const auto wrong_device = support::device_execution(
      "hipblaslt", configuration::NumericDataType::bf16, "gpu", "gfx1100");
  const auto wrong_target = support::device_execution(
      "hipblaslt", configuration::NumericDataType::bf16, "cpu", "gfx1151");
  const auto wrong_provider = support::device_execution(
      "unknown_provider_a", configuration::NumericDataType::bf16);
  const auto wrong_vendor = support::device_execution(
      "unknown_provider_b", configuration::NumericDataType::bf16);
  const auto materialization_allowed = support::device_execution(
      "hipblaslt", configuration::NumericDataType::bf16, "gpu", "gfx1151",
      "allow");
  const auto non_device_route = kamerton::hip::kernel_tests::execution(
      configuration::NumericDataType::fp32);

  // When: support::require_backend_error exercises the stated case inputs.
  for (const auto *configuration :
       std::array{&unknown_fp32_route, &wrong_dtype, &wrong_device,
                  &wrong_target, &wrong_provider, &wrong_vendor,
                  &materialization_allowed, &non_device_route}) {
    // Then: every identity/profile mismatch refuses without CPU fallback.
    support::require_backend_error(
        [&] {
          static_cast<void>(support::device_executor().residual_block_forward(
              request, *configuration));
        },
        backend::DeviceBackendErrorCode::unsupported_execution_configuration);
  }
}

TEST_CASE(
    "Should refuse a residual block when projection dimensions disagree") {
  // Given: one valid residual/scale pair and a wider gate weight.
  const std::array<float, 1U> scalar_storage{1};
  const std::array<float, 2U> wider_storage{1, 1};
  const auto matrix = support::contiguous(scalar_storage, {1, 1});
  const auto scale = support::contiguous(scalar_storage, {1});
  const auto wider = support::contiguous(wider_storage, {2, 1});
  const backend::DeviceResidualBlockForwardRequest request{
      .residual_stream = matrix,
      .normalization_scale = scale,
      .up_projection_weight = matrix,
      .gate_projection_weight = wider,
      .down_projection_weight = matrix,
      .rms_epsilon = 1.0};
  const auto execution = support::bf16_device_execution();

  // When: support::require_kernel_error exercises the stated case inputs.
  // Then: shape mismatch is a typed kernel refusal before allocation.
  support::require_kernel_error(
      [&] {
        static_cast<void>(support::device_executor().residual_block_forward(
            request, execution));
      },
      kernels::KernelErrorCode::dimension_mismatch);
}

void require_scalar_residual_block_nonfinite(float residual_value,
                                             float scale_value, float up_value,
                                             float gate_value,
                                             float down_value) {
  const std::array<std::array<float, 1U>, 5U> storage{{
      {residual_value},
      {scale_value},
      {up_value},
      {gate_value},
      {down_value},
  }};
  const backend::DeviceResidualBlockForwardRequest request{
      .residual_stream = support::contiguous(storage[0U], {1, 1}),
      .normalization_scale = support::contiguous(storage[1U], {1}),
      .up_projection_weight = support::contiguous(storage[2U], {1, 1}),
      .gate_projection_weight = support::contiguous(storage[3U], {1, 1}),
      .down_projection_weight = support::contiguous(storage[4U], {1, 1}),
      .rms_epsilon = 1.0};
  const auto execution = support::bf16_device_execution();
  support::require_nonfinite_error([&] {
    static_cast<void>(
        support::device_executor().residual_block_forward(request, execution));
  });
}

TEST_CASE("Should refuse a residual block when an input is nonfinite") {
  // Given: one valid block shape whose residual contains positive infinity.
  // When: require_scalar_residual_block_nonfinite exercises an infinite
  // residual.
  // Then: finite admission fails before any device allocation or launch.
  require_scalar_residual_block_nonfinite(
      std::numeric_limits<float>::infinity(), 1.0F, 1.0F, 1.0F, 1.0F);
}

TEST_CASE(
    "Should refuse a residual block when a nonfinite RMS store is masked") {
  // Given: the largest finite BF16 residual and zero weights. The RMS square
  // and mean overflow, while the zero downstream delta leaves a finite output.
  // When: require_scalar_residual_block_nonfinite exercises a masked overflow.
  // Then: the persistent device status refuses before publication.
  const float bf16_max = std::bit_cast<float>(0x7F7F'0000U);
  require_scalar_residual_block_nonfinite(bf16_max, 1.0F, 0.0F, 0.0F, 0.0F);
}

TEST_CASE("Should refuse a residual block when device arithmetic overflows") {
  // Given: BF16-finite inputs whose down projection overflows binary32.
  // When: require_scalar_residual_block_nonfinite exercises down-projection
  // overflow.
  // Then: the downloaded result is rejected before it can be returned.
  const float bf16_max = std::bit_cast<float>(0x7F7F'0000U);
  require_scalar_residual_block_nonfinite(1.0F, 1.0F, bf16_max, 1.0F, bf16_max);
}

TEST_CASE("Should emit exact compound SwiGLU words when raw device gates "
          "saturate or equal zero") {
  // Given: exp(-128) rounds to zero in fp32; sigmoid is exactly 0, 1/2, or 1.
  const std::array<float, 3U> up{2.0F, 4.0F, 2.0F};
  const std::array<float, 3U> gate{-128.0F, 0.0F, 128.0F};
  const std::array<float, 3U> gradient{8.0F, 16.0F, 8.0F};
  const backend::detail::DeviceContext context;
  backend::detail::DeviceBuffer<float> device_up(3U);
  backend::detail::DeviceBuffer<float> device_gate(3U);
  backend::detail::DeviceBuffer<float> device_gradient(3U);
  backend::detail::DeviceBuffer<float> output(3U);
  backend::detail::DeviceBuffer<float> up_gradient(3U);
  backend::detail::DeviceBuffer<float> gate_gradient(3U);
  backend::detail::DeviceBuffer<std::uint32_t> status(1U);
  const std::array<std::uint32_t, 1U> clean{};
  device_up.upload(up, context.stream());
  device_gate.upload(gate, context.stream());
  device_gradient.upload(gradient, context.stream());
  status.upload(clean, context.stream());
  // When: each compound directly consumes raw gate, with no activated-gate
  // handoff.
  backend::detail::launch_device_swiglu_forward(
      device_up.data(), device_gate.data(), output.data(), 1U, 3U,
      status.data(), context.stream());
  backend::detail::DeviceContext::require_successful_launch(
      "compound SwiGLU KAT forward");
  backend::detail::launch_device_swiglu_backward(
      device_up.data(), device_gate.data(), device_gradient.data(),
      up_gradient.data(), gate_gradient.data(), 1U, 3U, status.data(),
      context.stream());
  backend::detail::DeviceContext::require_successful_launch(
      "compound SwiGLU KAT backward");
  std::array<float, 3U> actual_output{};
  std::array<float, 3U> actual_up{};
  std::array<float, 3U> actual_gate{};
  std::array<std::uint32_t, 1U> actual_status{};
  output.download(actual_output, context.stream());
  up_gradient.download(actual_up, context.stream());
  gate_gradient.download(actual_gate, context.stream());
  status.download(actual_status, context.stream());
  context.synchronize();
  // Then: exact independently derived forward and direct-gradient words,
  // including signed zero.
  constexpr std::array<std::uint32_t, 3U> expected_output{0x80000000U, 0U,
                                                          0x43800000U};
  constexpr std::array<std::uint32_t, 3U> expected_up{0x80000000U, 0U,
                                                      0x44800000U};
  constexpr std::array<std::uint32_t, 3U> expected_gate{0U, 0x42000000U,
                                                        0x41800000U};
  CHECK(actual_status.front() == 0U);
  support::require_bitwise_repeat(
      actual_output, std::bit_cast<std::array<float, 3U>>(expected_output),
      "compound forward KAT");
  support::require_bitwise_repeat(
      actual_up, std::bit_cast<std::array<float, 3U>>(expected_up),
      "compound up-gradient KAT");
  support::require_bitwise_repeat(
      actual_gate, std::bit_cast<std::array<float, 3U>>(expected_gate),
      "compound gate-gradient KAT");
  // Standalone SiLU launches retain the same raw gates and upstream values.
  const auto verify_silu_kat =
      [&](const char *launch_name, backend::detail::DeviceBuffer<float> &buffer,
          std::array<float, 3U> &actual,
          const std::array<std::uint32_t, 3U> &expected_words, const char *role,
          auto &&launch) {
        launch();
        backend::detail::DeviceContext::require_successful_launch(launch_name);
        buffer.download(actual, context.stream());
        status.download(actual_status, context.stream());
        context.synchronize();
        CHECK(actual_status.front() == 0U);
        support::require_bitwise_repeat(
            actual, std::bit_cast<std::array<float, 3U>>(expected_words), role);
      };
  verify_silu_kat("standalone SiLU KAT forward", output, actual_output,
                  {0x80000000U, 0U, 0x43000000U}, "standalone SiLU forward KAT",
                  [&] {
                    backend::detail::launch_device_silu_forward(
                        device_gate.data(), output.data(), 1U, 3U,
                        status.data(), context.stream());
                  });
  verify_silu_kat(
      "standalone SiLU KAT backward", gate_gradient, actual_gate,
      {0U, 0x41000000U, 0x41000000U}, "standalone SiLU gate-gradient KAT", [&] {
        backend::detail::launch_device_silu_backward(
            device_gate.data(), device_gradient.data(), gate_gradient.data(),
            1U, 3U, status.data(), context.stream());
      });
}

} // namespace
