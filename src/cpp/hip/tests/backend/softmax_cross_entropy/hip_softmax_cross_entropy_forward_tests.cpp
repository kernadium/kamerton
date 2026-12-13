#include "doctest/doctest.h"

#include <array>
#include <bit>
#include <cstdint>
#include <vector>

#include "../../../source/backend/hip_device/hip_device_resources.hpp"
#include "../../../source/backend/hip_device/hip_device_validation.hpp"
#include "../../../source/backend/softmax_cross_entropy/softmax_cross_entropy_backward_kernel.hpp"
#include "../../../source/backend/softmax_cross_entropy/softmax_cross_entropy_forward_kernel.hpp"
#include "../../kernels/softmax_log1p_test_support.hpp"
#include "../hip_device_test_support.hpp"

namespace backend = kamerton::hip::backend;
namespace configuration = kamerton::configuration;
namespace dtypes = kamerton::dtypes;
namespace support = kamerton::hip::backend::test_support;

namespace {

struct SoftmaxKernelResult final {
  dtypes::OwnedTensor<float> loss_tensor;
  dtypes::OwnedTensor<float> probability_tensor;

  [[nodiscard]] const dtypes::OwnedTensor<float> &loss() const noexcept {
    return loss_tensor;
  }
  [[nodiscard]] const dtypes::OwnedTensor<float> &
  softmax_probability() const noexcept {
    return probability_tensor;
  }
};

[[nodiscard]] SoftmaxKernelResult
run_softmax_kernel(const dtypes::TensorView<float> &logits,
                   const dtypes::TensorView<std::uint32_t> &class_index) {
  namespace device = backend::detail;
  const auto rows =
      static_cast<std::uint32_t>(logits.descriptor().shape().dimension(0U));
  const auto cols =
      static_cast<std::uint32_t>(logits.descriptor().shape().dimension(1U));
  const device::DeviceContext context;
  const auto staged_logits = device::stage_physical_storage(logits);
  const auto staged_classes = device::stage_physical_storage(class_index);
  device::DeviceBuffer<float> d_logits(staged_logits.size());
  device::DeviceBuffer<std::uint32_t> d_classes(staged_classes.size());
  device::DeviceBuffer<float> d_prob(std::size_t{rows} * cols);
  device::DeviceBuffer<float> d_loss(1U);
  device::DeviceBuffer<std::uint32_t> status(1U);
  d_logits.upload(staged_logits, context.stream());
  d_classes.upload(staged_classes, context.stream());
  status.zero(context.stream(), "softmax forward kernel test status");
  const auto &logit_desc = logits.descriptor();
  const auto &class_desc = class_index.descriptor();
  device::launch_device_softmax_cross_entropy_forward(
      {.values = d_logits.data(),
       .offset = logit_desc.storage_offset_elements(),
       .row_stride = logit_desc.strides_elements()[0U],
       .column_stride = logit_desc.strides_elements()[1U]},
      {.values = d_classes.data(),
       .offset = class_desc.storage_offset_elements(),
       .stride = class_desc.strides_elements()[0U]},
      d_prob.data(), d_loss.data(), rows, cols, status.data(),
      context.stream());
  device::DeviceContext::require_successful_launch(
      "softmax forward kernel test launch");
  std::vector<float> loss(1U);
  std::vector<float> probability(std::size_t{rows} * cols);
  std::array<std::uint32_t, 1U> status_word{};
  d_loss.download(loss, context.stream());
  d_prob.download(probability, context.stream());
  status.download(status_word, context.stream());
  context.synchronize();
  CHECK(status_word.front() == 0U);
  return {
      .loss_tensor = dtypes::OwnedTensor<float>(std::move(loss),
                                                configuration::TensorShape({})),
      .probability_tensor = dtypes::OwnedTensor<float>(
          std::move(probability), logits.descriptor().shape()),
  };
}

TEST_CASE("Should preserve finite subnormal and off-grid FP32 probabilities "
          "when device softmax forward runs") {
  // Given: a BF16 logit pair whose softmax probabilities are off-grid FP32,
  // and a shifted logit pair whose exponential is an FP32 subnormal.
  namespace device = backend::detail;
  device::Stream stream;
  device::DeviceBuffer<std::uint16_t> bf16_logits(2U);
  device::DeviceBuffer<std::uint32_t> classes(1U), status(1U);
  device::DeviceBuffer<float> probability(2U), loss(1U);
  const std::array<std::uint16_t, 2U> logits_bits{0x0000U, 0xbec0U};
  const std::array<std::uint32_t, 1U> zero{0U};
  bf16_logits.upload(logits_bits, stream.get());
  classes.upload(zero, stream.get());
  status.upload(zero, stream.get());
  // When: the producing BF16 graph softmax kernel executes on device.
  device::launch_device_softmax_cross_entropy_forward(
      {.values = {bf16_logits.data(), device::ComputeStorage::bfloat16},
       .offset = 0U,
       .row_stride = 2U,
       .column_stride = 1U},
      {.values = classes.data(), .offset = 0U, .stride = 1U},
      probability.data(), loss.data(), 1U, 2U, status.data(), stream.get());
  device::DeviceContext::require_successful_launch(
      "BF16 softmax native-statistic guard");
  std::array<float, 2U> values{};
  std::array<std::uint32_t, 1U> status_values{};
  probability.download(values, stream.get());
  status.download(status_values, stream.get());
  stream.synchronize();
  // Then: off-grid FP32 probabilities and FP32 subnormals are preserved.
  CHECK(status_values[0U] == 0U);
  for (const float value : values) {
    CHECK(value > 0.0F);
    CHECK(value < 1.0F);
    CHECK((std::bit_cast<std::uint32_t>(value) & 0xffffU) != 0U);
  }
  const std::array<float, 2U> subnormal_logits{0.0F, -100.0F};
  const auto subnormal_result = run_softmax_kernel(
      support::contiguous(subnormal_logits,
                          std::array<std::uint64_t, 2U>{1U, 2U}),
      support::contiguous(zero, std::array<std::uint64_t, 1U>{1U}));
  const std::uint32_t bits = std::bit_cast<std::uint32_t>(
      subnormal_result.softmax_probability().values()[1U]);
  CHECK(bits > 0U);
  CHECK(bits < 0x0080'0000U);
}

TEST_CASE("Should preserve binary32 log1p precision and tied maxima symmetry "
          "when device softmax forward runs on four columns") {
  // Given: confident, tied-maxima, and mixed 4-column rows executed on the HIP
  // device softmax forward kernel.
  // When: the device kernel computes pure-binary32 log1pf loss and
  // probabilities for each 4-column input.
  // Then: every device loss and probability matches independent binary64 math
  // within 2 ULPs, and tied maxima publish identical probability bits.
  kamerton::hip::kernel_tests::verify_four_column_log1p_softmax(
      [](const auto &logits, const auto &class_index) {
        return run_softmax_kernel(logits, class_index);
      });
}

TEST_CASE("Should preserve finite subnormal gradient when device softmax "
          "cross entropy backward runs on the BF16 route") {
  // Given: BF16 logits whose rare-class probability is a finite subnormal in
  // BF16 (-90) and in FP32 (-100), with class 0 selected and unit upstream.
  namespace device = backend::detail;
  const device::DeviceContext context;
  const std::array<std::uint16_t, 2U> bf16_subnormal_logits{0x0000U, 0xc2b4U};
  const std::array<std::uint16_t, 2U> fp32_subnormal_logits{0x0000U, 0xc2c8U};
  const std::array<std::uint32_t, 1U> target_class{0U};
  const std::array<float, 1U> upstream{1.0F};
  device::DeviceBuffer<std::uint16_t> d_logits(2U);
  device::DeviceBuffer<std::uint32_t> d_class(1U);
  device::DeviceBuffer<float> d_probability(2U);
  device::DeviceBuffer<float> d_loss(1U);
  device::DeviceBuffer<float> d_upstream(1U);
  device::DeviceBuffer<std::uint16_t> d_grad_bf16(2U);
  device::DeviceBuffer<float> d_grad_fp32(2U);
  device::DeviceBuffer<std::uint32_t> status(1U);
  d_class.upload(target_class, context.stream());
  d_upstream.upload(upstream, context.stream());
  const device::DeviceUInt32VectorView class_view{
      .values = d_class.data(), .offset = 0U, .stride = 1U};
  const device::DeviceTensorView upstream_view{.values = d_upstream.data(),
                                               .offset = 0U,
                                               .dimensions = {},
                                               .strides = {},
                                               .rank = 0U};

  // When: forward populates the retained probability buffer and backward writes
  // the rare-class gradient to BF16 storage and FP32 storage.
  d_logits.upload(bf16_subnormal_logits, context.stream());
  status.zero(context.stream(), "bf16 softmax backward subnormal status");
  device::launch_device_softmax_cross_entropy_forward(
      {.values = {d_logits.data(), device::ComputeStorage::bfloat16},
       .offset = 0U,
       .row_stride = 2U,
       .column_stride = 1U},
      class_view, d_probability.data(), d_loss.data(), 1U, 2U, status.data(),
      context.stream());
  device::launch_device_softmax_cross_entropy_backward(
      d_probability.data(), class_view, upstream_view,
      {d_grad_bf16.data(), device::ComputeStorage::bfloat16}, 1U, 2U,
      status.data(), context.stream());
  std::array<std::uint16_t, 2U> bf16_grad{};
  std::array<std::uint32_t, 1U> bf16_status{};
  d_grad_bf16.download(bf16_grad, context.stream());
  status.download(bf16_status, context.stream());

  d_logits.upload(fp32_subnormal_logits, context.stream());
  status.zero(context.stream(), "fp32 softmax backward subnormal status");
  device::launch_device_softmax_cross_entropy_forward(
      {.values = {d_logits.data(), device::ComputeStorage::bfloat16},
       .offset = 0U,
       .row_stride = 2U,
       .column_stride = 1U},
      class_view, d_probability.data(), d_loss.data(), 1U, 2U, status.data(),
      context.stream());
  device::launch_device_softmax_cross_entropy_backward(
      d_probability.data(), class_view, upstream_view, d_grad_fp32.data(), 1U,
      2U, status.data(), context.stream());
  std::array<float, 2U> fp32_grad{};
  std::array<std::uint32_t, 1U> fp32_status{};
  d_grad_fp32.download(fp32_grad, context.stream());
  status.download(fp32_status, context.stream());
  context.synchronize();

  // Then: neither BF16 nor FP32 subnormal rare-class gradients flush to zero.
  CHECK(bf16_status.front() == 0U);
  CHECK(bf16_grad[1U] > 0U);
  CHECK(bf16_grad[1U] < 0x0080U);
  CHECK(fp32_status.front() == 0U);
  const std::uint32_t fp32_bits = std::bit_cast<std::uint32_t>(fp32_grad[1U]);
  CHECK(fp32_bits > 0U);
  CHECK(fp32_bits < 0x0080'0000U);
}

} // namespace
