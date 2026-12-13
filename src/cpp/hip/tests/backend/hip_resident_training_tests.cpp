#include "doctest/doctest.h"

#include "../../source/backend/hip_device/hip_device_executor.hpp"
#include "../../source/backend/optimizer_device/optimizer_device_port.hpp"
#include "hip_device_test_support.hpp"

namespace {
namespace backend = kamerton::hip::backend;
namespace configuration = kamerton::configuration;
namespace support = backend::test_support;
namespace port = kamerton::hip::optimizer::device_port;

void exercise_resident_parameters(
    const configuration::ExecutionConfiguration &execution,
    configuration::LossIdentity loss_identity) {
  // Given: a complete graph with hipBLASLt-supported widths (16) and parameter
  // views retaining their backing owners.
  constexpr std::uint64_t width = 16U;
  std::array<float, 2U * width> input{};
  std::array<float, width * width> identity{};
  std::array<float, width> scale{};
  std::array<float, 3U * width> weight{};
  for (std::size_t index = 0U; index < input.size(); ++index) {
    input[index] = static_cast<float>(static_cast<int>(index % 4U) - 1) * 0.25F;
  }
  for (std::size_t row = 0U; row < width; ++row) {
    identity[(row * width) + row] = row == 0U ? 1.0003F : 1.0F;
    scale[row] = 1.0F;
    weight[row] = row == 0U ? 1.0F : 0.0F;
    weight[width + row] = row == 1U ? 1.0F : 0.0F;
    weight[(2U * width) + row] = row % 2U == 0U ? 0.25F : -0.25F;
  }
  const std::array<float, 6U> target{};
  const std::array<std::uint32_t, 2U> class_index{0U, 2U};
  const auto matrix = support::contiguous(
      identity, std::array<std::uint64_t, 2U>{width, width});
  const auto normalization_scale =
      support::contiguous(scale, std::array<std::uint64_t, 1U>{width});
  const std::array blocks{
      support::uniform_residual_block(normalization_scale, matrix)};
  backend::DeviceGraphLossForwardRequest request{
      .graph = {.graph = {.graph = {.input = support::contiguous(
                                        input,
                                        std::array<std::uint64_t, 2U>{2U,
                                                                      width}),
                                    .input_projection_weight = matrix,
                                    .blocks = blocks,
                                    .rms_epsilon = 0.00001},
                          .final_normalization_scale = support::contiguous(
                              scale, std::array<std::uint64_t, 1U>{width})},
                .output_projection_weight = support::contiguous(
                    weight, std::array<std::uint64_t, 2U>{3U, width}),
                .output_projection_bias = std::nullopt},
      .loss_identity = loss_identity,
      .target =
          support::contiguous(target, std::array<std::uint64_t, 2U>{2U, 3U})};
  if (loss_identity == configuration::LossIdentity::softmax_cross_entropy) {
    request.target =
        support::contiguous(class_index, std::array<std::uint64_t, 1U>{2U});
  }
  backend::HipDeviceExecutor executor;
  float loss = 0.0F;
  const auto parameters = [&] {
    auto forward_result = executor.graph_loss_forward(request, execution);
    loss = forward_result.loss().values().front();
    return executor.graph_loss_backward_training(forward_result, execution)
        .parameters;
  }();
  const auto master =
      executor.optimizer_device_port().download_explicit_state_view(
          parameters.input_projection_weight,
          port::TransferPurpose::checkpoint_publication);
  CHECK(std::ranges::equal(master,
                           std::as_bytes(std::span<const float>(identity))));
  // When: a new graph binds those still-owned parameters device to device.
  auto resumed = executor.graph_loss_forward(request, execution, &parameters);
  // Then: values agree and foreign, wrong-width and wrong-dtype views refuse.
  CHECK(resumed.loss().values().front() == loss);
  support::require_bitwise_repeat(resumed.loss().values(),
                                  std::span<const float>(&loss, 1U),
                                  "resident restored loss");
  backend::HipDeviceExecutor foreign;
  CHECK_THROWS_AS(static_cast<void>(foreign.graph_loss_forward(
                      request, execution, &parameters)),
                  port::DevicePortError);
  for (const bool wrong_dtype : {false, true}) {
    auto invalid = parameters;
    invalid.input_projection_weight =
        executor.optimizer_device_port().materialize_fresh_uniform_view(
            {.element = wrong_dtype ? port::StorageElement::unsigned8
                                    : port::StorageElement::binary32,
             .element_count = wrong_dtype ? (width * width) : 1U},
            0U);
    CHECK_THROWS_AS(static_cast<void>(executor.graph_loss_forward(
                        request, execution, &invalid)),
                    port::DevicePortError);
  }
  auto final = executor.graph_loss_forward(request, execution, &parameters);
  CHECK(final.loss().values().front() == loss);
  const auto first_resident =
      executor.graph_loss_backward_resident(resumed, execution);
  const auto second_resident =
      executor.graph_loss_backward_resident(final, execution);
  support::require_bitwise_repeat(first_resident.prediction.values(),
                                  second_resident.prediction.values(),
                                  "resident published prediction");
  support::require_bitwise_repeat(first_resident.input_gradient.values(),
                                  second_resident.input_gradient.values(),
                                  "resident input-gradient");
  auto strided = request;
  strided.graph.graph.graph.input_projection_weight =
      matrix.transpose_rank_two();
  CHECK_THROWS_AS(static_cast<void>(executor.graph_loss_forward(
                      strided, execution, &parameters)),
                  backend::DeviceBackendError);
  // A reusable sequence workspace must not overwrite any outstanding borrow.
  backend::DeviceResidentTrainingWorkspace workspace;
  {
    auto forward =
        executor.graph_loss_forward(request, execution, nullptr, &workspace);
    backend::DeviceResidentTrainingWorkspace foreign_workspace;
    CHECK_THROWS_AS(static_cast<void>(executor.graph_loss_backward_training(
                        forward, execution, &foreign_workspace)),
                    backend::DeviceBackendError);
    const auto borrowed =
        executor.graph_loss_backward_training(forward, execution, &workspace);
    CHECK_THROWS_AS(static_cast<void>(executor.graph_loss_forward(
                        request, execution, &parameters, &workspace)),
                    backend::DeviceBackendError);
    CHECK(borrowed.parameters.blocks.size() == 1U);
  }
  // Once the reverse's borrows are gone, the retained graph may be rebound.
  // Omitting current resident parameters must not restage cached host values.
  CHECK_THROWS_AS(static_cast<void>(executor.graph_loss_forward(
                      request, execution, nullptr, &workspace)),
                  backend::DeviceBackendError);
  auto reused =
      executor.graph_loss_forward(request, execution, &parameters, &workspace);
  CHECK(reused.loss().values().front() == loss);
}

TEST_CASE("Should retain resident FP32 master authority when BF16 compute "
          "destroys reverse temporaries") {
  // Given: the admitted BF16 route uses the graph owner and optimizer port.
  // When: each loss computes and releases resident parameter views.
  for (const auto loss_identity :
       {configuration::LossIdentity::mean_squared_error,
        configuration::LossIdentity::softmax_cross_entropy}) {
    CAPTURE(loss_identity);
    exercise_resident_parameters(support::bf16_device_execution(),
                                 loss_identity);
  }
  // Then: the checks preserve exact masters and refuse foreign borrows.
}

} // namespace
