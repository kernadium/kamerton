#include "doctest/doctest.h"

#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <type_traits>

#include "../../../source/backend/hip_device/hip_device_executor.hpp"
#include "../hip_device_execution_test_support.hpp"
#include "../hip_device_test_support.hpp"
#include "hip_residual_graph_test_support.hpp"

namespace backend = kamerton::hip::backend;
namespace configuration = kamerton::configuration;
namespace dtypes = kamerton::dtypes;
namespace graph_support = kamerton::hip::backend::graph_test_support;
namespace kernels = kamerton::hip::kernels;
namespace support = kamerton::hip::backend::test_support;

namespace {

TEST_CASE("Should refuse a selected graph loss when target preflight is "
          "invalid") {
  // Given: one valid output graph plus target dtype, rank, dimension, range,
  // finite-domain, loss-identity, and route violations.
  const graph_support::PositiveStrideOutputHeadFixture fixture;
  const backend::DeviceOutputProjectedResidualGraphForwardRequest output =
      fixture.output_projected_request();
  const std::array<float, 6U> mse_storage{0, 1, 2, 3, 4, 5};
  const std::array<float, 3U> narrow_mse_storage{0, 1, 2};
  const std::array<float, 6U> nonfinite_mse_storage{
      0, 1, 2, 3, std::numeric_limits<float>::infinity(), 5};
  const std::array<std::uint32_t, 2U> class_storage{0U, 1U};
  const std::array<std::uint32_t, 2U> invalid_class_storage{0U, 3U};
  const auto mse = support::contiguous(mse_storage, {2, 3});
  const auto class_index = support::contiguous(class_storage, {2});
  const auto request = [&](configuration::LossIdentity loss_identity,
                           backend::DeviceGraphLossTarget target) {
    return backend::DeviceGraphLossForwardRequest{
        .graph = output,
        .loss_identity = loss_identity,
        .target = target,
    };
  };
  const auto execution = support::bf16_device_execution();
  const auto wrong_provider = support::device_execution(
      "unknown_provider_a", configuration::NumericDataType::bf16);
  const auto unsupported_fp32 = support::device_execution(
      "unknown_provider_b", configuration::NumericDataType::fp32);
  const auto require_kernel = [&](configuration::LossIdentity loss_identity,
                                  backend::DeviceGraphLossTarget target,
                                  const auto &route_configuration,
                                  kernels::KernelErrorCode code) {
    support::require_kernel_error(
        [&] {
          static_cast<void>(support::device_executor().graph_loss_forward(
              request(loss_identity, target), route_configuration));
        },
        code);
  };

  // When: require_kernel exercises the stated case inputs.
  // Then: frozen identity selects dtype first, then target rank and
  // dimensions/range, before route admission, loss launch or publication.
  require_kernel(configuration::LossIdentity::mean_squared_error,
                 backend::DeviceGraphLossTarget(class_index), wrong_provider,
                 kernels::KernelErrorCode::unsupported_source_dtype);
  require_kernel(configuration::LossIdentity::softmax_cross_entropy,
                 backend::DeviceGraphLossTarget(mse), wrong_provider,
                 kernels::KernelErrorCode::unsupported_source_dtype);
  require_kernel(
      configuration::LossIdentity::mean_squared_error,
      backend::DeviceGraphLossTarget(support::contiguous(mse_storage, {6})),
      wrong_provider, kernels::KernelErrorCode::rank_mismatch);
  require_kernel(configuration::LossIdentity::softmax_cross_entropy,
                 backend::DeviceGraphLossTarget(
                     support::contiguous(class_storage, {1, 2})),
                 wrong_provider, kernels::KernelErrorCode::rank_mismatch);
  require_kernel(configuration::LossIdentity::mean_squared_error,
                 backend::DeviceGraphLossTarget(
                     support::contiguous(narrow_mse_storage, {1, 3})),
                 execution, kernels::KernelErrorCode::shape_mismatch);
  require_kernel(
      configuration::LossIdentity::softmax_cross_entropy,
      backend::DeviceGraphLossTarget(support::contiguous(class_storage, {1})),
      execution, kernels::KernelErrorCode::dimension_mismatch);
  require_kernel(configuration::LossIdentity::softmax_cross_entropy,
                 backend::DeviceGraphLossTarget(
                     support::contiguous(invalid_class_storage, {2})),
                 execution, kernels::KernelErrorCode::class_index_out_of_range);
  CHECK_THROWS_AS(
      static_cast<void>(support::device_executor().graph_loss_forward(
          request(static_cast<configuration::LossIdentity>(255U),
                  backend::DeviceGraphLossTarget(mse)),
          execution)),
      configuration::ConfigurationError);
  support::require_nonfinite_error([&] {
    static_cast<void>(support::device_executor().graph_loss_forward(
        request(configuration::LossIdentity::mean_squared_error,
                backend::DeviceGraphLossTarget(
                    support::contiguous(nonfinite_mse_storage, {2, 3}))),
        execution));
  });
  for (const auto *bad_route : std::array{&wrong_provider, &unsupported_fp32}) {
    support::require_backend_error(
        [&] {
          static_cast<void>(support::device_executor().graph_loss_forward(
              request(configuration::LossIdentity::mean_squared_error,
                      backend::DeviceGraphLossTarget(mse)),
              *bad_route));
        },
        backend::DeviceBackendErrorCode::unsupported_execution_configuration);
  }
}

[[nodiscard]] backend::DeviceGraphLossForwardRequest
mse_loss_request(const graph_support::ScalarResidualGraphFixture &fixture,
                 const dtypes::TensorView<float> &output_weight) {
  const auto &scalar = fixture.scalar();
  return {
      .graph = fixture.output_head_request(
          fixture.zero_graph(scalar.zero_matrix(), scalar.one_matrix()),
          scalar.one_scale(), output_weight, std::nullopt),
      .loss_identity = configuration::LossIdentity::mean_squared_error,
      .target = backend::DeviceGraphLossTarget(scalar.one_matrix()),
  };
}

TEST_CASE("Should preserve a selected graph loss when backward preflight "
          "refuses") {
  // Given: one retained MSE authority over a minimal finite complete graph.
  const graph_support::ScalarResidualGraphFixture fixture;
  const backend::DeviceGraphLossForwardRequest request =
      mse_loss_request(fixture, fixture.scalar().one_matrix());
  const auto execution = support::bf16_device_execution();
  const auto wrong_device = support::wrong_gpu_device_execution();
  backend::HipDeviceExecutor owner;
  backend::HipDeviceExecutor foreign_executor;
  auto forward = owner.graph_loss_forward(request, execution);

  // When: support::require_backend_error exercises the stated case inputs.
  // Then: route and owner refusals leave the exact retained target/cache
  // usable, and public evidence cannot alter the privately frozen dispatch.
  support::require_backend_error(
      [&] {
        static_cast<void>(owner.graph_loss_backward(forward, wrong_device));
      },
      backend::DeviceBackendErrorCode::unsupported_execution_configuration);
  support::require_backend_error(
      [&] {
        static_cast<void>(
            foreign_executor.graph_loss_backward(forward, execution));
      },
      backend::DeviceBackendErrorCode::stale_or_missing_activation_cache);
  static_assert(!std::is_reference_v<decltype(forward.loss_identity())>);
  auto observed_identity = forward.loss_identity();
  CHECK(observed_identity == configuration::LossIdentity::mean_squared_error);
  observed_identity = configuration::LossIdentity::softmax_cross_entropy;
  CHECK(observed_identity ==
        configuration::LossIdentity::softmax_cross_entropy);
  const auto result = owner.graph_loss_backward(forward, execution);
  CHECK(result.loss_identity ==
        configuration::LossIdentity::mean_squared_error);
  CHECK(result.blocks.size() == 1U);
  CHECK_FALSE(result.output_projection_bias_gradient.has_value());
  support::require_backend_error(
      [&] { static_cast<void>(owner.graph_loss_backward(forward, execution)); },
      backend::DeviceBackendErrorCode::stale_or_missing_activation_cache);
}

TEST_CASE("Should consume a selected graph loss when chained backward "
          "arithmetic overflows") {
  // Given: a finite zero-output MSE graph whose retained maximum output weight
  // overflows only when the unit-loss gradient reaches output-head reverse.
  const graph_support::ScalarResidualGraphFixture fixture;
  const backend::DeviceGraphLossForwardRequest request =
      mse_loss_request(fixture, fixture.scalar().maximum_gradient());

  // When: support::require_overflow_consumes_cache exercises the stated case.
  // Then: downstream status blocks every publication and the complete
  // loss/target/output authority remains consumed.
  support::require_overflow_consumes_cache(
      [&](auto &executor, const auto &execution) {
        return executor.graph_loss_forward(request, execution);
      },
      [&](auto &executor, auto &forward, const auto &execution) {
        return executor.graph_loss_backward(forward, execution);
      });
}

} // namespace
