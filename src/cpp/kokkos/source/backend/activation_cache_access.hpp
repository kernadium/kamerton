#pragma once

#include <array>
#include <utility>

#include "backend_execution_internal.hpp"
#include "kamerton/kokkos/backend/dense_forward.hpp"
#include "kamerton/kokkos/backend/matrix_multiplication.hpp"
#include "kamerton/kokkos/backend/residual_forward.hpp"
#include "kamerton/kokkos/backend/rms_norm_forward.hpp"
#include "kamerton/kokkos/backend/swiglu_forward.hpp"

namespace kamerton::kokkos::backend::detail {

/** Private construction after complete engine-owned snapshot authentication.
 * These results retain an explicit no-forward-arithmetic restoration route.
 */
class ActivationCacheAccess final {
public:
  template <DeviceComputeElement Element>
  static BasicDeviceMatrixMultiplicationResult<Element>
  projection(DeviceStorage<Element> values,
             ::kamerton::configuration::TensorShape shape,
             DeviceRouteEvidence route) {
    return BasicDeviceMatrixMultiplicationResult<Element>(
        std::move(values), shape, {.left = canonical, .right = transposed},
        std::move(route));
  }
  // Reuses the existing private backend friend so result headers remain
  // untouched pending the result-type decision.
  template <DeviceComputeElement Element>
  static BasicDeviceMatrixMultiplicationResult<Element>
  matrix_product(DeviceStorage<Element> values,
                 ::kamerton::configuration::TensorShape shape,
                 contracts::TensorViewClass left_class,
                 contracts::TensorViewClass right_class,
                 DeviceRouteEvidence route) {
    return BasicDeviceMatrixMultiplicationResult<Element>(
        std::move(values), shape, {.left = left_class, .right = right_class},
        std::move(route));
  }
  template <DeviceComputeElement Element>
  static BasicDeviceDenseForwardResult<Element>
  dense(DeviceStorage<Element> values,
        ::kamerton::configuration::TensorShape shape,
        DeviceRouteEvidence route) {
    return BasicDeviceDenseForwardResult<Element>(
        std::move(values), shape,
        {.input = canonical, .weight = canonical, .bias = canonical},
        std::move(route));
  }
  template <DeviceComputeElement Element>
  static BasicDeviceDenseForwardResult<Element>
  dense_forward(DeviceStorage<Element> values,
                ::kamerton::configuration::TensorShape shape,
                contracts::TensorViewClass input_class,
                contracts::TensorViewClass weight_class,
                contracts::TensorViewClass bias_class,
                DeviceRouteEvidence route) {
    return BasicDeviceDenseForwardResult<Element>(
        std::move(values), shape,
        {.input = input_class, .weight = weight_class, .bias = bias_class},
        std::move(route));
  }
  template <DeviceComputeElement Element>
  static BasicDeviceRmsNormForwardResult<Element> normalization(
      DeviceStorage<Element> values, const DeviceFloatStorage &mean_square,
      const DeviceFloatStorage &inverse_root,
      ::kamerton::configuration::TensorShape shape, DeviceRouteEvidence route) {
    const ::kamerton::configuration::TensorShape statistics(
        std::array{shape.dimension(0U)});
    return BasicDeviceRmsNormForwardResult<Element>(
        {
            .normalized = std::move(values),
            .mean_square = mean_square,
            .inverse_root_mean_square = inverse_root,
        },
        {
            .normalized = shape,
            .mean_square = statistics,
            .inverse_root_mean_square = statistics,
        },
        {.residual_stream = canonical, .normalization_scale = canonical},
        std::move(route));
  }
  template <DeviceComputeElement Element>
  static BasicDeviceSwiGluForwardResult<Element>
  swiglu(DeviceStorage<Element> values,
         ::kamerton::configuration::TensorShape shape,
         BasicDeviceTensorView<Element> up, BasicDeviceTensorView<Element> gate,
         const DeviceRouteEvidence &route) {
    return BasicDeviceSwiGluForwardResult<Element>(
        {
            .gated_activation = std::move(values),
            .gated_activation_shape = shape,
        },
        {
            .up_projection = std::move(up),
            .gate_projection = std::move(gate),
        },
        swiglu_backward_cache_refusal, route, BackwardCacheAuthorityKey{});
  }
  template <DeviceComputeElement Element>
  static BasicDeviceResidualForwardResult<Element>
  residual(DeviceStorage<Element> values,
           ::kamerton::configuration::TensorShape shape,
           DeviceRouteEvidence route) {
    return BasicDeviceResidualForwardResult<Element>(
        std::move(values), shape,
        {.residual_stream = canonical, .down_projection = canonical},
        std::move(route));
  }

private:
  static constexpr auto canonical =
      contracts::TensorViewClass::contiguous_zero_offset_row_major;
  static constexpr auto transposed =
      contracts::TensorViewClass::transposed_or_permuted_zero_offset;
};

} // namespace kamerton::kokkos::backend::detail
