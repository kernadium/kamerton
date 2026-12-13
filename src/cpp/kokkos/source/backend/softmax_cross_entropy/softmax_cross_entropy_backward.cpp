#include "kamerton/kokkos/backend/softmax_cross_entropy_backward.hpp"

#include <cstdint>
#include <utility>

#include "../backend_execution_internal.hpp"
#include "softmax_cross_entropy_internal.hpp"

namespace kamerton::kokkos::backend {
namespace {

constexpr detail::BackwardPhaseSpecs softmax_backward_phases{
    .preflight = detail::make_status_phase({
        "kamerton_device_softmax_cross_entropy_backward_input_preflight",
        "Kokkos softmax-cross-entropy-backward preflight launch",
        "Kamerton execution softmax-cross-entropy-backward preflight",
        "execution Kokkos softmax-cross-entropy backward input preflight",
    }),
    .differentiate = detail::make_status_phase({
        "kamerton_device_softmax_cross_entropy_backward",
        "Kokkos softmax-cross-entropy-backward launch",
        "Kamerton execution softmax-cross-entropy-backward completion",
        "execution Kokkos softmax-cross-entropy backward",
    }),
};

template <DeviceComputeElement Element>
void require_backward_shapes(
    const BasicDeviceSoftmaxCrossEntropyForwardResult<Element> &forward_result,
    const DeviceUInt32TensorView &class_index,
    const DeviceTensorView &loss_gradient) {
  if (class_index.descriptor().shape().rank() != 1U) {
    throw DeviceError(DeviceErrorCode::rank_mismatch,
                      "softmax-cross-entropy class index must have rank one");
  }
  if (loss_gradient.descriptor().shape().rank() != 0U) {
    throw DeviceError(DeviceErrorCode::rank_mismatch,
                      "softmax-cross-entropy gradient must have rank zero");
  }
  if (forward_result.outputs().softmax_probability_shape.dimension(0U) !=
      class_index.descriptor().shape().dimension(0U)) {
    throw DeviceError(DeviceErrorCode::dimension_mismatch,
                      "softmax-cross-entropy class-index length differs from "
                      "batch");
  }
}

// GRAPH-001 backward_equations.losses.softmax_cross_entropy times the
// upstream loss gradient, evaluated in fp32 (NUMERICS-001
// operation_table.losses) and rounded once at its store:
//   logits_gradient[b,o] = ((softmax_probability[b,o] - one_hot[b,o])
//                           / batch_size) * loss_gradient
// where one_hot[b,o] is 1 exactly when o = class_index[b], otherwise 0.
template <DeviceComputeElement Element> struct SoftmaxBackwardProgram final {
  DeviceStorage<Element> logits_gradient;
  detail::DeviceStatusStorage nonfinite_status;
  detail::DeviceBoundTensor<ConstDeviceUInt32Storage> class_index;
  detail::DeviceBoundTensor<ConstDeviceFloatStorage> loss_gradient;
  ConstDeviceFloatStorage softmax_probability;
  std::uint64_t batch_size{};
  std::uint64_t output_width{};
  std::uint64_t probability_count{};

  KOKKOS_INLINE_FUNCTION void
  preflight(const std::uint64_t logical_index) const {
    detail::check_input(softmax_probability(logical_index), nonfinite_status);
    if (logical_index < batch_size) {
      const std::uint32_t selected_class =
          class_index.raw_vector(logical_index);
      detail::record_class_index_status(selected_class, output_width,
                                        nonfinite_status);
    }
    if (logical_index == 0U) {
      static_cast<void>(
          loss_gradient.load_linear(logical_index, nonfinite_status));
    }
  }

  KOKKOS_INLINE_FUNCTION void
  differentiate(const std::uint64_t logical_index) const {
    const std::uint64_t batch_index = logical_index / output_width;
    const std::uint64_t output_index = logical_index % output_width;
    const float probability = softmax_probability(logical_index);
    const std::uint32_t selected_class = class_index.raw_vector(batch_index);
    const float upstream = loss_gradient.load_linear(0U, nonfinite_status);
    detail::check_input(probability, nonfinite_status);
    detail::record_class_index_status(selected_class, output_width,
                                      nonfinite_status);
    const float selected_indicator =
        output_index == static_cast<std::uint64_t>(selected_class) ? 1.0F
                                                                   : 0.0F;
    const float centered_probability = detail::check_arithmetic(
        probability - selected_indicator, nonfinite_status);
    const float mean_gradient = detail::check_arithmetic(
        centered_probability / static_cast<float>(batch_size),
        nonfinite_status);
    logits_gradient(logical_index) = detail::checked_stored_value<Element>(
        mean_gradient * upstream, nonfinite_status);
  }
};

template <DeviceComputeElement Element>
SoftmaxBackwardProgram<Element> make_softmax_backward_program(
    const ::kamerton::configuration::TensorShape &probability_shape,
    const ConstDeviceFloatStorage &softmax_probability,
    const DeviceUInt32TensorView &class_index,
    const DeviceTensorView &loss_gradient) {
  const std::uint64_t batch_size = probability_shape.dimension(0U);
  const std::uint64_t output_width = probability_shape.dimension(1U);
  const std::uint64_t probability_count =
      probability_shape.checked_element_count();
  DeviceStorage<Element> const logits_gradient =
      detail::make_checked_device_storage<DeviceStorage<Element>>(
          probability_shape,
          {
              .extent_role = "softmax-cross-entropy logits gradient",
              .allocation_label =
                  "kamerton_kokkos_softmax_cross_entropy_logits_gradient",
          });
  const detail::DeviceStatusStorage nonfinite_status(
      "kamerton_kokkos_softmax_cross_entropy_backward_status");

  return {
      .logits_gradient = logits_gradient,
      .nonfinite_status = nonfinite_status,
      .class_index = detail::bind_device_tensor(class_index),
      .loss_gradient = detail::bind_device_tensor(loss_gradient),
      .softmax_probability = softmax_probability,
      .batch_size = batch_size,
      .output_width = output_width,
      .probability_count = probability_count,
  };
}

template <DeviceComputeElement Element>
DeviceRouteEvidence softmax_backward_route() {
  return detail::kernel_route_evidence<Element>({
      .fp32_numeric_route = "kokkos_range_policy_softmax_cross_"
                            "entropy_backward_fp32",
      .bf16_numeric_route = "kokkos_range_policy_softmax_cross_"
                            "entropy_backward_bf16_rne_fp32_probability",
      .reduction_route =
          "probability_minus_one_hot_then_batch_divide_then_upstream_no_"
          "reduction_no_floating_atomics",
  });
}

} // namespace

template <DeviceComputeElement Element>
BasicDeviceSoftmaxCrossEntropyBackwardResult<Element>::
    BasicDeviceSoftmaxCrossEntropyBackwardResult(
        DeviceStorage<Element> logits_gradient,
        ::kamerton::configuration::TensorShape logits_gradient_shape,
        SourceViewClasses source_view_classes, DeviceRouteEvidence route)
    : logits_gradient_(std::move(logits_gradient)),
      logits_gradient_shape_(logits_gradient_shape),
      softmax_probability_view_class_(source_view_classes.softmax_probability),
      class_index_view_class_(source_view_classes.class_index),
      loss_gradient_view_class_(source_view_classes.loss_gradient),
      route_(std::move(route)) {}

template <DeviceComputeElement Element>
BasicDeviceSoftmaxCrossEntropyBackwardResult<Element>
device_softmax_cross_entropy_backward(
    BasicDeviceSoftmaxCrossEntropyForwardResult<Element> &forward_result,
    const DeviceUInt32TensorView &class_index,
    const DeviceTensorView &loss_gradient) {
  // Private shape state remains inspectable after consumption so structural
  // refusal precedence does not depend on cache freshness.
  require_backward_shapes(forward_result, class_index, loss_gradient);
  const DeviceFloatStorage &probability =
      forward_result.backward_cache().require();

  const auto &probability_shape =
      forward_result.outputs().softmax_probability_shape;
  auto program = make_softmax_backward_program<Element>(
      probability_shape, probability, class_index, loss_gradient);

  // All input status remains retryable before cache consumption; consumption
  // commits exactly at arithmetic entry.
  detail::execute_preflight_consume_differentiate(
      program, program.probability_count, softmax_backward_phases,
      [&] {
        forward_result.consume_backward_cache(
            detail::BackwardCacheAuthorityKey{});
      },
      detail::require_softmax_status);

  return BasicDeviceSoftmaxCrossEntropyBackwardResult<Element>(
      std::move(program.logits_gradient), probability_shape,
      typename BasicDeviceSoftmaxCrossEntropyBackwardResult<
          Element>::SourceViewClasses{
          .softmax_probability =
              contracts::TensorViewClass::contiguous_zero_offset_row_major,
          .class_index = class_index.descriptor().view_class(),
          .loss_gradient = loss_gradient.descriptor().view_class(),
      },
      softmax_backward_route<Element>());
}

template class BasicDeviceSoftmaxCrossEntropyBackwardResult<float>;
template class BasicDeviceSoftmaxCrossEntropyBackwardResult<DeviceBFloat16>;
template BasicDeviceSoftmaxCrossEntropyBackwardResult<float>
device_softmax_cross_entropy_backward(DeviceSoftmaxCrossEntropyForwardResult &,
                                      const DeviceUInt32TensorView &,
                                      const DeviceTensorView &);
template BasicDeviceSoftmaxCrossEntropyBackwardResult<DeviceBFloat16>
device_softmax_cross_entropy_backward(
    BasicDeviceSoftmaxCrossEntropyForwardResult<DeviceBFloat16> &,
    const DeviceUInt32TensorView &, const DeviceTensorView &);

} // namespace kamerton::kokkos::backend
