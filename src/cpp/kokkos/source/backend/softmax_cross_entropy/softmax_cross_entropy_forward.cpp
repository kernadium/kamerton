#include "kamerton/kokkos/backend/softmax_cross_entropy_forward.hpp"

#include <Kokkos_MathematicalFunctions.hpp>

#include <array>
#include <cstdint>
#include <utility>

#include "../backend_execution_internal.hpp"
#include "kamerton/contracts/element_data_type.hpp"
#include "softmax_cross_entropy_internal.hpp"

namespace kamerton::kokkos::backend {
namespace {

template <DeviceComputeElement Element>
void require_softmax_shapes(const BasicDeviceTensorView<Element> &logits,
                            const DeviceUInt32TensorView &class_index) {
  if (logits.descriptor().shape().rank() != 2U) {
    throw DeviceError(DeviceErrorCode::rank_mismatch,
                      "softmax-cross-entropy logits must have rank two");
  }
  if (class_index.descriptor().shape().rank() != 1U) {
    throw DeviceError(DeviceErrorCode::rank_mismatch,
                      "softmax-cross-entropy class index must have rank one");
  }
  if (logits.descriptor().shape().dimension(0U) !=
      class_index.descriptor().shape().dimension(0U)) {
    throw DeviceError(
        DeviceErrorCode::dimension_mismatch,
        "softmax-cross-entropy class-index length differs from batch size");
  }
}

struct SoftmaxRowStatistics final {
  float maximum;
  float denominator;
  float non_maximum_sum;
};

// GRAPH-001 forward_equations.softmax_cross_entropy, evaluated in fp32 by one
// device lane in ascending row and column order (NUMERICS-001
// operation_table.losses); separates only the first argmax column (exp(0)=1)
// so log1p(non_maximum_sum) avoids binary32 log(1 + small) cancellation:
//   maximum[b] = max(logits[b,o] over o)
//   non_maximum_sum[b] = sum_{o != first_argmax} exp(logits[b,o] - maximum[b])
//   denominator[b] = 1 + non_maximum_sum[b]
//   softmax_probability[b,o] = exp(logits[b,o] - maximum[b]) / denominator[b]
//   loss = sum(log1p(non_maximum_sum[b]) + (maximum[b] - logits[b,class[b]])
//              over b) / batch_size
// Both outputs stay fp32.
template <DeviceComputeElement Element> struct SoftmaxForwardProgram final {
  detail::DeviceBoundTensor<ConstDeviceStorage<Element>> logits;
  detail::DeviceBoundTensor<ConstDeviceUInt32Storage> class_index;
  detail::DeviceStatusStorage nonfinite_status;
  std::uint64_t batch_size{};
  std::uint64_t output_width{};
  std::uint64_t probability_count{};
  std::size_t native_probability_count{};
  std::size_t native_output_width{};
  DeviceFloatStorage loss;
  DeviceFloatStorage softmax_probability;
  DeviceFloatStorage row_exponentials;

  KOKKOS_INLINE_FUNCTION void
  preflight(const std::uint64_t logical_index) const {
    static_cast<void>(logits.load_linear(logical_index, nonfinite_status));
    if (logical_index < batch_size) {
      const std::uint32_t selected_class =
          class_index.raw_vector(logical_index);
      detail::record_class_index_status(selected_class, output_width,
                                        nonfinite_status);
    }
  }

  KOKKOS_INLINE_FUNCTION SoftmaxRowStatistics
  row_statistics(const std::uint64_t row) const {
    float row_maximum =
        logits.load_matrix({.row = row, .column = 0U}, nonfinite_status);
    std::uint64_t first_maximum_column = 0U;
    for (std::uint64_t column = 1U; column < output_width; ++column) {
      const float logit =
          logits.load_matrix({.row = row, .column = column}, nonfinite_status);
      if (logit > row_maximum) {
        row_maximum = logit;
        first_maximum_column = column;
      }
      row_maximum = detail::check_arithmetic(row_maximum, nonfinite_status);
    }

    float non_maximum_sum = 0.0F;
    for (std::uint64_t column = 0U; column < output_width; ++column) {
      const float logit = logits.at_matrix({.row = row, .column = column});
      const float shifted_logit =
          detail::check_arithmetic(logit - row_maximum, nonfinite_status);
      const float exponential = detail::check_arithmetic(
          Kokkos::exp(shifted_logit), nonfinite_status);
      row_exponentials(column) = exponential;
      if (column != first_maximum_column) {
        non_maximum_sum = detail::check_arithmetic(
            non_maximum_sum + exponential, nonfinite_status);
      }
    }
    const float denominator =
        detail::check_arithmetic(1.0F + non_maximum_sum, nonfinite_status);

    return {
        .maximum = row_maximum,
        .denominator = denominator,
        .non_maximum_sum = non_maximum_sum,
    };
  }

  KOKKOS_INLINE_FUNCTION void
  // Rule: bugprone-easily-swappable-parameters
  // Reason: Row ordinal and normalization denominator keep their guarded
  // operator roles.
  // Owner: CPP Kokkos
  // NOLINTBEGIN(bugprone-easily-swappable-parameters)
  store_probabilities(const std::uint64_t row, const float denominator) const {
    // NOLINTEND(bugprone-easily-swappable-parameters)
    for (std::uint64_t column = 0U; column < output_width; ++column) {
      const float probability = detail::check_arithmetic(
          row_exponentials(column) / denominator, nonfinite_status);
      softmax_probability((row * output_width) + column) = probability;
    }
  }

  // Rule: bugprone-easily-swappable-parameters
  // Reason: Loss reduction separates row ordinal, shift maximum and
  // non-maximum exponential sum.
  // Owner: CPP Kokkos
  // NOLINTBEGIN(bugprone-easily-swappable-parameters)
  KOKKOS_INLINE_FUNCTION float row_loss(const std::uint64_t row,
                                        const float row_maximum,
                                        const float non_maximum_sum) const {
    // NOLINTEND(bugprone-easily-swappable-parameters)
    std::uint64_t selected_class =
        static_cast<std::uint64_t>(class_index.raw_vector(row));
    if (selected_class >= output_width) {
      detail::record_class_index_status(
          static_cast<std::uint32_t>(selected_class), output_width,
          nonfinite_status);
      selected_class = 0U;
    }
    const float selected_logit = logits.load_matrix(
        {.row = row, .column = selected_class}, nonfinite_status);
    const float log_denominator = detail::check_arithmetic(
        Kokkos::log1p(non_maximum_sum), nonfinite_status);
    const float selected_separation = detail::check_arithmetic(
        row_maximum - selected_logit, nonfinite_status);
    return detail::check_arithmetic(log_denominator + selected_separation,
                                    nonfinite_status);
  }

  KOKKOS_INLINE_FUNCTION void operator()(const std::uint64_t /*unused*/) const {
    float loss_sum = 0.0F;
    for (std::uint64_t row = 0U; row < batch_size; ++row) {
      const auto statistics = row_statistics(row);
      store_probabilities(row, statistics.denominator);
      const float row_loss_value =
          row_loss(row, statistics.maximum, statistics.non_maximum_sum);
      loss_sum =
          detail::check_arithmetic(loss_sum + row_loss_value, nonfinite_status);
    }
    loss(0U) = detail::check_arithmetic(
        loss_sum / static_cast<float>(batch_size), nonfinite_status);
  }
};

template <DeviceComputeElement Element>
SoftmaxForwardProgram<Element>
make_softmax_forward_program(const BasicDeviceTensorView<Element> &logits,
                             const DeviceUInt32TensorView &class_index) {
  const auto &logits_shape = logits.descriptor().shape();
  const std::uint64_t batch_size = logits_shape.dimension(0U);
  const std::uint64_t output_width = logits_shape.dimension(1U);
  const std::uint64_t probability_count = logits_shape.checked_element_count();
  const std::size_t native_probability_count = detail::checked_native_extent(
      logits_shape, "softmax-cross-entropy probability");
  const std::size_t native_output_width =
      static_cast<std::size_t>(output_width);
  const detail::DeviceStatusStorage nonfinite_status(
      "kamerton_kokkos_softmax_cross_entropy_forward_status");

  return {
      .logits = detail::bind_device_tensor(logits),
      .class_index = detail::bind_device_tensor(class_index),
      .nonfinite_status = nonfinite_status,
      .batch_size = batch_size,
      .output_width = output_width,
      .probability_count = probability_count,
      .native_probability_count = native_probability_count,
      .native_output_width = native_output_width,
      .loss = {},
      .softmax_probability = {},
      .row_exponentials = {},
  };
}

template <DeviceComputeElement Element>
DeviceRouteEvidence softmax_forward_route() {
  return detail::kernel_route_evidence<Element>({
      .fp32_numeric_route = "kokkos_range_policy_softmax_cross_entropy_forward_"
                            "fp32_kokkos_exp_log",
      .bf16_numeric_route = "kokkos_range_policy_softmax_cross_entropy_forward_"
                            "bf16_fp32_loss_probability_kokkos_exp_log",
      .reduction_route =
          "ascending_output_width_max_exp_probability_then_batch_mean_"
          "single_device_lane_no_floating_atomics",
  });
}

} // namespace

DeviceUInt32TensorView::DeviceUInt32TensorView(
    const DeviceUInt32Storage &storage,
    contracts::TensorViewDescriptor descriptor)
    : storage_(storage), descriptor_(descriptor) {
  detail::require_valid_device_tensor_view(
      storage, descriptor_, contracts::ElementDataType::unsigned32,
      {
          .not_initialized = "Kokkos must be initialized before uint32 device "
                             "tensor admission",
          .dtype_mismatch = "softmax-cross-entropy class indices must use "
                            "unsigned32 storage",
          .extent_mismatch = "uint32 device extent differs from its descriptor",
          .identity_mismatch =
              "uint32 device storage identity does not authenticate its "
              "allocation",
      });
}

template <DeviceComputeElement Element>
BasicDeviceSoftmaxCrossEntropyForwardResult<Element>
device_softmax_cross_entropy_forward(
    const BasicDeviceTensorView<Element> &logits,
    const DeviceUInt32TensorView &class_index) {
  require_softmax_shapes(logits, class_index);

  auto program = make_softmax_forward_program(logits, class_index);
  const auto &logits_shape = logits.descriptor().shape();
  const DeviceExecutionSpace execution_space;

  // Range and finite-input authentication stay entirely on the device and
  // complete before either public output allocation exists.
  detail::execute_validated_status_kernel(
      execution_space, program.nonfinite_status, program.probability_count,
      {
          .kernel_label =
              "kamerton_device_softmax_cross_entropy_forward_input_preflight",
          .completion_labels =
              {
                  .launch_error_context =
                      "Kokkos softmax-cross-entropy-forward preflight launch",
                  .completion_fence_label =
                      "Kamerton execution softmax-cross-entropy-forward "
                      "preflight",
              },
          .validation_operation =
              "execution Kokkos softmax-cross-entropy forward input preflight",
      },
      KOKKOS_LAMBDA(const std::uint64_t logical_index) {
        program.preflight(logical_index);
      },
      detail::require_softmax_status);

  program.loss =
      DeviceFloatStorage("kamerton_kokkos_softmax_cross_entropy_loss", 1U);
  program.softmax_probability =
      DeviceFloatStorage("kamerton_kokkos_softmax_cross_entropy_probability",
                         program.native_probability_count);
  program.row_exponentials = DeviceFloatStorage(
      "kamerton_kokkos_softmax_cross_entropy_row_exponentials",
      program.native_output_width);

  // One physical lane preserves every frozen row and batch reduction store.
  detail::execute_validated_status_kernel(
      execution_space, program.nonfinite_status, 1U,
      {
          .kernel_label = "kamerton_device_softmax_cross_entropy_forward",
          .completion_labels =
              {
                  .launch_error_context =
                      "Kokkos softmax-cross-entropy-forward launch",
                  .completion_fence_label =
                      "Kamerton execution softmax-cross-entropy-forward "
                      "completion",
              },
          .validation_operation =
              "execution Kokkos softmax-cross-entropy forward",
      },
      program, detail::require_softmax_status);

  const ::kamerton::configuration::TensorShape scalar_shape(
      std::array<std::uint64_t, 0U>{});
  const DeviceFloatStorage cached_probability = program.softmax_probability;
  return BasicDeviceSoftmaxCrossEntropyForwardResult<Element>(
      {
          .loss = std::move(program.loss),
          .softmax_probability = std::move(program.softmax_probability),
          .loss_shape = scalar_shape,
          .softmax_probability_shape = logits_shape,
          .logits_view_class = logits.descriptor().view_class(),
          .class_index_view_class = class_index.descriptor().view_class(),
      },
      cached_probability, "softmax-cross-entropy probability cache is consumed",
      softmax_forward_route<Element>(), detail::BackwardCacheAuthorityKey{});
}

template BasicDeviceSoftmaxCrossEntropyForwardResult<float>
device_softmax_cross_entropy_forward(const DeviceTensorView &,
                                     const DeviceUInt32TensorView &);
template BasicDeviceSoftmaxCrossEntropyForwardResult<DeviceBFloat16>
device_softmax_cross_entropy_forward(const DeviceBFloat16TensorView &,
                                     const DeviceUInt32TensorView &);

} // namespace kamerton::kokkos::backend
