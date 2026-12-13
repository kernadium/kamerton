#include "kamerton/kokkos/backend/matrix_multiplication.hpp"
#include "kamerton/kokkos/backend/device_product_workspace.hpp"

#include <KokkosBlas3_gemm.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "activation_cache_access.hpp"
#include "backend_execution_internal.hpp"
#include "dtype_conversion_internal.hpp"
#include "matrix_multiplication_internal.hpp"
#include "projection_execution.hpp"

namespace kamerton::kokkos::backend {
namespace {

/** The library implementation KokkosBlas::gemm selects for float row-major
 * operands on this build's execution space. */
#ifdef KOKKOSKERNELS_ENABLE_TPL_ROCBLAS
constexpr std::string_view active_library_provider = "kokkos_kernels_rocblas";
#elifdef KOKKOSKERNELS_ENABLE_TPL_BLAS
constexpr std::string_view active_library_provider = "kokkos_kernels_host_blas";
#else
constexpr std::string_view active_library_provider = "kokkos_kernels_generic";
#endif

using ResultShape = ::kamerton::configuration::TensorShape;

using DeviceMatrix =
    Kokkos::View<float **, Kokkos::LayoutRight, DeviceMemorySpace,
                 Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

[[nodiscard]] std::uint64_t checked_extent_product(std::uint64_t rows,
                                                   std::uint64_t columns) {
  if (rows == 0U || columns == 0U) {
    throw DeviceError(DeviceErrorCode::dimension_mismatch,
                      "matrix-multiplication workspace dimensions must be "
                      "positive");
  }
  if (rows > std::numeric_limits<std::uint64_t>::max() / columns) {
    throw DeviceError(DeviceErrorCode::element_count_overflow,
                      "matrix-multiplication workspace extent overflows "
                      "uint64");
  }
  return rows * columns;
}

void include_projection(DeviceProductWorkspace::Capacity &capacity,
                        std::uint64_t batch_size, std::uint64_t input_width,
                        std::uint64_t output_width, bool include_backward) {
  detail::require_library_gemm_bounds(detail::contiguous_library_gemm_extents({
      .rows = batch_size,
      .shared = input_width,
      .columns = output_width,
  }));
  const std::uint64_t input_elements =
      checked_extent_product(batch_size, input_width);
  const std::uint64_t weight_elements =
      checked_extent_product(output_width, input_width);
  const std::uint64_t output_elements =
      checked_extent_product(batch_size, output_width);
  capacity.left_elements = std::max(capacity.left_elements, input_elements);
  capacity.right_elements = std::max(capacity.right_elements, weight_elements);
  capacity.product_elements =
      std::max(capacity.product_elements, output_elements);
  if (include_backward) {
    detail::require_library_gemm_bounds(
        detail::contiguous_library_gemm_extents({
            .rows = batch_size,
            .shared = output_width,
            .columns = input_width,
        }));
    detail::require_library_gemm_bounds(
        detail::contiguous_library_gemm_extents({
            .rows = output_width,
            .shared = batch_size,
            .columns = input_width,
        }));
    capacity.left_elements = std::max(capacity.left_elements, output_elements);
    capacity.right_elements = std::max(capacity.right_elements, input_elements);
    capacity.product_elements =
        std::max({capacity.product_elements, input_elements, weight_elements});
  }
}

[[nodiscard]] DeviceProductWorkspace::Capacity
graph_workspace_capacity(const configuration::ModelConfiguration &model,
                         std::uint64_t batch_size, bool include_backward) {
  DeviceProductWorkspace::Capacity capacity{
      .left_elements = 0U,
      .right_elements = 0U,
      .product_elements = 0U,
  };
  const auto input_width = static_cast<std::uint64_t>(model.input_width());
  const auto model_width = static_cast<std::uint64_t>(model.model_width());
  const auto intermediate_width =
      static_cast<std::uint64_t>(model.intermediate_width());
  const auto output_width = static_cast<std::uint64_t>(model.output_width());
  include_projection(capacity, batch_size, input_width, model_width,
                     include_backward);
  include_projection(capacity, batch_size, model_width, intermediate_width,
                     include_backward);
  include_projection(capacity, batch_size, intermediate_width, model_width,
                     include_backward);
  include_projection(capacity, batch_size, model_width, output_width,
                     include_backward);
  return capacity;
}

/** The route evidence of one library product: the library names the provider,
 * the summation order and the contraction it uses. */
template <DeviceComputeElement Element, DeviceComputeElement Output>
DeviceRouteEvidence library_product_route() {
  return detail::library_route_evidence(detail::kernel_route_evidence({
      .numeric_route = detail::element_pair_route<Element, Output>({
          .fp32_fp32 = "kokkos_kernels_gemm_fp32",
          .fp32_bf16 = "kokkos_kernels_gemm_fp32_to_bf16_rne",
          .bf16_fp32 = "kokkos_kernels_gemm_bf16_widened_to_fp32",
          .bf16_bf16 = "kokkos_kernels_gemm_bf16_widened_bf16_rne",
      }),
      .reduction_route = "library_fp32_summation_in_library_order",
  }));
}

void require_workspace_room(const DeviceProductWorkspace &workspace,
                            const DeviceProductWorkspace::Capacity &needed) {
  const auto &capacity = workspace.capacity();
  if (needed.left_elements > capacity.left_elements ||
      needed.right_elements > capacity.right_elements ||
      needed.product_elements > capacity.product_elements) {
    throw DeviceError(DeviceErrorCode::storage_extent_mismatch,
                      "matrix-multiplication workspace is smaller than the "
                      "product");
  }
}

DeviceFloatStorage
allocate_workspace_storage(std::uint64_t elements,
                           const detail::CheckedStorageLabel &label) {
  return DeviceFloatStorage(
      Kokkos::view_alloc(Kokkos::WithoutInitializing,
                         std::string(label.allocation_label)),
      detail::checked_native_extent(
          ::kamerton::configuration::TensorShape(
              std::array<std::uint64_t, 1U>{elements}),
          label.extent_role));
}

constexpr detail::LogicalConversionLabels widening_labels{
    .status_label = "kamerton_kokkos_library_product_operand_status",
    .kernel =
        {
            .kernel_label = "kamerton_device_library_product_operand",
            .completion_labels =
                {
                    .launch_error_context =
                        "Kokkos library-product operand launch",
                    .completion_fence_label =
                        "Kamerton library-product operand completion",
                },
            .validation_operation = "execution Kokkos library-product operand",
        },
};

constexpr detail::LogicalConversionLabels store_labels{
    .status_label = "kamerton_kokkos_library_product_store_status",
    .kernel =
        {
            .kernel_label = "kamerton_device_library_product_store",
            .completion_labels =
                {
                    .launch_error_context =
                        "Kokkos library-product store launch",
                    .completion_fence_label =
                        "Kamerton library-product store completion",
                },
            .validation_operation = "execution Kokkos library-product store",
        },
};

struct PreparedGemmOperand final {
  DeviceMatrix matrix;
  const char *transpose;
};

[[nodiscard]] bool
is_contiguous_row_major(const contracts::TensorViewDescriptor &descriptor) {
  const auto &shape = descriptor.shape();
  const std::uint64_t rows = shape.dimension(0U);
  const std::uint64_t columns = shape.dimension(1U);
  const auto strides = descriptor.strides_elements();
  return (columns == 1U || strides[1U] == 1U) &&
         (rows == 1U || strides[0U] == columns);
}

[[nodiscard]] bool
is_contiguous_transposed(const contracts::TensorViewDescriptor &descriptor) {
  const auto &shape = descriptor.shape();
  const std::uint64_t rows = shape.dimension(0U);
  const std::uint64_t columns = shape.dimension(1U);
  const auto strides = descriptor.strides_elements();
  return rows > 1U && columns > 1U && strides[0U] == 1U && strides[1U] == rows;
}

template <DeviceComputeElement Element>
[[nodiscard]] PreparedGemmOperand
prepare_widened_operand(const BasicDeviceTensorView<Element> &operand,
                        const DeviceFloatStorage &buffer) {
  const auto &descriptor = operand.descriptor();
  const std::uint64_t rows = descriptor.shape().dimension(0U);
  const std::uint64_t columns = descriptor.shape().dimension(1U);
  const std::uint64_t count = descriptor.shape().checked_element_count();
  if (is_contiguous_row_major(descriptor)) {
    detail::convert_contiguous_values(
        operand.storage(),
        {.offset = descriptor.storage_offset_elements(), .count = count},
        buffer, widening_labels);
    return {
        .matrix = DeviceMatrix(buffer.data(), rows, columns),
        .transpose = "N",
    };
  }
  if (is_contiguous_transposed(descriptor)) {
    detail::convert_contiguous_values(
        operand.storage(),
        {.offset = descriptor.storage_offset_elements(), .count = count},
        buffer, widening_labels);
    return {
        .matrix = DeviceMatrix(buffer.data(), columns, rows),
        .transpose = "T",
    };
  }
  detail::convert_logical_values(operand, buffer, widening_labels);
  return {
      .matrix = DeviceMatrix(buffer.data(), rows, columns),
      .transpose = "N",
  };
}

template <typename Storage>
[[nodiscard]] Storage acquire_from_pool(std::vector<Storage> &pool,
                                        std::size_t extent,
                                        const char *allocation_label) {
  for (const auto &entry : pool) {
    if (entry.extent(0) == extent && entry.use_count() == 1) {
      return entry;
    }
  }
  Storage created(Kokkos::view_alloc(Kokkos::WithoutInitializing,
                                     std::string(allocation_label)),
                  extent);
  pool.push_back(created);
  return created;
}

} // namespace

namespace detail {

DeviceFloatStorage
ScopedSessionStoragePool::acquire_float(std::size_t extent,
                                        const char *allocation_label) {
  return workspace_->acquire_pooled_float(extent, allocation_label);
}

DeviceBFloat16Storage
ScopedSessionStoragePool::acquire_bf16(std::size_t extent,
                                       const char *allocation_label) {
  return workspace_->acquire_pooled_bf16(extent, allocation_label);
}

std::string_view library_provider_id() noexcept {
  return active_library_provider;
}

template <DeviceComputeElement Element>
ProductDimensions
execute_widened_library_gemm(const BasicDeviceTensorView<Element> &left,
                             const BasicDeviceTensorView<Element> &right,
                             DeviceProductWorkspace &workspace) {
  const ProductDimensions dimensions = product_dimensions(left, right);
  require_workspace_room(
      workspace,
      {
          .left_elements = left.descriptor().shape().checked_element_count(),
          .right_elements = right.descriptor().shape().checked_element_count(),
          .product_elements = dimensions.result_shape.checked_element_count(),
      });
  const auto &buffers = workspace.buffers();
  const PreparedGemmOperand left_operand =
      prepare_widened_operand(left, buffers.left);
  const PreparedGemmOperand right_operand =
      prepare_widened_operand(right, buffers.right);
  const DeviceExecutionSpace execution_space;
  KokkosBlas::gemm(execution_space, left_operand.transpose,
                   right_operand.transpose, 1.0F, left_operand.matrix,
                   right_operand.matrix, 0.0F,
                   DeviceMatrix(buffers.product.data(), dimensions.rows,
                                dimensions.columns));
  require_successful_launch("Kokkos Kernels matrix product");
  if (auto *const deferred = ScopedDeferredStatusPhase::active();
      deferred != nullptr) {
    deferred->mark_pending();
  }
  return dimensions;
}

template ProductDimensions
execute_widened_library_gemm<float>(const DeviceTensorView &,
                                    const DeviceTensorView &,
                                    DeviceProductWorkspace &);
template ProductDimensions
execute_widened_library_gemm<DeviceBFloat16>(const DeviceBFloat16TensorView &,
                                             const DeviceBFloat16TensorView &,
                                             DeviceProductWorkspace &);

} // namespace detail

DeviceProductWorkspace::DeviceProductWorkspace(const Capacity &capacity)
    : capacity_(capacity),
      buffers_{
          .left = allocate_workspace_storage(
              capacity.left_elements,
              {
                  .extent_role = "matrix-multiplication left workspace",
                  .allocation_label = "kamerton_kokkos_product_workspace_left",
              }),
          .right = allocate_workspace_storage(
              capacity.right_elements,
              {
                  .extent_role = "matrix-multiplication right workspace",
                  .allocation_label = "kamerton_kokkos_product_workspace_right",
              }),
          .product = allocate_workspace_storage(
              capacity.product_elements,
              {
                  .extent_role = "matrix-multiplication product workspace",
                  .allocation_label =
                      "kamerton_kokkos_product_workspace_product",
              }),
      } {}

DeviceFloatStorage
DeviceProductWorkspace::acquire_pooled_float(std::size_t extent,
                                             const char *allocation_label) {
  return acquire_from_pool(float_pool_, extent, allocation_label);
}

DeviceBFloat16Storage
DeviceProductWorkspace::acquire_pooled_bf16(std::size_t extent,
                                            const char *allocation_label) {
  return acquire_from_pool(bf16_pool_, extent, allocation_label);
}

DeviceProductWorkspace::Capacity DeviceProductWorkspace::for_forward(
    const configuration::ModelConfiguration &model, std::uint64_t batch_size) {
  return graph_workspace_capacity(model, batch_size, false);
}

DeviceProductWorkspace::Capacity DeviceProductWorkspace::for_model(
    const configuration::ModelConfiguration &model, std::uint64_t batch_size) {
  return graph_workspace_capacity(model, batch_size, true);
}

template <DeviceComputeElement Element, DeviceComputeElement Output>
BasicDeviceMatrixMultiplicationResult<Output>
device_library_matrix_multiplication(
    const BasicDeviceTensorView<Element> &left,
    const BasicDeviceTensorView<Element> &right,
    DeviceProductWorkspace &workspace) {
  // Widened matrix product through KokkosBlas::gemm: both operands are widened
  // exactly to FP32 rows in the session's reusable workspace, the library sums
  // FP32 products in its own order, and the sum is stored once in Output.
  std::optional<detail::ScopedDeferredStatusPhase> local_phase;
  if (detail::ScopedDeferredStatusPhase::active() == nullptr) {
    local_phase.emplace(store_labels.status_label);
  }
  const detail::ProductDimensions dimensions =
      detail::execute_widened_library_gemm(left, right, workspace);
  const ::kamerton::configuration::TensorShape &result_shape =
      dimensions.result_shape;
  DeviceStorage<Output> result =
      detail::make_checked_device_storage<DeviceStorage<Output>>(
          result_shape,
          {
              .extent_role = "matrix result",
              .allocation_label =
                  "kamerton_kokkos_library_matrix_multiplication_result",
          });

  const auto &product_storage = workspace.buffers().product;
  detail::convert_contiguous_values<Output, float>(
      product_storage,
      {.offset = 0U, .count = result_shape.checked_element_count()}, result,
      store_labels, detail::DeviceStatusBit::arithmetic_nonfinite);
  if (local_phase.has_value()) {
    const std::uint32_t status =
        local_phase->complete_status(store_labels.kernel.completion_labels);
    if ((status &
         std::to_underlying(detail::DeviceStatusBit::input_nonfinite)) != 0U) {
      detail::require_clean_status(status,
                                   widening_labels.kernel.validation_operation);
    }
    detail::require_clean_status(status,
                                 store_labels.kernel.validation_operation);
  }
  detail::ProjectionExecutionWitness::completed(
      left.descriptor().storage_identity());

  return detail::ActivationCacheAccess::matrix_product(
      std::move(result), result_shape, left.descriptor().view_class(),
      right.descriptor().view_class(),
      library_product_route<Element, Output>());
}

template <DeviceComputeElement Element, DeviceComputeElement Output>
BasicDeviceMatrixMultiplicationResult<Output>
device_matrix_multiplication(const BasicDeviceTensorView<Element> &left,
                             const BasicDeviceTensorView<Element> &right) {
  const detail::ProductDimensions dimensions =
      detail::product_dimensions(left, right);
  DeviceProductWorkspace workspace({
      .left_elements = left.descriptor().shape().checked_element_count(),
      .right_elements = right.descriptor().shape().checked_element_count(),
      .product_elements = dimensions.result_shape.checked_element_count(),
  });
  return device_library_matrix_multiplication<Element, Output>(left, right,
                                                               workspace);
}

template <DeviceComputeElement Element>
BasicDeviceMatrixMultiplicationResult<Element>::
    BasicDeviceMatrixMultiplicationResult(DeviceStorage<Element> result,
                                          ResultShape shape,
                                          SourceViewClasses source_view_classes,
                                          DeviceRouteEvidence route)
    : result_(std::move(result)), shape_(shape),
      left_view_class_(source_view_classes.left),
      right_view_class_(source_view_classes.right), route_(std::move(route)) {}

template class BasicDeviceMatrixMultiplicationResult<float>;
template class BasicDeviceMatrixMultiplicationResult<DeviceBFloat16>;
template BasicDeviceMatrixMultiplicationResult<float>
device_library_matrix_multiplication<float>(const DeviceTensorView &,
                                            const DeviceTensorView &,
                                            DeviceProductWorkspace &);
template BasicDeviceMatrixMultiplicationResult<DeviceBFloat16>
device_library_matrix_multiplication<float, DeviceBFloat16>(
    const DeviceTensorView &, const DeviceTensorView &,
    DeviceProductWorkspace &);
template BasicDeviceMatrixMultiplicationResult<DeviceBFloat16>
device_library_matrix_multiplication<DeviceBFloat16>(
    const DeviceBFloat16TensorView &, const DeviceBFloat16TensorView &,
    DeviceProductWorkspace &);
template BasicDeviceMatrixMultiplicationResult<float>
device_library_matrix_multiplication<DeviceBFloat16, float>(
    const DeviceBFloat16TensorView &, const DeviceBFloat16TensorView &,
    DeviceProductWorkspace &);
template BasicDeviceMatrixMultiplicationResult<float>
device_matrix_multiplication<float>(const DeviceTensorView &,
                                    const DeviceTensorView &);
template BasicDeviceMatrixMultiplicationResult<DeviceBFloat16>
device_matrix_multiplication<float, DeviceBFloat16>(const DeviceTensorView &,
                                                    const DeviceTensorView &);
template BasicDeviceMatrixMultiplicationResult<DeviceBFloat16>
device_matrix_multiplication<DeviceBFloat16>(const DeviceBFloat16TensorView &,
                                             const DeviceBFloat16TensorView &);
template BasicDeviceMatrixMultiplicationResult<float>
device_matrix_multiplication<DeviceBFloat16, float>(
    const DeviceBFloat16TensorView &, const DeviceBFloat16TensorView &);

} // namespace kamerton::kokkos::backend
