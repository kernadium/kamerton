#include <iostream>
#include <sstream>

#include "../hip_device/hip_device_executor.hpp"
#include "../hip_device/hip_execution_routes.hpp"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../../kernels/numeric_kernel_internal.hpp"
#include "../hip_device/hip_device_resources.hpp"
#include "../hip_device/hip_device_validation.hpp"
#include "hipblaslt_matrix_route.hpp"
#include "kamerton/hip/kernels/kernel_contract.hpp"
#include "product_evidence_emitter.hpp"

namespace kamerton::hip::backend {
namespace {

using configuration::ExecutionConfiguration;
using dtypes::BFloat16;

/** The logical store of each product class (NUMERICS-001 operation_table):
 * bf16 for matrix_forward_and_input_gradient, fp32 for
 * matrix_weight_gradient. */
template <typename Element> struct Bf16ProductStore;

template <> struct Bf16ProductStore<BFloat16> final {
  using DeviceCode = std::uint16_t;
  static constexpr detail::ProviderResultType provider_type =
      detail::ProviderResultType::bf16;
  static constexpr std::string_view provider_numeric_route =
      "hipblaslt_bf16_matrix_multiplication_fp32_compute_bf16_store";

  [[nodiscard]] static std::vector<BFloat16>
  admit(std::span<const DeviceCode> codes) {
    return detail::admit_finite_bf16(codes);
  }
};

template <> struct Bf16ProductStore<float> final {
  using DeviceCode = float;
  static constexpr detail::ProviderResultType provider_type =
      detail::ProviderResultType::fp32;
  static constexpr std::string_view provider_numeric_route =
      "hipblaslt_bf16_matrix_weight_gradient_fp32_compute_fp32_store";

  [[nodiscard]] static std::vector<float>
  admit(std::span<const DeviceCode> values) {
    detail::require_finite(values);
    return {values.begin(), values.end()};
  }
};

[[nodiscard]] MatrixStorageOrder
storage_order(const contracts::TensorViewDescriptor &descriptor) {
  return descriptor.axis_order().front() == 0U
             ? MatrixStorageOrder::row_major
             : MatrixStorageOrder::column_major;
}

/** hipBLASLt consumes a matrix directly only when one matrix axis has unit
 * stride; no layout is materialized. */
[[nodiscard]] detail::HipBlasLtOperand
provider_operand(const contracts::TensorViewDescriptor &descriptor,
                 const std::uint16_t *device_storage,
                 MatrixStorageOrder &resolved_order) {
  const auto strides = descriptor.strides_elements();
  const std::uint64_t rows = descriptor.shape().dimension(0U);
  const std::uint64_t columns = descriptor.shape().dimension(1U);
  const std::uint16_t *first = std::next(
      device_storage,
      static_cast<std::ptrdiff_t>(descriptor.storage_offset_elements()));
  const auto mapped = detail::canonical_bf16_operand({
      .values = first,
      .rows = rows,
      .columns = columns,
      .row_stride = strides[0U],
      .column_stride = strides[1U],
  });
  if (!mapped.has_value()) {
    throw kernels::KernelError(
        kernels::KernelErrorCode::unsupported_view,
        "hipBLASLt direct route requires one unit-stride matrix axis");
  }
  resolved_order = mapped->storage_order;
  return mapped->operand;
}

/** The executor state a product needs. HandleAccess is the member-bound
 * callable that resolves the hipBLASLt handle, only on the provider route. */
template <typename HandleAccess> struct ExecutorAccess final {
  detail::DeviceContext *context{};
  HandleAccess hipblaslt_handle;
  std::string device_name;
  std::string architecture;
};

template <typename Element, typename HandleAccess>
[[nodiscard]] DeviceBf16MatrixProductResult<Element>
execute_product(const dtypes::TensorView<BFloat16> &left,
                const dtypes::TensorView<BFloat16> &right,
                const ExecutionConfiguration &execution,
                const ExecutorAccess<HandleAccess> &access) {
  using Store = Bf16ProductStore<Element>;
  detail::require_bf16_execution_configuration(
      execution, detail::hip_execution_routes.bf16.provider_id);
  detail::require_device_binding(execution, access.architecture);
  const auto shape = kernels::detail::require_matrix_product_extent(
      {.left = left.descriptor(), .right = right.descriptor()});
  static_cast<void>(
      detail::checked_grid_dimension(shape.output_rows, "matrix output rows"));
  static_cast<void>(detail::checked_grid_dimension(shape.output_columns,
                                                   "matrix output columns"));

  const std::vector<std::uint16_t> left_staging =
      detail::stage_physical_storage(left);
  const std::vector<std::uint16_t> right_staging =
      detail::stage_physical_storage(right);
  std::vector<typename Store::DeviceCode> result_codes =
      kernels::detail::allocate<typename Store::DeviceCode>(
          shape.result_shape, "device bf16 matrix-product result");
  detail::DeviceBuffer<std::uint16_t> left_device(left_staging.size());
  detail::DeviceBuffer<std::uint16_t> right_device(right_staging.size());
  detail::DeviceBuffer<typename Store::DeviceCode> result_device(
      result_codes.size());
  hipStream_t stream = access.context->stream();
  left_device.upload(left_staging, stream);
  right_device.upload(right_staging, stream);

  MatrixStorageOrder left_order = storage_order(left.descriptor());
  MatrixStorageOrder right_order = storage_order(right.descriptor());
  const detail::HipBlasLtMatrixProduct request{
      .left =
          provider_operand(left.descriptor(), left_device.data(), left_order),
      .right = provider_operand(right.descriptor(), right_device.data(),
                                right_order),
      .output_rows = shape.output_rows,
      .output_columns = shape.output_columns,
      .shared_dimension = shape.shared_dimension,
      .result = result_device.data(),
      .result_type = Store::provider_type,
  };
  auto provider_solution = detail::execute_bf16_matrix_product(
      access.hipblaslt_handle(), request, *access.context);
  result_device.download(result_codes, stream);
  access.context->synchronize();
  auto route = detail::make_route_evidence(
      execution, access.device_name, access.architecture,
      std::string(Store::provider_numeric_route),
      "provider_selected_matrix_route", "provider_selected_matrix_route");
  route.provider_id = provider_solution.library;
  auto admitted_result = Store::admit(result_codes);
  return {
      .result = dtypes::OwnedTensor<Element>(std::move(admitted_result),
                                             shape.result_shape),
      .left_view_class = left.descriptor().view_class(),
      .right_view_class = right.descriptor().view_class(),
      .left_storage_order = left_order,
      .right_storage_order = right_order,
      .route = std::move(route),
      .provider_solution = std::move(provider_solution),
  };
}

} // namespace

namespace detail {
namespace {

[[nodiscard]] std::string
format_product_record(const HipBlasLtMatrixProduct &product,
                      const ProviderSolutionEvidence &evidence) {
  std::ostringstream output;
  output << "diagnostic=hip_bf16_product library=" << evidence.library
         << " backend=" << evidence.backend
         << " logical_rows=" << product.output_rows
         << " logical_columns=" << product.output_columns
         << " K=" << product.shared_dimension << " result_dtype="
         << (product.result_type == ProviderResultType::fp32 ? "FP32" : "BF16")
         << " provider_A_op="
         << (product.right.operation == ProviderOperation::transpose ? "T"
                                                                     : "N")
         << " provider_B_op="
         << (product.left.operation == ProviderOperation::transpose ? "T" : "N")
         << " kernel=" << evidence.kernel_name;
  if (evidence.solution_index.has_value()) {
    output << " index=" << evidence.solution_index.value();
  }
  if (evidence.workspace_bytes.has_value()) {
    output << " workspace=" << evidence.workspace_bytes.value();
  }
  output << " execution=vendor_completed native_matrix_core=false "
            "evidence=private_unqualified\n";
  if (!output) {
    throw DeviceBackendError(DeviceBackendErrorCode::runtime_failure,
                             "BF16 product evidence stream failed");
  }
  return output.str();
}

/** Non-contract stderr evidence only: completion is not numerical admission
 * or matrix-unit qualification. Exact distinct lines are process-scoped, not
 * per-context or per-step history. Stream synchronization awaits completion
 * before the first unseen record is published; repeated products stay
 * stream-ordered for their enclosing pass or caller synchronization. */
void complete_and_emit_product_record(const HipBlasLtMatrixProduct &original,
                                      const ProviderSolutionEvidence &evidence,
                                      hipStream_t stream,
                                      std::string_view completion_context) {
  const auto product = scalar_equivalent_provider_product(original);
  const std::string line = format_product_record(product, evidence);
  static ProductEvidenceEmitter emitter;
  static_cast<void>(
      emitter.emit_once(line, std::cerr, [stream, completion_context] {
        require_hip(hipStreamSynchronize(stream), completion_context);
      }));
}
} // namespace

ProviderSolutionEvidence
execute_bf16_matrix_product(const HipBlasLtHandle &handle,
                            const HipBlasLtMatrixProduct &product,
                            const DeviceContext &context) {
  auto *const stream = context.stream();
  auto evidence = execute_hipblaslt_matrix_product(handle, product, stream);
  complete_and_emit_product_record(product, evidence, stream,
                                   "hipBLASLt product completion");
  return evidence;
}
} // namespace detail

template <typename Element>
DeviceBf16MatrixProductResult<Element> HipDeviceExecutor::execute_bf16_product(
    const dtypes::TensorView<BFloat16> &left,
    const dtypes::TensorView<BFloat16> &right,
    const ExecutionConfiguration &execution_configuration) {
  return execute_product<Element>(
      left, right, execution_configuration,
      ExecutorAccess{
          .context = &context(),
          .hipblaslt_handle = [this] -> const detail::HipBlasLtHandle & {
            return hipblaslt_handle();
          },
          .device_name = std::string(device_name()),
          .architecture = std::string(architecture()),
      });
}

DeviceBf16MatrixProductResult<BFloat16>
HipDeviceExecutor::matrix_multiplication(
    const dtypes::TensorView<BFloat16> &left,
    const dtypes::TensorView<BFloat16> &right,
    const ExecutionConfiguration &execution_configuration) {
  return execute_bf16_product<BFloat16>(left, right, execution_configuration);
}

DeviceBf16MatrixProductResult<float> HipDeviceExecutor::matrix_weight_gradient(
    const dtypes::TensorView<BFloat16> &left,
    const dtypes::TensorView<BFloat16> &right,
    const ExecutionConfiguration &execution_configuration) {
  return execute_bf16_product<float>(left, right, execution_configuration);
}

} // namespace kamerton::hip::backend
