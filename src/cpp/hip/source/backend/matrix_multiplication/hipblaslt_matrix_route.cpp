// Parse standard headers before HIP's __noinline__ macro reaches <ostream>.
#include <format>

#include "../dtype_conversion/dtype_conversion_kernel.hpp"
#include "../residual_block/residual_block_backward_kernel.hpp"
#include "hipblaslt_matrix_route.hpp"
#include "hipblaslt_prepared_product.hpp"
#include "hipblaslt_problem_key.hpp"

#include <hipblaslt/hipblaslt.h>
#include <rocm-core/rocm_version.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <exception>
#include <iterator>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "../hip_device/hip_device_resources.hpp"

namespace kamerton::hip::backend::detail {

static_assert(std::is_same_v<hipblasLtHandle_t, void *>,
              "HipBlasLtHandle stores the library's opaque handle value");

class HipBlasLtHandle::ProductCache final {
public:
  struct Entry final {
    HipBlasLtProblemKey key;
    std::unique_ptr<PreparedHipBlasLtProduct> product;
    std::exception_ptr no_method;
  };
  std::vector<Entry> entries;
  std::unique_ptr<DeviceBuffer<std::byte>> workspace;
  std::size_t preparation_attempts = 0U;
  bool fail_preparation_once = false;
  std::size_t workspace_allocations = 0U;
  std::size_t workspace_execution_count = 0U;
  std::size_t workspace_argument_mismatches = 0U;
};

HipBlasLtHandle::HipBlasLtHandle(std::size_t injected_workspace_bytes)
    : products_(std::make_unique<ProductCache>()),
      injected_workspace_bytes_(injected_workspace_bytes) {
  require_hip(hipGetDevice(&device_index_), "hipGetDevice hipBLASLt owner");
  int multiprocessor_count = 0;
  require_hip(hipDeviceGetAttribute(&multiprocessor_count,
                                    hipDeviceAttributeMultiprocessorCount,
                                    device_index_),
              "hipDeviceGetAttribute hipBLASLt compute units");
  if (multiprocessor_count > 0) {
    compute_unit_count_ = static_cast<std::uint64_t>(multiprocessor_count);
  }
  require_hipblaslt(hipblasLtCreate(&value_), "hipblasLtCreate");
}

HipBlasLtHandle::~HipBlasLtHandle() {
  // Vendor problems and workspace never outlive their owning handle.
  products_.reset();
  if (value_ != nullptr) {
    static_cast<void>(hipblasLtDestroy(value_));
  }
}

std::size_t HipBlasLtHandle::prepared_product_count() const noexcept {
  return static_cast<std::size_t>(
      std::ranges::count_if(products_->entries, [](const auto &entry) {
        return entry.product != nullptr;
      }));
}

PreparedHipBlasLtProduct &HipBlasLtHandle::prepared_product(
    const HipBlasLtMatrixProduct &original) const {
  std::int32_t current_device = 0;
  require_hip(hipGetDevice(&current_device),
              "hipGetDevice hipBLASLt execution");
  if (current_device != device_index_) {
    throw DeviceBackendError(
        DeviceBackendErrorCode::unsupported_execution_configuration,
        "hipBLASLt prepared owner belongs to another device; load a new owner");
  }
  const auto product = scalar_equivalent_provider_product(original);
  const auto key = matrix_problem_key(product);
  auto found =
      std::ranges::find(products_->entries, key, &ProductCache::Entry::key);
  if (found == products_->entries.end()) {
    if (!backend_identity_matches_trace(query_live_backend_identity(*this))) {
      throw DeviceBackendError(
          DeviceBackendErrorCode::unsupported_execution_configuration,
          "live ROCm/hipBLASLt pair is not trace-checked; repeat the raw "
          "probe");
    }
    ProductCache::Entry candidate{
        .key = key,
        .product = nullptr,
        .no_method = nullptr,
    };
    try {
      ++products_->preparation_attempts;
      if (std::exchange(products_->fail_preparation_once, false)) {
        throw DeviceBackendError(DeviceBackendErrorCode::library_failure,
                                 "injected hipBLASLt preparation failure");
      }
      candidate.product =
          std::make_unique<PreparedHipBlasLtProduct>(*this, product);
    } catch (const DeviceBackendError &error) {
      if (error.code() !=
          DeviceBackendErrorCode::provider_problem_unsupported) {
        throw;
      }
      // Remember only a complete no-method result for this immutable problem.
      // API failures and accepted-method failures retain their original errors.
      candidate.no_method = std::current_exception();
    }
    products_->entries.push_back(std::move(candidate));
    found = std::prev(products_->entries.end());
  }
  if (found->no_method) {
    std::rethrow_exception(found->no_method);
  }
  return *found->product;
}

void HipBlasLtHandle::ensure_workspace(std::size_t required_workspace) const {
  if (required_workspace != 0U &&
      (!products_->workspace ||
       products_->workspace->size() < required_workspace)) {
    // Serialized products completed their old workspace use before this point.
    // Keep one largest-needed buffer, not a sum of per-problem allocations.
    products_->workspace.reset();
    products_->workspace =
        std::make_unique<DeviceBuffer<std::byte>>(required_workspace);
    ++products_->workspace_allocations;
  }
}

void HipBlasLtHandle::prepare(const HipBlasLtMatrixProduct &product) const {
  static_cast<void>(prepared_product(product));
}

std::size_t HipBlasLtHandle::required_workspace_bytes() const noexcept {
  std::size_t maximum = injected_workspace_bytes_;
  for (const auto &entry : products_->entries) {
    if (entry.product) {
      maximum = std::max(maximum, entry.product->workspace_bytes());
    }
  }
  return maximum;
}

void HipBlasLtHandle::reserve_workspace() const {
  ensure_workspace(required_workspace_bytes());
}

PreparedMatrixResources HipBlasLtHandle::resources() const noexcept {
  return {
      .preparation_attempts = products_->preparation_attempts,
      .cached_no_method_count = static_cast<std::size_t>(std::ranges::count_if(
          products_->entries,
          [](const auto &entry) { return entry.no_method != nullptr; })),
      .required_workspace_bytes = required_workspace_bytes(),
      .reserved_workspace_bytes =
          products_->workspace ? products_->workspace->size() : 0U,
      .workspace_address =
          products_->workspace ? products_->workspace->data() : nullptr,
      .workspace_allocations = products_->workspace_allocations,
      .workspace_execution_count = products_->workspace_execution_count,
      .workspace_argument_mismatches = products_->workspace_argument_mismatches,
  };
}

void HipBlasLtHandle::observe_workspace_argument(
    const void *workspace) const noexcept {
  ++products_->workspace_execution_count;
  const void *reserved =
      products_->workspace ? products_->workspace->data() : nullptr;
  if (workspace != reserved) {
    ++products_->workspace_argument_mismatches;
  }
}

void HipBlasLtHandle::inject_preparation_library_failure_once() {
  products_->fail_preparation_once = true;
}

ProviderSolutionEvidence
HipBlasLtHandle::execute(const HipBlasLtMatrixProduct &original,
                         hipStream_t stream) const {
  const auto product = scalar_equivalent_provider_product(original);
  const auto &prepared = prepared_product(product);
  ensure_workspace(prepared.workspace_bytes());
  return prepared.execute(
      *this, product,
      products_->workspace ? products_->workspace->data() : nullptr,
      products_->workspace ? products_->workspace->size() : 0U, stream);
}

bool heuristic_method_usable(std::int32_t status) {
  if (static_cast<hipblasStatus_t>(status) == HIPBLAS_STATUS_NOT_SUPPORTED) {
    return false;
  }
  require_hipblaslt(status, "hipBLASLt heuristic result");
  return true;
}

BackendLibraryIdentity
query_live_backend_identity(const HipBlasLtHandle &handle) {
  BackendLibraryIdentity live;
  if (getROCmVersion(live.rocm.data(), &live.rocm[1U], &live.rocm[2U]) !=
      VerSuccess) {
    throw DeviceBackendError(DeviceBackendErrorCode::library_failure,
                             "live ROCm version query failed");
  }
  int version = 0;
  require_hipblaslt(hipblasLtGetVersion(handle.get(), &version),
                    "hipblasLtGetVersion");
  if (version <= 0) {
    throw DeviceBackendError(
        DeviceBackendErrorCode::library_failure,
        "live hipBLASLt version query returned nonpositive");
  }
  std::array<char, 64U> revision{};
  require_hipblaslt(hipblasLtGetGitRevision(handle.get(), revision.data()),
                    "hipblasLtGetGitRevision");
  std::string revision_text;
  for (const char ch : revision) {
    if (ch == '\0') {
      break;
    }
    revision_text.push_back(ch);
  }
  if (revision_text.empty()) {
    throw DeviceBackendError(
        DeviceBackendErrorCode::library_failure,
        "live hipBLASLt git revision query returned empty");
  }
  live.hipblaslt =
      std::format("{}.{}.{}.{}", version / 100000, (version / 100) % 1000,
                  version % 100, revision_text);
  return live;
}

ProviderSolutionEvidence
execute_hipblaslt_matrix_product(const HipBlasLtHandle &handle,
                                 const HipBlasLtMatrixProduct &product,
                                 hipStream_t stream) {
  return handle.execute(product, stream);
}

std::optional<CanonicalBf16Operand>
canonical_bf16_operand(const Bf16MatrixLayoutInput &input) {
  if (input.rows == 0U || input.columns == 0U) {
    return std::nullopt;
  }
  if (input.column_stride == 1U &&
      (input.rows == 1U || input.row_stride >= input.columns)) {
    const std::uint64_t leading =
        input.rows == 1U ? input.columns : input.row_stride;
    return CanonicalBf16Operand{
        .operand =
            {
                .values = input.values,
                .operation = ProviderOperation::none,
                .stored_rows = input.columns,
                .stored_columns = input.rows,
                .leading_dimension =
                    checked_provider_leading_dimension(leading),
            },
        .storage_order = MatrixStorageOrder::row_major,
    };
  }
  if (input.row_stride == 1U &&
      (input.columns == 1U || input.column_stride >= input.rows)) {
    if (input.columns == 1U) {
      return CanonicalBf16Operand{
          .operand =
              {
                  .values = input.values,
                  .operation = ProviderOperation::none,
                  .stored_rows = 1U,
                  .stored_columns = input.rows,
                  .leading_dimension = 1,
              },
          .storage_order = MatrixStorageOrder::column_major,
      };
    }
    return CanonicalBf16Operand{
        .operand =
            {
                .values = input.values,
                .operation = ProviderOperation::transpose,
                .stored_rows = input.rows,
                .stored_columns = input.columns,
                .leading_dimension =
                    checked_provider_leading_dimension(input.column_stride),
            },
        .storage_order = MatrixStorageOrder::column_major,
    };
  }
  return std::nullopt;
}

namespace {
[[nodiscard]] HipBlasLtOperand resident_bf16_operand(DeviceMatrixView view,
                                                     std::uint64_t rows,
                                                     std::uint64_t columns) {
  if (view.values.storage() != ComputeStorage::bfloat16) {
    throw DeviceBackendError(
        DeviceBackendErrorCode::unsupported_execution_configuration,
        "resident BF16 product requires BF16 operands");
  }
  const auto *codes = static_cast<const std::uint16_t *>(view.values.raw());
  const auto mapped = canonical_bf16_operand({
      .values = std::next(codes, static_cast<std::ptrdiff_t>(view.offset)),
      .rows = rows,
      .columns = columns,
      .row_stride = view.row_stride,
      .column_stride = view.column_stride,
  });
  if (!mapped.has_value()) {
    throw DeviceBackendError(
        DeviceBackendErrorCode::invalid_extent,
        "resident product requires a unit-stride matrix axis");
  }
  return mapped->operand;
}

HipBlasLtMatrixProduct resident_bf16_product(DeviceMatrixView left,
                                             DeviceMatrixView right,
                                             DeviceComputeWritePointer result,
                                             std::uint32_t output_rows,
                                             std::uint32_t output_columns,
                                             std::uint64_t shared_dimension) {
  return {
      .left = resident_bf16_operand(left, output_rows, shared_dimension),
      .right = resident_bf16_operand(right, shared_dimension, output_columns),
      .output_rows = output_rows,
      .output_columns = output_columns,
      .shared_dimension = shared_dimension,
      .result = result.raw(),
      .result_type = result.storage() == ComputeStorage::bfloat16
                         ? ProviderResultType::bf16
                         : ProviderResultType::fp32,
  };
}
} // namespace

void prepare_resident_bf16_matrix_product(DeviceMatrixView left,
                                          DeviceMatrixView right,
                                          DeviceComputeWritePointer result,
                                          std::uint32_t output_rows,
                                          std::uint32_t output_columns,
                                          std::uint64_t shared_dimension,
                                          const DeviceContext &context) {
  const auto product = resident_bf16_product(left, right, result, output_rows,
                                             output_columns, shared_dimension);
  context.hipblaslt_handle().prepare(product);
}

ProviderSolutionEvidence execute_resident_bf16_matrix_product(
    DeviceMatrixView left, DeviceMatrixView right,
    DeviceComputeWritePointer result, std::uint32_t output_rows,
    std::uint32_t output_columns, std::uint64_t shared_dimension,
    std::uint32_t *nonfinite_status, const DeviceContext &context) {
  auto *const stream = context.stream();
  const auto &handle = context.hipblaslt_handle();
  const auto evidence = execute_bf16_matrix_product(
      handle,
      resident_bf16_product(left, right, result, output_rows, output_columns,
                            shared_dimension),
      context);
  const std::uint64_t count =
      static_cast<std::uint64_t>(output_rows) * output_columns;
  if (result.storage() == ComputeStorage::bfloat16) {
    launch_device_bf16_finite_scan(
        static_cast<const std::uint16_t *>(result.raw()), count,
        nonfinite_status, stream);
  } else {
    launch_device_fp32_finite_scan(static_cast<const float *>(result.raw()),
                                   count, nonfinite_status, stream);
  }
  DeviceContext::require_successful_launch(
      "resident matrix finite-status validation");
  return evidence;
}

void launch_device_matrix_multiplication(
    DeviceMatrixView left, DeviceMatrixView right,
    DeviceComputeWritePointer result, std::uint32_t output_rows,
    std::uint32_t output_columns, std::uint64_t shared_dimension,
    std::uint32_t *nonfinite_status, const DeviceContext &context) {
  if (left.values.storage() != ComputeStorage::bfloat16 ||
      right.values.storage() != ComputeStorage::bfloat16) {
    throw DeviceBackendError(
        DeviceBackendErrorCode::unsupported_execution_configuration,
        "HIP matrix multiplication requires BF16 operands");
  }
  static_cast<void>(execute_resident_bf16_matrix_product(
      left, right, result, output_rows, output_columns, shared_dimension,
      nonfinite_status, context));
}

void launch_device_projection_input_gradient(
    DeviceMatrixView weight, DeviceComputeReadPointer result_gradient,
    DeviceComputeWritePointer input_gradient,
    ProjectionBackwardDimensions dimensions, std::uint32_t *nonfinite_status,
    const DeviceContext &context) {
  if (result_gradient.storage() != ComputeStorage::bfloat16) {
    throw DeviceBackendError(
        DeviceBackendErrorCode::unsupported_execution_configuration,
        "HIP projection input gradient requires BF16 operands");
  }
  const DeviceMatrixView upstream{
      .values = result_gradient,
      .offset = 0U,
      .row_stride = dimensions.output_width,
      .column_stride = 1U,
  };
  const std::uint32_t output_rows = dimensions.rows;
  const std::uint32_t output_columns = dimensions.input_width;
  const std::uint64_t shared_dimension = dimensions.output_width;
  launch_device_matrix_multiplication(
      upstream, weight, input_gradient, output_rows, output_columns,
      shared_dimension, nonfinite_status, context);
}

void launch_device_projection_weight_gradient(
    DeviceComputeReadPointer input, DeviceComputeReadPointer result_gradient,
    float *weight_gradient, ProjectionBackwardDimensions dimensions,
    std::uint32_t *nonfinite_status, const DeviceContext &context) {
  if (input.storage() != ComputeStorage::bfloat16 ||
      result_gradient.storage() != ComputeStorage::bfloat16) {
    throw DeviceBackendError(
        DeviceBackendErrorCode::unsupported_execution_configuration,
        "HIP projection weight gradient requires BF16 operands");
  }
  const DeviceMatrixView upstream{
      .values = result_gradient,
      .offset = 0U,
      .row_stride = dimensions.output_width,
      .column_stride = 1U,
  };
  const DeviceMatrixView input_view{
      .values = input,
      .offset = 0U,
      .row_stride = dimensions.input_width,
      .column_stride = 1U,
  };
  const std::uint32_t output_rows = dimensions.output_width;
  const std::uint32_t output_columns = dimensions.input_width;
  const std::uint64_t shared_dimension = dimensions.rows;
  launch_device_matrix_multiplication(
      transpose_device_matrix_view(upstream), input_view, weight_gradient,
      output_rows, output_columns, shared_dimension, nonfinite_status, context);
}

} // namespace kamerton::hip::backend::detail
