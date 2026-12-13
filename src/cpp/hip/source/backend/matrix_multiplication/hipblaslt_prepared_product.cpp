// Parse standard headers before HIP's __noinline__ macro reaches <ostream>.
#include <format>

#include "hipblaslt_prepared_product.hpp"

#include <hipblaslt/hipblaslt-ext.hpp>
#include <hipblaslt/hipblaslt.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "../hip_device/hip_device_resources.hpp"
#include "hipblaslt_heuristic_selection.hpp"
#include "hipblaslt_problem_key.hpp"

namespace kamerton::hip::backend::detail {

void require_hipblaslt(std::int32_t status, std::string_view operation) {
  if (status != HIPBLAS_STATUS_SUCCESS) {
    throw DeviceBackendError(DeviceBackendErrorCode::library_failure,
                             std::string("hipBLASLt failure in ") +
                                 std::string(operation) + ": status " +
                                 std::to_string(static_cast<int>(status)));
  }
}

namespace {
[[nodiscard]] hipblasOperation_t
library_operation(ProviderOperation operation) {
  return operation == ProviderOperation::transpose ? HIPBLAS_OP_T
                                                   : HIPBLAS_OP_N;
}

[[nodiscard]] hipDataType library_result_type(ProviderResultType type) {
  return type == ProviderResultType::bf16 ? HIP_R_16BF : HIP_R_32F;
}

// Adopt only a successfully created vendor descriptor.
template <auto Destroy, typename Handle, typename Factory,
          typename... Arguments>
[[nodiscard]] OwnedDeviceHandle<Handle, Destroy>
create_descriptor(std::string_view operation, Factory create,
                  Arguments... arguments) {
  Handle handle = nullptr;
  require_hipblaslt(create(&handle, arguments...), operation);
  return OwnedDeviceHandle<Handle, Destroy>(handle);
}

class MatmulDescriptor final {
public:
  explicit MatmulDescriptor(const HipBlasLtMatrixProduct &product)
      // NUMERICS-001 BF16 inputs, FP32 accumulation and scalar multipliers.
      : descriptor_(create_descriptor<hipblasLtMatmulDescDestroy,
                                      hipblasLtMatmulDesc_t>(
            "hipblasLtMatmulDescCreate",
            [](auto *handle, auto... arguments) {
              return hipblasLtMatmulDescCreate(handle, arguments...);
            },
            HIPBLAS_COMPUTE_32F, HIP_R_32F)) {
    const hipblasOperation_t first_operation =
        library_operation(product.right.operation);
    const hipblasOperation_t second_operation =
        library_operation(product.left.operation);
    require_hipblaslt(hipblasLtMatmulDescSetAttribute(
                          get(), HIPBLASLT_MATMUL_DESC_TRANSA, &first_operation,
                          sizeof(first_operation)),
                      "hipblasLtMatmulDescSetAttribute TRANSA");
    require_hipblaslt(hipblasLtMatmulDescSetAttribute(
                          get(), HIPBLASLT_MATMUL_DESC_TRANSB,
                          &second_operation, sizeof(second_operation)),
                      "hipblasLtMatmulDescSetAttribute TRANSB");
    if (product.bias != nullptr) {
      // GRAPH-001: compute-rounded bias precedes the single result store.
      const hipblasLtEpilogue_t epilogue = HIPBLASLT_EPILOGUE_BIAS;
      const hipDataType bias_type = HIP_R_16BF;
      require_hipblaslt(
          hipblasLtMatmulDescSetAttribute(get(), HIPBLASLT_MATMUL_DESC_EPILOGUE,
                                          &epilogue, sizeof(epilogue)),
          "hipblasLtMatmulDescSetAttribute EPILOGUE");
      require_hipblaslt(hipblasLtMatmulDescSetAttribute(
                            get(), HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
                            &bias_type, sizeof(bias_type)),
                        "hipblasLtMatmulDescSetAttribute BIAS_DATA_TYPE");
      require_hipblaslt(hipblasLtMatmulDescSetAttribute(
                            get(), HIPBLASLT_MATMUL_DESC_BIAS_POINTER,
                            static_cast<const void *>(&product.bias),
                            sizeof(product.bias)),
                        "hipblasLtMatmulDescSetAttribute BIAS_POINTER");
    }
  }

  [[nodiscard]] hipblasLtMatmulDesc_t get() const noexcept {
    return descriptor_.get();
  }

private:
  const OwnedDeviceHandle<hipblasLtMatmulDesc_t, hipblasLtMatmulDescDestroy>
      descriptor_;
};

class MatrixLayout final {
public:
  struct Extent final {
    std::uint64_t rows = 0U;
    std::uint64_t columns = 0U;
  };

  MatrixLayout(hipDataType type, Extent extent, std::int64_t leading_dimension)
      : descriptor_(create_descriptor<hipblasLtMatrixLayoutDestroy,
                                      hipblasLtMatrixLayout_t>(
            "hipblasLtMatrixLayoutCreate",
            [](auto *handle, auto... arguments) {
              return hipblasLtMatrixLayoutCreate(handle, arguments...);
            },
            type, extent.rows, extent.columns, leading_dimension)) {}

  [[nodiscard]] hipblasLtMatrixLayout_t get() const noexcept {
    return descriptor_.get();
  }

private:
  const OwnedDeviceHandle<hipblasLtMatrixLayout_t, hipblasLtMatrixLayoutDestroy>
      descriptor_;
};

class MatmulPreference final {
public:
  MatmulPreference()
      : descriptor_(create_descriptor<hipblasLtMatmulPreferenceDestroy,
                                      hipblasLtMatmulPreference_t>(
            "hipblasLtMatmulPreferenceCreate", [](auto *handle) {
              return hipblasLtMatmulPreferenceCreate(handle);
            })) {
    // Existing contract: allocate the selected algorithm's queried workspace,
    // not a new arbitrary workspace cap.
    const std::uint64_t maximum_workspace =
        std::numeric_limits<std::uint64_t>::max();
    require_hipblaslt(hipblasLtMatmulPreferenceSetAttribute(
                          get(), HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                          &maximum_workspace, sizeof(maximum_workspace)),
                      "hipblasLtMatmulPreferenceSetAttribute");
  }

  [[nodiscard]] hipblasLtMatmulPreference_t get() const noexcept {
    return descriptor_.get();
  }

private:
  const OwnedDeviceHandle<hipblasLtMatmulPreference_t,
                          hipblasLtMatmulPreferenceDestroy>
      descriptor_;
};

struct ProblemDescriptors final {
  MatmulDescriptor descriptor;
  MatrixLayout first;
  MatrixLayout second;
  MatrixLayout result;
  explicit ProblemDescriptors(const HipBlasLtMatrixProduct &product)
      : descriptor(product), first(HIP_R_16BF,
                                   MatrixLayout::Extent{
                                       .rows = product.right.stored_rows,
                                       .columns = product.right.stored_columns,
                                   },
                                   product.right.leading_dimension),
        second(HIP_R_16BF,
               MatrixLayout::Extent{
                   .rows = product.left.stored_rows,
                   .columns = product.left.stored_columns,
               },
               product.left.leading_dimension),
        result(library_result_type(product.result_type),
               MatrixLayout::Extent{
                   .rows = product.output_columns,
                   .columns = product.output_rows,
               },
               checked_provider_leading_dimension(product.output_columns)) {}
};

constexpr int heuristic_candidate_limit = 32;

[[nodiscard]] std::optional<hipblasLtMatmulHeuristicResult_t>
select_heuristic_solution(const HipBlasLtHandle &handle,
                          const HipBlasLtMatrixProduct &product,
                          const ProblemDescriptors &layouts) {
  const MatmulPreference preference;
  std::array<hipblasLtMatmulHeuristicResult_t,
             static_cast<std::size_t>(heuristic_candidate_limit)>
      heuristics{};
  int returned_count = 0;
  const auto heuristic_status = hipblasLtMatmulAlgoGetHeuristic(
      handle.get(), layouts.descriptor.get(), layouts.first.get(),
      layouts.second.get(), layouts.result.get(), layouts.result.get(),
      preference.get(), heuristic_candidate_limit, heuristics.data(),
      &returned_count);
  if (heuristic_status != HIPBLAS_STATUS_NOT_SUPPORTED) {
    require_hipblaslt(heuristic_status, "hipblasLtMatmulAlgoGetHeuristic");
  }
  if (heuristic_status != HIPBLAS_STATUS_SUCCESS || returned_count <= 0) {
    return std::nullopt;
  }
  const auto count = static_cast<std::size_t>(
      std::min(returned_count, heuristic_candidate_limit));
  std::vector<hipblasLtMatmulHeuristicResult_t> usable;
  std::vector<std::string> kernel_names;
  std::vector<HeuristicCandidateMetadata> metadata;
  usable.reserve(count);
  kernel_names.reserve(count);
  metadata.reserve(count);
  for (std::size_t rank = 0U; rank < count; ++rank) {
    auto &entry = heuristics[rank];
    if (!heuristic_method_usable(static_cast<std::int32_t>(entry.state))) {
      continue;
    }
    usable.push_back(entry);
    kernel_names.push_back(
        hipblaslt_ext::getKernelNameFromAlgo(handle.get(), entry.algo));
    metadata.push_back({
        .heuristic_rank = rank,
        .workspace_bytes = entry.workspaceSize,
        .solution_index = hipblaslt_ext::getIndexFromAlgo(entry.algo),
        .kernel_name = kernel_names.back(),
    });
  }
  if (usable.empty()) {
    return std::nullopt;
  }
  const std::size_t chosen = select_heuristic_candidate_index(
      metadata, HeuristicProblemDimensions{
                    .provider_rows = product.output_columns,
                    .provider_columns = product.output_rows,
                    .shared_dimension = product.shared_dimension,
                    .compute_unit_count = handle.compute_unit_count(),
                });
  return usable[chosen];
}

[[nodiscard]] hipblasLtMatmulHeuristicResult_t
select_solution(const HipBlasLtHandle &handle,
                const HipBlasLtMatrixProduct &product,
                const ProblemDescriptors &layouts) {
  if (const auto chosen = select_heuristic_solution(handle, product, layouts);
      chosen.has_value()) {
    return chosen.value();
  }
  const float alpha = 1.0F;
  const float beta = 0.0F;
  std::vector<hipblasLtMatmulHeuristicResult_t> candidates;
  std::size_t checked_count = 0U;
  const hipblasStatus_t enumeration_status = hipblaslt_ext::getAllAlgos(
      handle.get(), hipblaslt_ext::GemmType::HIPBLASLT_GEMM,
      library_operation(product.right.operation),
      library_operation(product.left.operation), HIP_R_16BF, HIP_R_16BF,
      library_result_type(product.result_type),
      library_result_type(product.result_type), HIPBLAS_COMPUTE_32F,
      candidates);
  if (enumeration_status != HIPBLAS_STATUS_INVALID_VALUE &&
      enumeration_status != HIPBLAS_STATUS_NOT_SUPPORTED) {
    require_hipblaslt(enumeration_status, "hipBLASLt getAllAlgos");
  }
  if (enumeration_status == HIPBLAS_STATUS_SUCCESS) {
    for (auto &candidate : candidates) {
      ++checked_count;
      std::size_t workspace_bytes = 0U;
      const auto support_status = hipblaslt_ext::matmulIsAlgoSupported(
          handle.get(), layouts.descriptor.get(), &alpha, layouts.first.get(),
          layouts.second.get(), &beta, layouts.result.get(),
          layouts.result.get(), candidate.algo, workspace_bytes);
      if (support_status == HIPBLAS_STATUS_INVALID_VALUE) {
        continue;
      }
      require_hipblaslt(support_status, "hipBLASLt matmulIsAlgoSupported");
      candidate.workspaceSize = workspace_bytes;
      return candidate;
    }
  }
  const std::string_view width_hint =
      (product.result_type == ProviderResultType::fp32 &&
       product.output_columns < 8U)
          ? " (input/column widths below 8 have no hipBLASLt FP32-store "
            "method on gfx1151)"
          : "";
  throw DeviceBackendError(
      DeviceBackendErrorCode::provider_problem_unsupported,
      std::format(
          "hipBLASLt reports no solution{} for bf16 product {}x{} * {}x{} "
          "-> {}; column-major A={}({}x{},ld={}), B={}({}x{},ld={}), "
          "C/D={}x{},ld={}; vendor candidates={},checked={},query_status={}",
          width_hint, product.output_rows, product.shared_dimension,
          product.shared_dimension, product.output_columns,
          product.result_type == ProviderResultType::fp32 ? "FP32" : "BF16",
          product.right.operation == ProviderOperation::transpose ? "T" : "N",
          product.right.stored_rows, product.right.stored_columns,
          product.right.leading_dimension,
          product.left.operation == ProviderOperation::transpose ? "T" : "N",
          product.left.stored_rows, product.left.stored_columns,
          product.left.leading_dimension, product.output_columns,
          product.output_rows, product.output_columns, candidates.size(),
          checked_count, static_cast<int>(enumeration_status)));
}

} // namespace

class PreparedHipBlasLtProduct::State final {
public:
  const HipBlasLtHandle *owner;
  HipBlasLtProblemKey key;
  ProblemDescriptors layouts;
  hipblasLtMatmulHeuristicResult_t selected;
  ProviderSolutionEvidence evidence;

  State(const HipBlasLtHandle &handle, const HipBlasLtMatrixProduct &product)
      : owner(&handle), key(matrix_problem_key(product)), layouts(product),
        selected(select_solution(handle, product, layouts)),
        evidence{
            .kernel_name = hipblaslt_ext::getKernelNameFromAlgo(handle.get(),
                                                                selected.algo),
            .solution_index = hipblaslt_ext::getIndexFromAlgo(selected.algo),
            .workspace_bytes =
                static_cast<std::uint64_t>(selected.workspaceSize),
        } {}
};

PreparedHipBlasLtProduct::PreparedHipBlasLtProduct(
    const HipBlasLtHandle &handle, const HipBlasLtMatrixProduct &product)
    : state_(std::make_unique<State>(
          handle, scalar_equivalent_provider_product(product))) {}

PreparedHipBlasLtProduct::~PreparedHipBlasLtProduct() = default;

std::size_t PreparedHipBlasLtProduct::workspace_bytes() const noexcept {
  return state_->selected.workspaceSize;
}

ProviderSolutionEvidence PreparedHipBlasLtProduct::execute(
    const HipBlasLtHandle &handle, const HipBlasLtMatrixProduct &product,
    void *workspace, std::size_t workspace_capacity, hipStream_t stream) const {
  handle.observe_workspace_argument(workspace);
  if (state_->owner != &handle || matrix_problem_key(product) != state_->key) {
    throw DeviceBackendError(DeviceBackendErrorCode::invalid_extent,
                             "prepared hipBLASLt product binding changed");
  }
  if (workspace_bytes() > workspace_capacity ||
      (workspace_bytes() != 0U && workspace == nullptr)) {
    throw DeviceBackendError(DeviceBackendErrorCode::invalid_extent,
                             "prepared hipBLASLt workspace is insufficient");
  }
  const float alpha = 1.0F;
  const float beta = 0.0F;
  const auto &layouts = state_->layouts;
  require_hipblaslt(
      hipblasLtMatmul(handle.get(), layouts.descriptor.get(), &alpha,
                      product.right.values, layouts.first.get(),
                      product.left.values, layouts.second.get(), &beta,
                      product.result, layouts.result.get(), product.result,
                      layouts.result.get(), &state_->selected.algo,
                      workspace_bytes() == 0U ? nullptr : workspace,
                      state_->selected.workspaceSize, stream),
      "hipblasLtMatmul");
  // Retain the existing workspace-completion boundary. The caller also awaits
  // full product completion before publishing its provider evidence.
  if (workspace_bytes() != 0U) {
    require_hip(hipStreamSynchronize(stream), "hipBLASLt workspace release");
  }
  return state_->evidence;
}

} // namespace kamerton::hip::backend::detail
