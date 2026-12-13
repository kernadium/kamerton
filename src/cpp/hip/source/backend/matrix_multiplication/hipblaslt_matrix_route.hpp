#pragma once

#include <hip/hip_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

#include "../device_storage/device_tensor_views.hpp"
#include "../hip_device/hip_device_executor.hpp"

namespace kamerton::hip::backend::detail {

struct HipBlasLtMatrixProduct;
class DeviceContext;
class PreparedHipBlasLtProduct;

/** Observations of actual owned resources, not predicted allocation counts. */
struct PreparedMatrixResources final {
  std::size_t preparation_attempts = 0U;
  std::size_t cached_no_method_count = 0U;
  std::size_t required_workspace_bytes = 0U;
  std::size_t reserved_workspace_bytes = 0U;
  const void *workspace_address = nullptr;
  std::size_t workspace_allocations = 0U;
  std::size_t workspace_execution_count = 0U;
  std::size_t workspace_argument_mismatches = 0U;
};

/** Shared only by this engine's vendor-binding translation units. */
void require_hipblaslt(std::int32_t status, std::string_view operation);

class HipBlasLtHandle;

struct BackendLibraryIdentity final {
  std::array<unsigned int, 3U> rocm{};
  std::string hipblaslt;
  bool operator==(const BackendLibraryIdentity &) const = default;
};
// Pinned trace identity; runtime admission still requires the live pair to
// match.
inline constexpr auto last_trace_checked_rocm = std::array{10U, 2U, 0U};
inline constexpr std::string_view last_trace_checked_hipblaslt =
    "1.5.0.8faffed0f";
[[nodiscard]] BackendLibraryIdentity
query_live_backend_identity(const HipBlasLtHandle &handle);
[[nodiscard]] inline bool
backend_identity_matches_trace(const BackendLibraryIdentity &live,
                               const BackendLibraryIdentity &checked) {
  return live.rocm[0U] != 0U && !live.hipblaslt.empty() && live == checked;
}
[[nodiscard]] inline bool
backend_identity_matches_trace(const BackendLibraryIdentity &live) {
  return live.rocm[0U] != 0U && !live.hipblaslt.empty() &&
         live.rocm == last_trace_checked_rocm &&
         live.hipblaslt == last_trace_checked_hipblaslt;
}

/** Owns one hipBLASLt library handle. The handle binds no stream; every
 * product names the executor's stream explicitly. Vendor headers remain
 * confined to the binding translation units. Prepared products are owned
 * here, never by a process-global or thread-local cache. Calls are serialized
 * by the owning loaded model/device context. Const denotes unchanged numerical
 * inputs, not thread safety: preparation, execution and resource observations
 * all require exclusive use of the owner. */
class HipBlasLtHandle final {
public:
  /** Nonzero injection exercises reservation/capacity only, never selection or
   * vendor execution arguments. Ordinary owners always use zero. */
  explicit HipBlasLtHandle(std::size_t injected_workspace_bytes = 0U);
  ~HipBlasLtHandle();
  HipBlasLtHandle(const HipBlasLtHandle &) = delete;
  HipBlasLtHandle &operator=(const HipBlasLtHandle &) = delete;
  HipBlasLtHandle(HipBlasLtHandle &&) = delete;
  HipBlasLtHandle &operator=(HipBlasLtHandle &&) = delete;

  /** The library's opaque handle value (hipblasLtHandle_t). */
  [[nodiscard]] void *get() const noexcept { return value_; }
  /** Active compute-unit count queried from the owning HIP device. */
  [[nodiscard]] std::uint64_t compute_unit_count() const noexcept {
    return compute_unit_count_;
  }
  [[nodiscard]] ProviderSolutionEvidence
  execute(const HipBlasLtMatrixProduct &original, hipStream_t stream) const;
  void prepare(const HipBlasLtMatrixProduct &product) const;
  [[nodiscard]] std::size_t required_workspace_bytes() const noexcept;
  void reserve_workspace() const;
  [[nodiscard]] std::size_t prepared_product_count() const noexcept;
  [[nodiscard]] PreparedMatrixResources resources() const noexcept;
  /** One-shot fault at the actual uncached preparation boundary. Never alters
   * a method, result or cached refusal; used by native failure regressions. */
  void inject_preparation_library_failure_once();

private:
  class ProductCache;
  std::unique_ptr<ProductCache> products_;
  void *value_ = nullptr;
  std::int32_t device_index_ = 0;
  std::uint64_t compute_unit_count_ = 1U;
  const std::size_t injected_workspace_bytes_;
  [[nodiscard]] PreparedHipBlasLtProduct &
  prepared_product(const HipBlasLtMatrixProduct &original) const;
  void ensure_workspace(std::size_t required_workspace) const;
  friend class PreparedHipBlasLtProduct;
  void observe_workspace_argument(const void *workspace) const noexcept;
};

/** How the provider reads one stored column-major operand. */
enum class ProviderOperation : std::uint8_t {
  none,
  transpose,
};

/** The single declared store of one provider product. */
enum class ProviderResultType : std::uint8_t {
  bf16,
  fp32,
};

/** One bf16 operand in hipBLASLt's column-major vocabulary: `values` is the
 * device address of the operand's first logical element, and the operand is
 * stored as a `stored_rows` by `stored_columns` column-major matrix whose
 * `operation` yields the logical operand. */
struct HipBlasLtOperand final {
  const std::uint16_t *values;
  ProviderOperation operation;
  std::uint64_t stored_rows;
  std::uint64_t stored_columns;
  std::int64_t leading_dimension;
};

struct Bf16MatrixLayoutInput final {
  const std::uint16_t *values = nullptr;
  std::uint64_t rows = 0U;
  std::uint64_t columns = 0U;
  std::uint64_t row_stride = 0U;
  std::uint64_t column_stride = 0U;
};

struct CanonicalBf16Operand final {
  HipBlasLtOperand operand;
  MatrixStorageOrder storage_order;
};

/** Maps a unit-stride BF16 matrix view to its canonical column-major hipBLASLt
 * operand descriptor, normalizing contiguous 1-row and 1-column views to
 * ProviderOperation::none. Returns std::nullopt when neither axis has valid
 * unit stride. */
[[nodiscard]] std::optional<CanonicalBf16Operand>
canonical_bf16_operand(const Bf16MatrixLayoutInput &input);

/** cpp_hip's row-major result[output_rows, output_columns] = left * right, fp32
 * compute, written to a fresh canonical row-major `result`. */
struct HipBlasLtMatrixProduct final {
  HipBlasLtOperand left{};
  HipBlasLtOperand right{};
  std::uint64_t output_rows = 0U;
  std::uint64_t output_columns = 0U;
  std::uint64_t shared_dimension = 0U;
  void *result = nullptr;
  ProviderResultType result_type = ProviderResultType::bf16;
  /** Optional packed, already compute-rounded BF16 output-feature bias.
   * Added in fp32 by the provider before the single result store. */
  const std::uint16_t *bias = nullptr;
};

/** Every transpose of an entirely scalar product is identity. Bind its
 * provider operands TN without changing any address, extent or stride. */
[[nodiscard]] constexpr HipBlasLtMatrixProduct
scalar_equivalent_provider_product(HipBlasLtMatrixProduct product) noexcept {
  if (product.output_rows == 1U && product.output_columns == 1U &&
      product.shared_dimension == 1U && product.left.stored_rows == 1U &&
      product.left.stored_columns == 1U && product.right.stored_rows == 1U &&
      product.right.stored_columns == 1U) {
    product.right.operation = ProviderOperation::transpose;
    product.left.operation = ProviderOperation::none;
  }
  return product;
}

/** Executes one product through the provider's own heuristic selection and
 * returns the provider-reported identity of the solution it executed. A
 * problem for which the provider reports no solution is refused with
 * provider_problem_unsupported; nothing falls back to another mechanism. */
[[nodiscard]] ProviderSolutionEvidence
execute_hipblaslt_matrix_product(const HipBlasLtHandle &handle,
                                 const HipBlasLtMatrixProduct &product,
                                 hipStream_t stream);

/** A returned candidate can reject its method without failing the query;
 * all other unsuccessful states propagate as library errors. The integer
 * boundary keeps the vendor enum confined to the binding translation unit. */
[[nodiscard]] bool heuristic_method_usable(std::int32_t status);

/** Executes a BF16-operand matrix product through hipBLASLt and emits its
 * process-scoped product evidence. Shapes hipBLASLt cannot solve fail closed
 * with provider_problem_unsupported. */
[[nodiscard]] ProviderSolutionEvidence
execute_bf16_matrix_product(const HipBlasLtHandle &handle,
                            const HipBlasLtMatrixProduct &product,
                            const DeviceContext &context);

/** Resident BF16 products never pass through standalone host staging. */
void prepare_resident_bf16_matrix_product(DeviceMatrixView left,
                                          DeviceMatrixView right,
                                          DeviceComputeWritePointer result,
                                          std::uint32_t output_rows,
                                          std::uint32_t output_columns,
                                          std::uint64_t shared_dimension,
                                          const DeviceContext &context);

[[nodiscard]] ProviderSolutionEvidence execute_resident_bf16_matrix_product(
    DeviceMatrixView left, DeviceMatrixView right,
    DeviceComputeWritePointer result, std::uint32_t output_rows,
    std::uint32_t output_columns, std::uint64_t shared_dimension,
    std::uint32_t *nonfinite_status, const DeviceContext &context);

void launch_device_matrix_multiplication(
    DeviceMatrixView left, DeviceMatrixView right,
    DeviceComputeWritePointer result, std::uint32_t output_rows,
    std::uint32_t output_columns, std::uint64_t shared_dimension,
    std::uint32_t *nonfinite_status, const DeviceContext &context);

} // namespace kamerton::hip::backend::detail
