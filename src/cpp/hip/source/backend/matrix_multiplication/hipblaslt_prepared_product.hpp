#pragma once

#include <memory>

#include "hipblaslt_matrix_route.hpp"

namespace kamerton::hip::backend::detail {

/** One immutable vendor problem and selected algorithm. Workspace belongs to
 * the loaded model's handle and is shared across its serialized products.
 * The owning handle/device outlives this object. Calls are serialized on that
 * owner's stream; only operand/result data addresses vary between executions.
 */
class PreparedHipBlasLtProduct final {
public:
  PreparedHipBlasLtProduct(const HipBlasLtHandle &handle,
                           const HipBlasLtMatrixProduct &product);
  ~PreparedHipBlasLtProduct();
  PreparedHipBlasLtProduct(const PreparedHipBlasLtProduct &) = delete;
  PreparedHipBlasLtProduct &
  operator=(const PreparedHipBlasLtProduct &) = delete;
  PreparedHipBlasLtProduct(PreparedHipBlasLtProduct &&) = delete;
  PreparedHipBlasLtProduct &operator=(PreparedHipBlasLtProduct &&) = delete;

  [[nodiscard]] ProviderSolutionEvidence
  execute(const HipBlasLtHandle &handle, const HipBlasLtMatrixProduct &product,
          void *workspace, std::size_t workspace_capacity,
          hipStream_t stream) const;
  [[nodiscard]] std::size_t workspace_bytes() const noexcept;

private:
  class State;
  std::unique_ptr<State> state_;
};

} // namespace kamerton::hip::backend::detail
