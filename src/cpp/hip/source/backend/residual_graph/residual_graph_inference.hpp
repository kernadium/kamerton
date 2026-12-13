#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "../hip_device/hip_device_graph_requests.hpp"
#include "../matrix_multiplication/hipblaslt_matrix_route.hpp"
#include "kamerton/hip/engine/materialization_capacity.hpp"

namespace kamerton::hip::backend {

namespace detail {
void require_inference_projection_count(std::uint64_t launched,
                                        std::uint64_t blocks);
} // namespace detail

struct ResidentInferenceResources final {
  detail::PreparedMatrixResources matrix;
  std::uint64_t known_host_bytes_without_workspace = 0U;
  std::uint64_t known_host_bytes = 0U;
};

/** One snapshot of device compute weights, without optimizer, gradients or
 * backward activations. Input/intermediate/output device scratch is retained
 * by this owner; published host output belongs to the individual call.
 * This internal lifetime defines no ordinary request sequence or timing API. */
class DeviceResidentInferenceOwner final {
public:
  DeviceResidentInferenceOwner(
      const DeviceOutputProjectedResidualGraphForwardRequest &request,
      const configuration::ExecutionConfiguration &execution,
      const std::optional<engine::capacity::MaterializationLimit> &host_limit =
          engine::capacity::query_host_materialization_limit(),
      std::size_t injected_workspace_bytes = 0U);
  ~DeviceResidentInferenceOwner();
  DeviceResidentInferenceOwner(const DeviceResidentInferenceOwner &) = delete;
  DeviceResidentInferenceOwner &
  operator=(const DeviceResidentInferenceOwner &) = delete;
  DeviceResidentInferenceOwner(DeviceResidentInferenceOwner &&) noexcept;
  DeviceResidentInferenceOwner &
  operator=(DeviceResidentInferenceOwner &&) noexcept;

  [[nodiscard]] DeviceGraphOutputResult
  predict(const dtypes::TensorView<float> &input);
  /** Plant one cached return at the native execution seam; real launch witness
   * must refuse it. */
  void inject_output_reuse_once();
  [[nodiscard]] std::uint64_t completed_forward_count() const noexcept;
  /** Actual successful projection launches, including a failed call's prefix.
   * A successful prediction additionally observed final stream completion. */
  [[nodiscard]] std::uint64_t launched_projection_count() const noexcept;
  /** Actual fixed weight extent, including retained conversion staging/status
   * but excluding the separately accounted resident forward scratch.
   */
  [[nodiscard]] std::uint64_t resident_weight_bytes() const noexcept;
  /** Successful vendor problems prepared by this loaded owner's context.
   * No-method refusals retain their existing fallback, not a prepared method.
   */
  [[nodiscard]] std::size_t prepared_matrix_problem_count() const noexcept;
  /** Actual known host lifecycle peak used by the capacity guard, including
   * device storage on integrated devices and selected vendor workspace. */
  [[nodiscard]] ResidentInferenceResources
  preparation_resources() const noexcept;

private:
  class State;
  std::unique_ptr<State> state_;
};

} // namespace kamerton::hip::backend
