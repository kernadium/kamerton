#pragma once

#include <optional>
#include <span>
#include <variant>
#include <vector>

#include "tensor_io_internal.hpp"
#ifdef KAMERTON_HAS_HIP_DEVICE
#include "../backend/hip_device/hip_device_executor.hpp"
#include "../backend/optimizer_device/optimizer_device_port.hpp"
#include "../backend/residual_graph/device_graph_request.hpp"
#include "kamerton/hip/kernels/kernel_contract.hpp"
#endif

// Declarations the forward and backward verbs and their device parts share
// (forward.cpp, backward.cpp, device_forward.cpp, device_backward.cpp). The
// inline namespace keeps unqualified lookup inside detail unchanged.

namespace kamerton::hip::runner::detail {
struct AdmittedActivationCache;
}

namespace kamerton::hip::runner::detail::inline forward_internal {

struct ForwardComputation final {
  engine::GraphOutput prediction;
  std::optional<dtypes::OwnedTensor<float>> loss;
  std::vector<tensorpack::TensorRecord> cache_records;
};

using SourceTarget = std::variant<dtypes::OwnedTensor<float>,
                                  dtypes::OwnedTensor<std::uint32_t>>;

[[nodiscard]] SourceTarget
read_target(const configuration::AdmittedConfiguration &configuration,
            const ::kamerton::artifacts::ArtifactPayload &target);

#ifdef KAMERTON_HAS_HIP_DEVICE

using backend::detail::device_blocks;
using backend::detail::device_graph;
using backend::detail::publish_device_compute;

struct DeviceBackwardRecords final {
  std::vector<tensorpack::TensorRecord> activation_cache;
  std::vector<tensorpack::TensorRecord> backward;
  std::vector<tensorpack::TensorRecord> gradients;
};

[[nodiscard]] DeviceBackwardRecords compute_device_backward_records(
    const configuration::AdmittedConfiguration &configuration,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
    const engine::InitializedEngine &owner,
    const AdmittedActivationCache *cache = nullptr, bool observe_cache = false);

[[nodiscard]] ForwardComputation
compute_device_forward(const engine::InitializedEngine &owner,
                       const dtypes::TensorView<float> &input,
                       const std::optional<engine::GraphTarget> &target,
                       bool retain_cache);
[[nodiscard]] BackwardArtifacts execute_device_backward(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
    const engine::InitializedEngine &owner,
    const AdmittedActivationCache *cache = nullptr);

[[nodiscard]] configuration::LossIdentity
require_loss_identity(const configuration::AdmittedConfiguration &configuration,
                      std::string_view message);

[[nodiscard]] backend::DeviceGraphLossForwardRequest
device_loss_forward_request(
    const engine::InitializedEngine &owner,
    const dtypes::TensorView<float> &input,
    std::span<const backend::DeviceResidualBlockParameters> blocks,
    configuration::LossIdentity loss_identity,
    const SourceTarget &target_values);

/** Runs one device operation; a device class-index refusal keeps the host
 * route's target-mismatch classification. */
template <typename Operation>
[[nodiscard]] auto with_device_target_refusal(Operation &&operation) {
  try {
    return std::forward<Operation>(operation)();
  } catch (const kernels::KernelError &error) {
    if (error.code() == kernels::KernelErrorCode::class_index_out_of_range) {
      throw engine::EngineError(engine::EngineErrorCode::target_mismatch,
                                error.what());
    }
    throw;
  }
}

#endif

} // namespace kamerton::hip::runner::detail::inline forward_internal
