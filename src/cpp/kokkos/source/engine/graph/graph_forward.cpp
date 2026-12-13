#include "kamerton/kokkos/engine/graph.hpp"

#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "../../backend/device_storage/device_tensor_internal.hpp"
#include "../compute/compute_tensor.hpp"
#include "../engine_internal.hpp"
#include "../execution_profile.hpp"
#include "../input_projection/input_projection_forward.hpp"
#include "graph_error_boundary.hpp"
#include "graph_evaluation.hpp"
#include "graph_internal.hpp"
#include "kamerton/kokkos/engine/engine.hpp"
#include "kamerton/kokkos/engine/error.hpp"

namespace kamerton::kokkos::engine {
namespace {

template <backend::DeviceComputeElement Element>
void require_profile(const configuration::ExecutionConfiguration &execution) {
  constexpr auto expected = std::is_same_v<Element, float>
                                ? configuration::NumericDataType::fp32
                                : configuration::NumericDataType::bf16;
  detail::require_graph_execution(execution);
  if (execution.data_types().compute != expected) {
    throw EngineError(EngineErrorCode::graph_operation_refused,
                      "graph dtype route differs from the admitted execution");
  }
}

template <backend::DeviceComputeElement Element>
[[nodiscard]] detail::ForwardState<Element> execute_forward(
    const InitializedEngine &engine, backend::DeviceProductWorkspace &workspace,
    const backend::DeviceTensorView &input, std::string batch_identity) {
  const auto &model = engine.model_configuration();
  require_profile<Element>(engine.execution_configuration());
  detail::require_graph_input(model, engine.workload_configuration(), input);
  const backend::detail::ScopedSessionStoragePool storage_pool(workspace);
  backend::detail::ScopedDeferredStatusPhase deferred_phase(
      "kamerton_kokkos_graph_forward_status");
  auto input_owner = detail::compute_storage<Element>(input);
  const auto compute_input = detail::compute_view(input, input_owner);
  detail::ComputeParameterRegistry<Element> parameters(
      engine.parameter_registry());
  auto input_projection =
      std::make_unique<backend::BasicDeviceMatrixMultiplicationResult<Element>>(
          detail::input_projection_forward(
              compute_input, parameters.get("input_projection.weight").view(),
              workspace));
  const backend::BasicDeviceTensorView<Element> residual_stream =
      detail::canonical_view(input_projection->result(),
                             input_projection->shape());
  std::vector<detail::BlockForwardState<Element>> blocks;
  blocks.reserve(static_cast<std::size_t>(model.block_count()));
  auto final_normalization = detail::evaluate_final_rms_normalization(
      model, parameters, residual_stream, workspace,
      [&](std::size_t index, auto block_input, auto operations) {
        blocks.emplace_back(index, std::move(block_input),
                            std::move(operations));
        const auto &result = blocks.back().operation_results.residual_result();
        return detail::canonical_view(result.next_residual_stream(),
                                      result.next_residual_stream_shape());
      });
  auto output_projection = detail::evaluate_output_projection(
      model, parameters, final_normalization, workspace);
  deferred_phase.complete_and_validate(
      {
          .launch_error_context = "Kokkos graph forward completion",
          .completion_fence_label =
              model.output_bias() ? "Kamerton ordinary dense-forward completion"
                                  : "Kamerton library-product store completion",
      },
      "execution Kokkos graph forward");
  return detail::ForwardState<Element>(
      ParameterGenerationIdentity(
          engine.parameter_generation_identity().value()),
      std::move(batch_identity), std::move(input_owner), compute_input,
      std::move(parameters), std::move(input_projection), std::move(blocks),
      std::move(final_normalization), std::move(output_projection));
}

} // namespace

GraphForwardResult forward(InitializedEngine &engine,
                           const backend::DeviceTensorView &input,
                           std::string batch_identity) {
  detail::require_no_outstanding_authority(engine.forward_authority_);
  if (!::kamerton::configuration::is_valid_batch_identity(batch_identity)) {
    throw EngineError(EngineErrorCode::invalid_batch_identity,
                      "batch identity is outside the bounded ASCII grammar");
  }
  return detail::graph_error_boundary([&] {
    auto &workspace = engine.product_workspace();
    return GraphForwardResult(detail::install_retained_forward_authority(
        engine.forward_authority_,
        engine.execution_configuration().data_types().compute,
        [&]<backend::DeviceComputeElement Element>(
            std::type_identity<Element>) {
          return execute_forward<Element>(engine, workspace, input,
                                          std::move(batch_identity));
        }));
  });
}

} // namespace kamerton::kokkos::engine
