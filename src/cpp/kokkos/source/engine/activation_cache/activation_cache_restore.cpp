#include "kamerton/kokkos/engine/activation_cache.hpp"

#include <Kokkos_Core.hpp>

#include <type_traits>
#include <utility>

#include "../../backend/activation_cache_access.hpp"
#include "../../backend/device_storage/device_tensor_internal.hpp"
#include "../engine_internal.hpp"
#include "../graph/graph_internal.hpp"
#include "activation_cache_internal.hpp"
#include "kamerton/kokkos/engine/engine.hpp"
#include "kamerton/kokkos/engine/error.hpp"

namespace kamerton::kokkos::engine {
namespace {
using detail::CacheStorage;
using detail::take_cache_storage;
using Access = backend::detail::ActivationCacheAccess;

template <backend::DeviceComputeElement Element>
backend::BasicDeviceRmsNormForwardResult<Element>
restore_normalization(CacheStorage &storage, const std::string &prefix,
                      const ::kamerton::configuration::TensorShape &shape,
                      const backend::DeviceRouteEvidence &route) {
  return Access::normalization(
      take_cache_storage<Element>(storage, prefix + ".normalized"),
      take_cache_storage<float>(storage, prefix + ".mean_square"),
      take_cache_storage<float>(storage, prefix + ".inverse_root_mean_square"),
      shape, route);
}

template <backend::DeviceComputeElement Element>
detail::ComputeParameterRegistry<Element>
restore_parameters(CacheStorage &storage, const InitializedEngine &engine) {
  std::vector<detail::ComputeParameterEntry<Element>> entries;
  entries.reserve(engine.parameter_registry().entries().size());
  for (const auto &master : engine.parameter_registry().entries()) {
    entries.emplace_back(master.canonical_name(), master.shape(),
                         take_cache_storage<Element>(
                             storage, "parameters." + master.canonical_name()));
  }
  return detail::ComputeParameterRegistry<Element>(std::move(entries));
}

template <backend::DeviceComputeElement Element>
detail::ForwardState<Element>
restore_cache_state(const InitializedEngine &engine,
                    const tensorpack::TensorPack &pack,
                    std::string batch_identity) {
  const auto inventory = detail::cache_inventory(engine);
  const auto decoded = detail::decode_cache_values(engine, pack, inventory);
  // Complete host admission precedes every device allocation/upload. Restored
  // operands retain authenticated stored bits; no forward arithmetic is run.
  auto storage = detail::upload_cache_values(inventory, decoded);
  const auto &model = engine.model_configuration();
  const detail::CacheMatrixShapes shapes = detail::cache_matrix_shapes(engine);
  const auto residual_shape = shapes.residual;
  const auto &intermediate_shape = shapes.intermediate;
  const backend::DeviceRouteEvidence route{
      .runtime_architecture = backend::detail::runtime_architecture(
          backend::detail::execution_device_ordinal(
              backend::DeviceExecutionSpace{})),
      .provider_id = "project_owned_kokkos",
      .numeric_route = "authenticated_snapshot_no_forward_arithmetic",
      .reduction_route = "none_snapshot_restore",
      .contraction_policy = KAMERTON_FP_CONTRACT,
      .nonfinite_status_route = "authenticated_finite_payload",
      .layout_materialization_count = 0U,
  };
  auto parameters = restore_parameters<Element>(storage, engine);
  auto input_owner = std::make_unique<backend::DeviceStorage<Element>>(
      take_cache_storage<Element>(storage, "input"));
  auto input =
      detail::canonical_view(*input_owner, shapes.matrix(model.input_width()));
  auto input_projection =
      std::make_unique<backend::BasicDeviceMatrixMultiplicationResult<Element>>(
          Access::projection(
              take_cache_storage<Element>(storage, "input_projection"),
              residual_shape, route));
  auto residual =
      detail::canonical_view(input_projection->result(), residual_shape);
  std::vector<detail::BlockForwardState<Element>> blocks;
  blocks.reserve(static_cast<std::size_t>(model.block_count()));
  for (std::size_t block = 0U; std::cmp_less(block, model.block_count());
       ++block) {
    const auto prefix = detail::cache_block_prefix(block);
    auto operation = detail::ActivationCacheBuilder::block(
        restore_normalization<Element>(storage, prefix + "normalization",
                                       residual_shape, route),
        Access::projection(
            take_cache_storage<Element>(storage, prefix + "up_projection"),
            intermediate_shape, route),
        Access::projection(
            take_cache_storage<Element>(storage, prefix + "gate_projection"),
            intermediate_shape, route),
        take_cache_storage<Element>(storage, prefix + "gated_activation"),
        Access::projection(
            take_cache_storage<Element>(storage, prefix + "down_projection"),
            residual_shape, route),
        Access::residual(
            take_cache_storage<Element>(storage, prefix + "residual_stream"),
            residual_shape, route),
        route);
    blocks.emplace_back(block, residual, std::move(operation));
    const auto &result = blocks.back().operation_results.residual_result();
    residual =
        detail::canonical_view(result.next_residual_stream(), residual_shape);
  }
  auto final_normalization = restore_normalization<Element>(
      storage, "final_normalization", residual_shape, route);
  const auto output_shape = shapes.matrix(model.output_width());
  auto output_storage = take_cache_storage<Element>(storage, "output");
  detail::OutputProjection<Element> output =
      model.output_bias()
          ? detail::OutputProjection<Element>(
                Access::dense(std::move(output_storage), output_shape, route))
          : detail::OutputProjection<Element>(Access::projection(
                std::move(output_storage), output_shape, route));
  Kokkos::fence();
  return detail::ForwardState<Element>(
      ParameterGenerationIdentity(
          engine.parameter_generation_identity().value()),
      std::move(batch_identity), std::move(input_owner), std::move(input),
      std::move(parameters), std::move(input_projection), std::move(blocks),
      std::move(final_normalization), std::move(output));
}

} // namespace

GraphForwardResult load_activation_cache(
    InitializedEngine &engine, const tensorpack::TensorPack &pack,
    const ParameterGenerationIdentity &generation, std::string batch_identity) {
  detail::require_no_outstanding_authority(engine.forward_authority_);
  if (generation != engine.parameter_generation_identity()) {
    throw EngineError(EngineErrorCode::stale_or_missing_activation_cache,
                      "cache generation differs from authenticated parameters");
  }
  if (!::kamerton::configuration::is_valid_batch_identity(batch_identity)) {
    throw EngineError(EngineErrorCode::invalid_batch_identity,
                      "cache batch identity is outside its canonical grammar");
  }
  return detail::engine_allocation_boundary(
      "Kokkos activation cache load", [&] {
        return GraphForwardResult(detail::install_retained_forward_authority(
            engine.forward_authority_,
            engine.execution_configuration().data_types().compute,
            [&]<backend::DeviceComputeElement Element>(
                std::type_identity<Element>) {
              return restore_cache_state<Element>(engine, pack,
                                                  std::move(batch_identity));
            }));
      });
}

} // namespace kamerton::kokkos::engine
