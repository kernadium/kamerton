#include "activation_cache_internal.hpp"

#include <array>
#include <cstdint>
#include <utility>

#include "kamerton/kokkos/engine/engine.hpp"

namespace kamerton::kokkos::engine::detail {

CacheMatrixShapes cache_matrix_shapes(const InitializedEngine &engine) {
  const auto &model = engine.model_configuration();
  const auto batch =
      static_cast<std::uint64_t>(engine.workload_configuration().batch_size());
  return {
      .batch = batch,
      .residual = ::kamerton::configuration::batch_matrix_shape(
          batch, model.model_width()),
      .intermediate = ::kamerton::configuration::batch_matrix_shape(
          batch, model.intermediate_width()),
  };
}

std::vector<CacheTensorSpec> cache_inventory(const InitializedEngine &engine) {
  const auto &model = engine.model_configuration();
  const auto &execution = engine.execution_configuration();
  const auto compute = execution.data_types().compute;
  if ((compute != configuration::NumericDataType::fp32 &&
       compute != configuration::NumericDataType::bf16) ||
      execution.data_types().storage != compute) {
    throw EngineError(EngineErrorCode::graph_operation_refused,
                      "cache dtype route differs from the admitted execution");
  }
  const auto dtype = compute == configuration::NumericDataType::fp32
                         ? contracts::ElementDataType::binary32
                         : contracts::ElementDataType::bfloat16;
  const CacheMatrixShapes shapes = cache_matrix_shapes(engine);
  const ::kamerton::configuration::TensorShape statistics(
      std::array{shapes.batch});
  std::vector<CacheTensorSpec> inventory;
  for (const auto &parameter : engine.parameter_registry().entries()) {
    inventory.push_back({
        .name = "parameters." + parameter.canonical_name(),
        .shape = parameter.shape(),
        .dtype = dtype,
    });
  }
  inventory.push_back({
      .name = "input",
      .shape = shapes.matrix(model.input_width()),
      .dtype = dtype,
  });
  inventory.push_back(
      {.name = "input_projection", .shape = shapes.residual, .dtype = dtype});
  const auto normalization = [&](const std::string &prefix) {
    inventory.push_back({
        .name = prefix + ".normalized",
        .shape = shapes.residual,
        .dtype = dtype,
    });
    inventory.push_back({
        .name = prefix + ".mean_square",
        .shape = statistics,
        .dtype = contracts::ElementDataType::binary32,
    });
    inventory.push_back({
        .name = prefix + ".inverse_root_mean_square",
        .shape = statistics,
        .dtype = contracts::ElementDataType::binary32,
    });
  };
  for (std::size_t block = 0U; std::cmp_less(block, model.block_count());
       ++block) {
    const auto prefix = cache_block_prefix(block);
    normalization(prefix + "normalization");
    for (const auto *const role :
         {"up_projection", "gate_projection", "gated_activation"}) {
      inventory.push_back({
          .name = prefix + role,
          .shape = shapes.intermediate,
          .dtype = dtype,
      });
    }
    inventory.push_back({
        .name = prefix + "down_projection",
        .shape = shapes.residual,
        .dtype = dtype,
    });
    inventory.push_back({
        .name = prefix + "residual_stream",
        .shape = shapes.residual,
        .dtype = dtype,
    });
  }
  normalization("final_normalization");
  inventory.push_back({
      .name = "output",
      .shape = shapes.matrix(model.output_width()),
      .dtype = dtype,
  });
  return inventory;
}

} // namespace kamerton::kokkos::engine::detail
