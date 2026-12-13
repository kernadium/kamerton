#include "kamerton/hip/engine/state.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "../engine_internal.hpp"
#include "kamerton/dtypes/finite_validation.hpp"
#include "kamerton/dtypes/scalar_conversion.hpp"
#include "kamerton/hip/engine/engine.hpp"
#include "kamerton/tensorpack/serialization.hpp"

namespace kamerton::hip::engine {
namespace {

namespace wire = ::kamerton::tensorpack::serialization;

[[noreturn]] void malformed() {
  throw EngineError(
      EngineErrorCode::tensorpack_refused,
      "activation cache differs from the native forward inventory");
}

[[nodiscard]] std::size_t native_extent(std::uint64_t extent) {
  return configuration::checked_native_extent(
      extent, "graph tensor extent", [](const std::string &message) {
        return EngineError(EngineErrorCode::extent_unrepresentable, message);
      });
}

[[nodiscard]] std::string block_prefix(std::size_t block_number) {
  return configuration::format_graph_block_prefix(block_number, [] {
    return EngineError(EngineErrorCode::graph_operation_refused,
                       "block number is outside the GRAPH-001 name grammar");
  });
}

template <typename Element> [[nodiscard]] Element compute_value(float value) {
  dtypes::validate_finite(std::bit_cast<std::uint32_t>(value),
                          dtypes::Binary32Bits{});
  if constexpr (std::is_same_v<Element, float>) {
    return value;
  } else {
    return dtypes::BFloat16::from_bits(dtypes::convert_scalar(
        std::bit_cast<std::uint64_t>(static_cast<double>(value)),
        dtypes::BFloat16Bits{}));
  }
}

template <typename Element>
[[nodiscard]] std::vector<Element>
read_values(const tensorpack::TensorPack &pack, std::string_view name,
            const ::kamerton::configuration::TensorShape &shape) {
  constexpr bool binary32 = std::is_same_v<Element, float>;
  constexpr auto dtype = binary32 ? dtypes::ElementDataType::binary32
                                  : dtypes::ElementDataType::bfloat16;
  const auto *record = pack.find(name);
  if (record == nullptr || record->element_data_type() != dtype ||
      !std::ranges::equal(record->shape(), shape.dimensions())) {
    malformed();
  }
  return detail::decode_finite_record_values(
      record->payload(), native_extent(shape.checked_element_count()),
      std::type_identity<Element>{});
}

template <typename Element>
void validate_normalization(
    const tensorpack::TensorPack &pack, const std::string &prefix,
    const ::kamerton::configuration::TensorShape &shape) {
  const ::kamerton::configuration::TensorShape statistics(
      std::array{shape.dimension(0U)});
  static_cast<void>(read_values<Element>(pack, prefix + ".normalized", shape));
  static_cast<void>(
      read_values<float>(pack, prefix + ".mean_square", statistics));
  static_cast<void>(read_values<float>(
      pack, prefix + ".inverse_root_mean_square", statistics));
}

template <typename Element>
void validate_parameters(const InitializedEngine &engine,
                         const tensorpack::TensorPack &pack) {
  for (const auto &parameter : engine.parameter_registry().entries()) {
    const auto values = read_values<Element>(
        pack, "parameters." + parameter.canonical_name(), parameter.shape());
    const auto expected = parameter.tensor().values();
    for (std::size_t index = 0U; index < expected.size(); ++index) {
      const auto converted = compute_value<Element>(expected[index]);
      if constexpr (std::is_same_v<Element, float>) {
        if (std::bit_cast<std::uint32_t>(values[index]) !=
            std::bit_cast<std::uint32_t>(converted)) {
          malformed();
        }
      } else if (values[index].bits() != converted.bits()) {
        malformed();
      }
    }
  }
}

template <typename Element>
void validate_inventory(const InitializedEngine &engine,
                        const tensorpack::TensorPack &pack) {
  const auto &model = engine.model_configuration();
  const auto batch =
      static_cast<std::uint64_t>(engine.workload_configuration().batch_size());
  const auto residual_shape =
      configuration::batch_matrix_shape(batch, model.model_width());
  const auto intermediate_shape =
      configuration::batch_matrix_shape(batch, model.intermediate_width());
  // Each block retains seven tensors; the graph retains input, input
  // projection, three final normalization tensors and output, plus parameters.
  const auto expected_count =
      engine.parameter_registry().entries().size() + 6U +
      (7U * static_cast<std::size_t>(model.block_count()));
  if (pack.records().size() != expected_count) {
    malformed();
  }
  validate_parameters<Element>(engine, pack);
  static_cast<void>(read_values<Element>(
      pack, "input",
      configuration::batch_matrix_shape(batch, model.input_width())));
  static_cast<void>(
      read_values<Element>(pack, "input_projection", residual_shape));
  for (std::size_t index = 0U; std::cmp_less(index, model.block_count());
       ++index) {
    const auto prefix = block_prefix(index);
    validate_normalization<Element>(pack, prefix + "normalization",
                                    residual_shape);
    static_cast<void>(read_values<Element>(pack, prefix + "up_projection",
                                           intermediate_shape));
    static_cast<void>(read_values<Element>(pack, prefix + "gate_projection",
                                           intermediate_shape));
    static_cast<void>(read_values<Element>(pack, prefix + "gated_activation",
                                           intermediate_shape));
    static_cast<void>(
        read_values<Element>(pack, prefix + "residual_stream", residual_shape));
  }
  validate_normalization<Element>(pack, "final_normalization", residual_shape);
  const auto output_shape =
      configuration::batch_matrix_shape(batch, model.output_width());
  static_cast<void>(read_values<Element>(pack, "output", output_shape));
}

} // namespace

tensorpack::ResourceBudget activation_cache_resource_budget(
    const configuration::ModelConfiguration &model,
    const configuration::WorkloadConfiguration &workload) {
  return tensorpack::activation_cache_resource_budget<
      EngineError, EngineErrorCode::resource_budget_overflow>(
      configuration::activation_cache_plan_bounds(model, workload, 7U),
      "native cache record count exceeds TensorPack width", wire::checked_add,
      wire::checked_multiply);
}

void validate_activation_cache(const InitializedEngine &engine,
                               const tensorpack::TensorPack &pack,
                               const ParameterGenerationIdentity &generation,
                               std::string_view batch_identity) {
  if (generation != engine.parameter_generation_identity()) {
    throw EngineError(EngineErrorCode::stale_or_missing_activation_cache,
                      "cache generation differs from authenticated parameters");
  }
  if (!configuration::is_valid_batch_identity(batch_identity)) {
    throw EngineError(
        EngineErrorCode::invalid_batch_identity,
        "cache batch identity is outside the bounded ASCII grammar");
  }
  const auto compute_type =
      engine.execution_configuration().data_types().compute;
  if (compute_type == configuration::NumericDataType::fp32) {
    validate_inventory<float>(engine, pack);
  } else if (compute_type == configuration::NumericDataType::bf16) {
    validate_inventory<dtypes::BFloat16>(engine, pack);
  } else {
    throw EngineError(
        EngineErrorCode::graph_operation_refused,
        "activation cache requires binary32 or bfloat16 compute storage");
  }
}

} // namespace kamerton::hip::engine
