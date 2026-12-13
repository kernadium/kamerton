#include "device_graph_request.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <utility>

namespace kamerton::hip::backend::detail {
using engine::EngineError;
using engine::EngineErrorCode;
using engine::GraphOutput;
using engine::InitializedEngine;
namespace {

[[nodiscard]] dtypes::TensorView<float>
parameter(const InitializedEngine &owner,
          configuration::GraphParameterRole role,
          std::optional<std::uint32_t> block = std::nullopt) {
  const auto entries = owner.parameter_registry().entries();
  const auto entry = std::ranges::find_if(entries, [&](const auto &value) {
    return value.descriptor().graph_role() == role &&
           value.descriptor().block_ordinal() == block;
  });
  if (entry == entries.end()) {
    throw EngineError(EngineErrorCode::parameter_inventory_mismatch,
                      "device forward parameter is absent");
  }
  return entry->tensor().view();
}

} // namespace

std::vector<backend::DeviceResidualBlockParameters>
device_blocks(const InitializedEngine &owner) {
  using Role = configuration::GraphParameterRole;
  std::vector<backend::DeviceResidualBlockParameters> blocks;
  for (std::int32_t index = 0;
       index < owner.model_configuration().block_count(); ++index) {
    const auto ordinal = static_cast<std::uint32_t>(index);
    blocks.push_back({
        .normalization_scale =
            parameter(owner, Role::block_normalization_scale, ordinal),
        .up_projection_weight =
            parameter(owner, Role::block_up_projection_weight, ordinal),
        .gate_projection_weight =
            parameter(owner, Role::block_gate_projection_weight, ordinal),
        .down_projection_weight =
            parameter(owner, Role::block_down_projection_weight, ordinal),
    });
  }
  return blocks;
}

backend::DeviceOutputProjectedResidualGraphForwardRequest
device_graph(const InitializedEngine &owner,
             const dtypes::TensorView<float> &input,
             std::span<const backend::DeviceResidualBlockParameters> blocks) {
  const auto &model = owner.model_configuration();
  using Role = configuration::GraphParameterRole;
  return {
      .graph =
          {
              .graph =
                  {
                      .input = input,
                      .input_projection_weight =
                          parameter(owner, Role::input_projection_weight),
                      .blocks = blocks,
                      .rms_epsilon = model.rms_epsilon(),
                  },
              .final_normalization_scale =
                  parameter(owner, Role::final_normalization_scale),
          },
      .output_projection_weight =
          parameter(owner, Role::output_projection_weight),
      .output_projection_bias =
          model.output_bias()
              ? std::optional(parameter(owner, Role::output_projection_bias))
              : std::nullopt,
  };
}

GraphOutput
publish_device_compute(dtypes::OwnedTensor<float> values,
                       const configuration::ExecutionConfiguration &execution) {
  if (execution.data_types().compute != configuration::NumericDataType::bf16) {
    return values;
  }
  std::vector<dtypes::BFloat16> codes;
  codes.reserve(values.values().size());
  for (const auto value : values.values()) {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    if ((bits & 0xFFFFU) != 0U) {
      throw std::logic_error(
          "device BF16 publication is not an exact widening");
    }
    codes.push_back(
        dtypes::BFloat16::from_bits(static_cast<std::uint16_t>(bits >> 16U)));
  }
  return dtypes::OwnedTensor<dtypes::BFloat16>(std::move(codes),
                                               values.shape());
}

} // namespace kamerton::hip::backend::detail
