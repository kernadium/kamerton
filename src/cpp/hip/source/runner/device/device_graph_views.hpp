#pragma once

#include "../forward_internal.hpp"

#ifdef KAMERTON_HAS_HIP_DEVICE
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace kamerton::hip::runner::detail {

/** Field-pointer table mapping GraphParameterRole entries onto either resident
 * device views or downloaded host gradients. */
template <typename Graph, typename Block, typename Value>
struct GraphRoleAccess final {
  std::vector<Block> Graph::*blocks;
  Value Block::*block_normalization_scale;
  Value Block::*block_up_projection_weight;
  Value Block::*block_gate_projection_weight;
  Value Block::*block_down_projection_weight;
  Value Graph::*input_projection_weight;
  Value Graph::*final_normalization_scale;
  Value Graph::*output_projection_weight;
  std::optional<Value> Graph::*output_projection_bias;
  const char *missing_block_message;
  const char *missing_parameter_message;
};

/** Select one registry parameter's member from a graph container by role and
 * block ordinal, preserving constness and exact diagnostic messages. */
template <typename Graph, typename Block, typename Value>
[[nodiscard]] auto &select_graph_role_member(
    Graph &graph, const configuration::ParameterShapeDescriptor &descriptor,
    const GraphRoleAccess<std::remove_const_t<Graph>, Block, Value> &access) {
  using Role = configuration::GraphParameterRole;
  const auto ordinal = descriptor.block_ordinal();
  if (ordinal.has_value()) {
    auto &blocks = graph.*access.blocks;
    if (*ordinal >= blocks.size()) {
      throw std::logic_error(access.missing_block_message);
    }
    auto &block = blocks[*ordinal];
    switch (descriptor.graph_role()) {
    case Role::block_normalization_scale:
      return block.*access.block_normalization_scale;
    case Role::block_up_projection_weight:
      return block.*access.block_up_projection_weight;
    case Role::block_gate_projection_weight:
      return block.*access.block_gate_projection_weight;
    case Role::block_down_projection_weight:
      return block.*access.block_down_projection_weight;
    default:
      throw std::logic_error("block ordinal on a non-block parameter");
    }
  }
  switch (descriptor.graph_role()) {
  case Role::input_projection_weight:
    return graph.*access.input_projection_weight;
  case Role::final_normalization_scale:
    return graph.*access.final_normalization_scale;
  case Role::output_projection_weight:
    return graph.*access.output_projection_weight;
  case Role::output_projection_bias:
    if (auto &bias = graph.*access.output_projection_bias; bias.has_value()) {
      return *bias;
    }
    break;
  default:
    break;
  }
  throw std::logic_error(access.missing_parameter_message);
}

/** The resident view of one registry parameter, selected by graph role and
 * block ordinal. */
template <typename Views>
[[nodiscard]] auto &
resident_view(Views &views,
              const configuration::ParameterShapeDescriptor &descriptor) {
  using RawViews = std::remove_const_t<Views>;
  using Block = decltype(views.blocks)::value_type;
  using Value = std::remove_cvref_t<decltype(views.input_projection_weight)>;
  return select_graph_role_member(
      views, descriptor,
      GraphRoleAccess<RawViews, Block, Value>{
          .blocks = &RawViews::blocks,
          .block_normalization_scale = &Block::normalization_scale,
          .block_up_projection_weight = &Block::up_projection_weight,
          .block_gate_projection_weight = &Block::gate_projection_weight,
          .block_down_projection_weight = &Block::down_projection_weight,
          .input_projection_weight = &RawViews::input_projection_weight,
          .final_normalization_scale = &RawViews::final_normalization_scale,
          .output_projection_weight = &RawViews::output_projection_weight,
          .output_projection_bias = &RawViews::output_projection_bias,
          .missing_block_message = "device graph omitted a resident block",
          .missing_parameter_message =
              "device graph omitted a resident parameter",
      });
}

} // namespace kamerton::hip::runner::detail
#endif
