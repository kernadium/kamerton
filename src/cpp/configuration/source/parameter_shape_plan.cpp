#include "kamerton/configuration/parameter_shape_plan.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "kamerton/cryptography/sha256.hpp"

namespace kamerton::configuration {
namespace {

// Derived from GRAPH-001's exact per-block order: normalization scale, up
// projection, gate projection, then down projection.
constexpr std::uint64_t descriptors_per_block = 4U;

[[nodiscard]] std::uint64_t checked_add(std::uint64_t left,
                                        std::uint64_t right) {
  return checked_add_u64(left, right, [] {
    return ConfigurationError(
        "parameter shape plan count overflows unsigned 64-bit arithmetic");
  });
}

[[nodiscard]] std::uint64_t checked_multiply(std::uint64_t left,
                                             std::uint64_t right) {
  return checked_multiply_u64(left, right, [] {
    return ConfigurationError(
        "parameter shape plan count overflows unsigned 64-bit arithmetic");
  });
}

[[nodiscard]] bool is_block_role(GraphParameterRole role) {
  return role == GraphParameterRole::block_normalization_scale ||
         role == GraphParameterRole::block_up_projection_weight ||
         role == GraphParameterRole::block_gate_projection_weight ||
         role == GraphParameterRole::block_down_projection_weight;
}

[[nodiscard]] std::string block_prefix(std::uint32_t block_ordinal) {
  return format_graph_block_prefix(block_ordinal, [] {
    return ConfigurationError(
        "block ordinal is outside the eight-digit GRAPH-001 range");
  });
}

[[nodiscard]] bool is_exact_block_name(std::string_view name) {
  constexpr std::string_view prefix = "blocks.";
  constexpr std::size_t digit_count = 8U;
  if (!name.starts_with(prefix) || name.size() <= prefix.size() + digit_count ||
      name[prefix.size() + digit_count] != '.') {
    return false;
  }
  for (std::size_t digit_index = prefix.size();
       digit_index < prefix.size() + digit_count; ++digit_index) {
    if (name[digit_index] < '0' || name[digit_index] > '9') {
      return false;
    }
  }
  const std::string_view suffix = name.substr(prefix.size() + digit_count + 1U);
  return suffix == "normalization_scale" || suffix == "up_projection.weight" ||
         suffix == "gate_projection.weight" ||
         suffix == "down_projection.weight";
}

[[nodiscard]] std::string
expected_name(GraphParameterRole role,
              const std::optional<std::uint32_t> &block_ordinal) {
  if (is_block_role(role)) {
    if (!block_ordinal.has_value()) {
      throw ConfigurationError(
          "block parameter descriptor must carry a block ordinal");
    }
    const std::string prefix = block_prefix(*block_ordinal);
    switch (role) {
    case GraphParameterRole::block_normalization_scale:
      return prefix + "normalization_scale";
    case GraphParameterRole::block_up_projection_weight:
      return prefix + "up_projection.weight";
    case GraphParameterRole::block_gate_projection_weight:
      return prefix + "gate_projection.weight";
    case GraphParameterRole::block_down_projection_weight:
      return prefix + "down_projection.weight";
    default:
      break;
    }
  }
  if (block_ordinal.has_value()) {
    throw ConfigurationError(
        "fixed parameter descriptor must not carry a block ordinal");
  }
  switch (role) {
  case GraphParameterRole::input_projection_weight:
    return "input_projection.weight";
  case GraphParameterRole::final_normalization_scale:
    return "final_normalization.normalization_scale";
  case GraphParameterRole::output_projection_weight:
    return "output_projection.weight";
  case GraphParameterRole::output_projection_bias:
    return "output_projection.bias";
  case GraphParameterRole::block_normalization_scale:
  case GraphParameterRole::block_up_projection_weight:
  case GraphParameterRole::block_gate_projection_weight:
  case GraphParameterRole::block_down_projection_weight:
    break;
  }
  throw ConfigurationError(
      "graph role is outside the closed GRAPH-001 parameter-role registry");
}

[[nodiscard]] ParameterKind expected_kind(GraphParameterRole role) {
  switch (role) {
  case GraphParameterRole::input_projection_weight:
  case GraphParameterRole::block_up_projection_weight:
  case GraphParameterRole::block_gate_projection_weight:
  case GraphParameterRole::block_down_projection_weight:
  case GraphParameterRole::output_projection_weight:
    return ParameterKind::matrix_weight;
  case GraphParameterRole::block_normalization_scale:
  case GraphParameterRole::final_normalization_scale:
    return ParameterKind::normalization_scale;
  case GraphParameterRole::output_projection_bias:
    return ParameterKind::bias;
  }
  throw ConfigurationError(
      "graph role is outside the closed GRAPH-001 parameter-role registry");
}

[[nodiscard]] std::uint8_t expected_rank(GraphParameterRole role) {
  return expected_kind(role) == ParameterKind::matrix_weight ? 2U : 1U;
}

[[nodiscard]] TensorShape one_dimension(std::uint64_t extent) {
  return TensorShape(std::array<std::uint64_t, 1U>{extent});
}

[[nodiscard]] TensorShape two_dimensions(std::uint64_t rows,
                                         std::uint64_t columns) {
  return TensorShape(std::array<std::uint64_t, 2U>{rows, columns});
}

[[nodiscard]] ParameterShapeDescriptor
descriptor(std::string name, TensorShape shape, ParameterKind kind,
           GraphParameterRole role,
           std::optional<std::uint32_t> block_ordinal) {
  return ParameterShapeDescriptor(ParameterName(std::move(name)), shape, kind,
                                  role, block_ordinal);
}

} // namespace

namespace detail {

[[noreturn]] void throw_u64_overflow(std::string_view overflow_message) {
  throw std::overflow_error(std::string(overflow_message));
}

} // namespace detail

std::string_view identifier(ParameterKind value) {
  switch (value) {
  case ParameterKind::matrix_weight:
    return "matrix_weight";
  case ParameterKind::normalization_scale:
    return "normalization_scale";
  case ParameterKind::bias:
    return "bias";
  }
  throw ConfigurationError(
      "parameter kind is outside the closed GRAPH-001 registry");
}

std::string_view identifier(GraphParameterRole value) {
  switch (value) {
  case GraphParameterRole::input_projection_weight:
    return "input_projection_weight";
  case GraphParameterRole::block_normalization_scale:
    return "block_normalization_scale";
  case GraphParameterRole::block_up_projection_weight:
    return "block_up_projection_weight";
  case GraphParameterRole::block_gate_projection_weight:
    return "block_gate_projection_weight";
  case GraphParameterRole::block_down_projection_weight:
    return "block_down_projection_weight";
  case GraphParameterRole::final_normalization_scale:
    return "final_normalization_scale";
  case GraphParameterRole::output_projection_weight:
    return "output_projection_weight";
  case GraphParameterRole::output_projection_bias:
    return "output_projection_bias";
  }
  throw ConfigurationError(
      "graph role is outside the closed GRAPH-001 parameter-role registry");
}

ParameterName::ParameterName(std::string canonical_name)
    : canonical_name_(std::move(canonical_name)) {
  const bool fixed_name =
      canonical_name_ == "input_projection.weight" ||
      canonical_name_ == "final_normalization.normalization_scale" ||
      canonical_name_ == "output_projection.weight" ||
      canonical_name_ == "output_projection.bias";
  if (!fixed_name && !is_exact_block_name(canonical_name_)) {
    throw ConfigurationError(
        "parameter name is outside the GRAPH-001 name grammar");
  }
}

ParameterShapeDescriptor::ParameterShapeDescriptor(
    ParameterName name, TensorShape shape, ParameterKind kind,
    GraphParameterRole graph_role, std::optional<std::uint32_t> block_ordinal)
    : name_(std::move(name)), shape_(shape), kind_(kind),
      graph_role_(graph_role), block_ordinal_(block_ordinal) {
  static_cast<void>(identifier(kind_));
  static_cast<void>(identifier(graph_role_));
  if (kind_ != expected_kind(graph_role_) ||
      shape_.rank() != expected_rank(graph_role_) ||
      name_.canonical_name() != expected_name(graph_role_, block_ordinal_)) {
    throw ConfigurationError(
        "descriptor name, shape rank, kind, graph role, and block ordinal "
        "are inconsistent");
  }
}

ParameterShapePlan::size_type ParameterShapePlan::size() const {
  const std::uint64_t blocks =
      static_cast<std::uint64_t>(model_configuration_.block_count());
  std::uint64_t count = checked_multiply(descriptors_per_block, blocks);
  count = checked_add(count, 3U);
  return checked_add(count, model_configuration_.output_bias() ? 1U : 0U);
}

ParameterShapeDescriptor
ParameterShapePlan::at(ParameterShapePlan::size_type logical_index) const {
  const std::uint64_t plan_size = size();
  if (logical_index >= plan_size) {
    throw ConfigurationError(
        "parameter plan index is outside the complete GRAPH-001 inventory");
  }
  const std::uint64_t model_width =
      static_cast<std::uint64_t>(model_configuration_.model_width());
  if (logical_index == 0U) {
    return descriptor(
        "input_projection.weight",
        two_dimensions(model_width, static_cast<std::uint64_t>(
                                        model_configuration_.input_width())),
        ParameterKind::matrix_weight,
        GraphParameterRole::input_projection_weight, std::nullopt);
  }

  const std::uint64_t block_region_end = checked_add(
      1U, checked_multiply(
              descriptors_per_block,
              static_cast<std::uint64_t>(model_configuration_.block_count())));
  if (logical_index < block_region_end) {
    const std::uint64_t block_offset = logical_index - 1U;
    return block_descriptor(
        static_cast<std::uint32_t>(block_offset / descriptors_per_block),
        static_cast<BlockDescriptorPosition>(block_offset %
                                             descriptors_per_block));
  }
  if (logical_index == block_region_end) {
    return descriptor(
        "final_normalization.normalization_scale", one_dimension(model_width),
        ParameterKind::normalization_scale,
        GraphParameterRole::final_normalization_scale, std::nullopt);
  }
  if (logical_index == block_region_end + 1U) {
    return descriptor("output_projection.weight",
                      two_dimensions(static_cast<std::uint64_t>(
                                         model_configuration_.output_width()),
                                     model_width),
                      ParameterKind::matrix_weight,
                      GraphParameterRole::output_projection_weight,
                      std::nullopt);
  }
  return descriptor("output_projection.bias",
                    one_dimension(static_cast<std::uint64_t>(
                        model_configuration_.output_width())),
                    ParameterKind::bias,
                    GraphParameterRole::output_projection_bias, std::nullopt);
}

ParameterShapeDescriptor
ParameterShapePlan::block_descriptor(std::uint32_t block_ordinal,
                                     BlockDescriptorPosition position) const {
  const std::uint64_t model_width =
      static_cast<std::uint64_t>(model_configuration_.model_width());
  const std::uint64_t intermediate_width =
      static_cast<std::uint64_t>(model_configuration_.intermediate_width());
  const std::string prefix = block_prefix(block_ordinal);
  switch (position) {
  case BlockDescriptorPosition::normalization_scale:
    return descriptor(
        prefix + "normalization_scale", one_dimension(model_width),
        ParameterKind::normalization_scale,
        GraphParameterRole::block_normalization_scale, block_ordinal);
  case BlockDescriptorPosition::up_projection_weight:
    return descriptor(prefix + "up_projection.weight",
                      two_dimensions(intermediate_width, model_width),
                      ParameterKind::matrix_weight,
                      GraphParameterRole::block_up_projection_weight,
                      block_ordinal);
  case BlockDescriptorPosition::gate_projection_weight:
    return descriptor(prefix + "gate_projection.weight",
                      two_dimensions(intermediate_width, model_width),
                      ParameterKind::matrix_weight,
                      GraphParameterRole::block_gate_projection_weight,
                      block_ordinal);
  case BlockDescriptorPosition::down_projection_weight:
    return descriptor(prefix + "down_projection.weight",
                      two_dimensions(model_width, intermediate_width),
                      ParameterKind::matrix_weight,
                      GraphParameterRole::block_down_projection_weight,
                      block_ordinal);
  }
  throw ConfigurationError(
      "block descriptor position is outside GRAPH-001 order");
}

ParameterShapePlan::ConstIterator::value_type
ParameterShapePlan::ConstIterator::operator*() const {
  if (plan_ == nullptr) {
    throw ConfigurationError(
        "cannot dereference an unbound parameter plan iterator");
  }
  return plan_->at(logical_index_);
}

ParameterShapePlan::ConstIterator &
ParameterShapePlan::ConstIterator::operator++() {
  if (plan_ == nullptr) {
    throw ConfigurationError(
        "cannot advance an unbound parameter plan iterator");
  }
  if (logical_index_ >= plan_->size()) {
    throw ConfigurationError("cannot advance the parameter plan end iterator");
  }
  ++logical_index_;
  return *this;
}

ParameterShapePlan::ConstIterator
ParameterShapePlan::ConstIterator::operator++(int) {
  ConstIterator previous = *this;
  ++(*this);
  return previous;
}

ParameterShapePlan
plan_parameter_shapes(const ModelConfiguration &model_configuration) {
  ParameterShapePlan plan(model_configuration);
  static_cast<void>(plan.size());
  return plan;
}

bool is_lowercase_sha256_identity(std::string_view value) noexcept {
  return cryptography::is_lowercase_sha256(value);
}

bool is_valid_batch_identity(std::string_view identity) noexcept {
  const auto ascii_alphanumeric = [](char character) noexcept {
    return (character >= 'a' && character <= 'z') ||
           (character >= 'A' && character <= 'Z') ||
           (character >= '0' && character <= '9');
  };
  if (identity.empty() || identity.size() > 128U ||
      !ascii_alphanumeric(identity.front())) {
    return false;
  }
  return std::ranges::all_of(identity.substr(1U), [&](char character) noexcept {
    return ascii_alphanumeric(character) || character == '.' ||
           character == '_' || character == ':' || character == '-';
  });
}

} // namespace kamerton::configuration
