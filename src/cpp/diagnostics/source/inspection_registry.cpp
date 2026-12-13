#include "diagnostics_internal.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <utility>

namespace kamerton::diagnostics::detail {
namespace {

using Kind = DiagnosticNumericKind;
using Level = DiagnosticLevel;
using Provenance = DiagnosticProvenanceClass;

struct FieldDeclaration final {
  std::string_view suffix;
  std::size_t component_count = 1U;
  Provenance provenance = Provenance::engine_snapshot;
  Kind numeric_kind = Kind::finite_number;
};

[[nodiscard]] std::uint64_t checked_add(std::uint64_t left,
                                        std::uint64_t right) {
  return configuration::checked_add_u64(left, right, [] {
    return DiagnosticError(DiagnosticErrorCode::subject_roster_overflow,
                           "diagnostic subject roster overflowed");
  });
}

[[nodiscard]] std::uint64_t
weight_block_count(const configuration::ParameterShapeDescriptor &descriptor) {
  if (descriptor.kind() != configuration::ParameterKind::matrix_weight) {
    return 1U;
  }
  return checked_add(descriptor.shape().checked_element_count(),
                     weight_block_element_count - 1U) /
         weight_block_element_count;
}

constexpr auto component_names = std::to_array<std::string_view>({
    "activation_mean",
    "activation_std",
    "activation_min",
    "activation_max",
    "gradient_mean",
    "gradient_std",
    "gradient_norm",
    "zero_fraction",
    "near_zero_fraction",
    "contribution_score",
    "error_correlation_score",
    "gate_open_rate",
    "mean_sigmoid_gate",
    "weight_abs_mean",
    "gradient_abs_mean",
    "weight_abs_max",
    "gradient_abs_max",
    "update_abs_mean",
    "update_to_weight_ratio",
    "adamw_m_norm",
    "adamw_v_norm",
    "normalized_mean_round_trip_error",
    "activation_norm",
    "gradient_norm",
    "weight_norm",
    "update_norm",
    "dead_neuron_count",
    "high_error_neuron_count",
    "saturation_count",
});

constexpr auto neuron_fields = std::to_array<FieldDeclaration>({
    {.suffix = "per_neuron.activation_statistics", .component_count = 4U},
    {.suffix = "per_neuron.gradient_statistics", .component_count = 3U},
    {.suffix = "per_neuron.zero_fraction"},
    {.suffix = "per_neuron.near_zero_fraction"},
    {.suffix = "per_neuron.contribution_score"},
    {.suffix = "per_neuron.error_correlation_score"},
    {.suffix = "per_neuron.gate_open_rate", .component_count = 2U},
});

constexpr auto weight_fields = std::to_array<FieldDeclaration>({
    {.suffix = "per_weight_block.absolute_mean", .component_count = 2U},
    {.suffix = "per_weight_block.absolute_max", .component_count = 2U},
    {
        .suffix = "per_weight_block.update_to_weight_ratio",
        .component_count = 2U,
        .provenance = Provenance::engine_and_optimizer_snapshots,
    },
    {
        .suffix = "per_weight_block.moment_norms",
        .component_count = 2U,
        .provenance = Provenance::optimizer_snapshot,
    },
    {
        .suffix = "per_weight_block.quantization_error",
        .provenance = Provenance::engine_and_optimizer_snapshots,
    },
});

constexpr auto layer_fields = std::to_array<FieldDeclaration>({
    {.suffix = "per_layer.activation_norm"},
    {.suffix = "per_layer.gradient_norm"},
    {.suffix = "per_layer.weight_norm"},
    {
        .suffix = "per_layer.update_norm",
        .provenance = Provenance::engine_and_optimizer_snapshots,
    },
    {
        .suffix = "per_layer.dead_neuron_count",
        .numeric_kind = Kind::unsigned_count,
    },
    {
        .suffix = "per_layer.high_error_neuron_count",
        .numeric_kind = Kind::unsigned_count,
    },
    {
        .suffix = "per_layer.saturation_count",
        .numeric_kind = Kind::unsigned_count,
    },
});

constexpr std::array<std::pair<Level, std::span<const FieldDeclaration>>, 3U>
    field_groups{
        {
            {Level::per_neuron, neuron_fields},
            {Level::per_weight_block, weight_fields},
            {Level::per_layer, layer_fields},
        },
};

constexpr std::size_t field_count =
    neuron_fields.size() + weight_fields.size() + layer_fields.size();
constexpr std::size_t identifier_count = field_count * 2U;

consteval std::size_t total_component_count() noexcept {
  std::size_t total = 0U;
  for (const auto &group : field_groups) {
    for (const FieldDeclaration &declaration : group.second) {
      total += declaration.component_count;
    }
  }
  return total;
}

static_assert(field_count == 19U &&
              total_component_count() == component_names.size());

} // namespace

std::span<const DiagnosticFieldDefinition> DiagnosticsAccess::fields() {
  static const std::array<std::string, identifier_count> identifiers = [] {
    std::array<std::string, identifier_count> built{};
    std::size_t slot = 0U;
    for (const auto &group : field_groups) {
      for (const FieldDeclaration &declaration : group.second) {
        built.at(slot) =
            std::string("diagnostics.raw.v1.").append(declaration.suffix);
        built.at(slot + 1U) =
            std::string("diagnostics.formula.v1.").append(declaration.suffix);
        slot += 2U;
      }
    }
    return built;
  }();
  static const std::vector<DiagnosticComponentDefinition> components = [] {
    std::vector<DiagnosticComponentDefinition> built;
    built.reserve(component_names.size());
    std::size_t index = 0U;
    for (const auto &group : field_groups) {
      for (const FieldDeclaration &declaration : group.second) {
        for (std::size_t member = 0U; member < declaration.component_count;
             ++member) {
          built.push_back(DiagnosticsAccess::component(
              component_names.at(index), declaration.numeric_kind));
          ++index;
        }
      }
    }
    return built;
  }();
  static const std::vector<DiagnosticFieldDefinition> registry = [] {
    std::vector<DiagnosticFieldDefinition> value;
    value.reserve(field_count);
    std::size_t field_index = 0U;
    std::size_t component_offset = 0U;
    const std::span<const DiagnosticComponentDefinition> component_span(
        components);
    for (const auto &[level, declarations] : field_groups) {
      for (const FieldDeclaration &declaration : declarations) {
        const std::size_t identifier_slot = field_index * 2U;
        value.push_back(DiagnosticsAccess::field(
            identifiers.at(identifier_slot), level,
            identifiers.at(identifier_slot + 1U), declaration.provenance,
            component_span.subspan(component_offset,
                                   declaration.component_count)));
        ++field_index;
        component_offset += declaration.component_count;
      }
    }
    return value;
  }();
  return registry;
}

namespace {

[[nodiscard]] std::uint64_t
subject_count(std::uint64_t blocks, std::uint64_t intermediate,
              const configuration::ParameterShapePlan &parameter_plan) {
  if (intermediate != 0U &&
      blocks > std::numeric_limits<std::uint64_t>::max() / intermediate) {
    throw DiagnosticError(DiagnosticErrorCode::subject_roster_overflow,
                          "diagnostic subject roster overflowed");
  }
  std::uint64_t count = checked_add(blocks * intermediate, blocks + 1U);
  for (const auto descriptor : parameter_plan) {
    count = checked_add(count, weight_block_count(descriptor));
  }
  return count;
}

} // namespace

// Roster order is outer block count then inner member count.
std::vector<DiagnosticSubjectId>
subjects(const configuration::ModelConfiguration &model,
         const configuration::ParameterShapePlan &parameter_plan) {
  const auto blocks = static_cast<std::uint64_t>(model.block_count());
  const auto intermediate =
      static_cast<std::uint64_t>(model.intermediate_width());
  const std::uint64_t count =
      subject_count(blocks, intermediate, parameter_plan);
  static_assert(maximum_subject_count <=
                std::numeric_limits<std::size_t>::max());
  if (count > maximum_subject_count) {
    throw DiagnosticError(DiagnosticErrorCode::subject_roster_overflow,
                          "diagnostic subject roster exceeds its bound");
  }
  std::vector<DiagnosticSubjectId> result;
  result.reserve(static_cast<std::size_t>(count));
  for (std::uint64_t block = 0U; block < blocks; ++block) {
    for (std::uint64_t member = 0U; member < intermediate; ++member) {
      result.push_back(
          DiagnosticsAccess::subject(Level::per_neuron, block, member));
    }
  }
  for (std::uint64_t parameter = 0U; parameter < parameter_plan.size();
       ++parameter) {
    const auto descriptor = parameter_plan.at(parameter);
    for (std::uint64_t block = 0U; block < weight_block_count(descriptor);
         ++block) {
      result.push_back(DiagnosticsAccess::subject(Level::per_weight_block,
                                                  parameter, block));
    }
  }
  for (std::uint64_t layer = 0U; layer <= blocks; ++layer) {
    result.push_back(
        DiagnosticsAccess::subject(Level::per_layer, layer, std::nullopt));
  }
  return result;
}

std::pair<std::size_t, std::size_t>
weight_block_range(const configuration::ParameterShapeDescriptor &descriptor,
                   std::uint64_t block_ordinal) {
  const std::uint64_t extent = descriptor.shape().checked_element_count();
  const std::uint64_t block_count = weight_block_count(descriptor);
  if (block_ordinal >= block_count ||
      extent > std::numeric_limits<std::size_t>::max()) {
    throw DiagnosticError(DiagnosticErrorCode::parameter_extent_mismatch,
                          "diagnostic weight block is outside its parameter");
  }
  if (descriptor.kind() != configuration::ParameterKind::matrix_weight) {
    return {0U, static_cast<std::size_t>(extent)};
  }
  const std::uint64_t start = block_ordinal * weight_block_element_count;
  const std::uint64_t count =
      std::min(extent - start, weight_block_element_count);
  return {static_cast<std::size_t>(start), static_cast<std::size_t>(count)};
}

} // namespace kamerton::diagnostics::detail
