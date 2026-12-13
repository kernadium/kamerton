#include "kamerton/optimizer/representation/optimizer_layout.hpp"

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>

#include "kamerton/optimizer/representation/neuron_reset_artifact.hpp"
#include "kamerton/tensorpack/serialization.hpp"

namespace kamerton::optimizer::representation {
namespace {

namespace wire = ::kamerton::tensorpack::serialization;

[[nodiscard]] std::uint64_t
block_base(const configuration::ModelConfiguration &model,
           const configuration::ParameterShapeDescriptor &descriptor) {
  const std::optional<std::uint32_t> block = descriptor.block_ordinal();
  if (!block.has_value()) {
    throw ArtifactError(ArtifactErrorCode::invalid_artifact,
                        "block parameter has no block ordinal");
  }
  const auto model_width = static_cast<std::uint64_t>(model.model_width());
  const auto group_width =
      model_width + static_cast<std::uint64_t>(model.intermediate_width());
  return model_width + (static_cast<std::uint64_t>(*block) * group_width);
}

[[nodiscard]] bool
is_q8_graph_role(configuration::GraphParameterRole graph_role) noexcept {
  using enum configuration::GraphParameterRole;
  switch (graph_role) {
  case input_projection_weight:
  case block_up_projection_weight:
  case block_gate_projection_weight:
  case block_down_projection_weight:
  case output_projection_weight:
    return true;
  case block_normalization_scale:
  case final_normalization_scale:
  case output_projection_bias:
    return false;
  }
  return false;
}

class StateBudgetAccumulator final {
public:
  void add_record(const tensorpack::TensorRecordBudgetSpec &spec) {
    tensorpack::accumulate_tensor_record_budget(
        totals_, spec, wire::checked_add, wire::checked_multiply);
    count_ = wire::checked_add(count_, spec.copies);
    if (count_ > std::numeric_limits<std::uint32_t>::max()) {
      throw ArtifactError(ArtifactErrorCode::extent_unrepresentable,
                          "optimizer-state record count exceeds uint32");
    }
  }

  void add_fp32_moment(const configuration::ParameterShapeDescriptor &parameter,
                       std::string_view suffix, std::uint64_t copies) {
    const auto name_bytes = wire::checked_add(
        parameter.name().canonical_name().size(), suffix.size());
    add_record({
        .rank = parameter.shape().rank(),
        .name_bytes = name_bytes,
        .element_count = parameter.shape().checked_element_count(),
        .element_bytes = sizeof(float),
        .copies = copies,
    });
  }

  void add_q8_moment(const configuration::ParameterShapeDescriptor &parameter,
                     std::string_view suffix, std::uint64_t copies) {
    const auto name_bytes = wire::checked_add(
        parameter.name().canonical_name().size(), suffix.size());
    const auto elements = parameter.shape().checked_element_count();
    add_record({
        .rank = parameter.shape().rank(),
        .name_bytes = wire::checked_add(
            name_bytes, std::string_view(".moment_code").size()),
        .element_count = elements,
        .element_bytes = sizeof(std::uint8_t),
        .copies = copies,
    });
    add_record({
        .rank = 1U,
        .name_bytes = wire::checked_add(
            name_bytes, std::string_view(".moment_scale").size()),
        .element_count = q8_block_count(elements),
        .element_bytes = sizeof(float),
        .copies = copies,
    });
  }

  [[nodiscard]] tensorpack::ResourceBudget finish() const {
    static_cast<void>(configuration::checked_native_extent(
        totals_.file_bytes, "optimizer-state resource budget",
        [](const std::string &message) {
          return ArtifactError(ArtifactErrorCode::extent_unrepresentable,
                               message);
        }));
    return {
        .maximum_file_bytes = totals_.file_bytes,
        .maximum_tensor_count = static_cast<std::uint32_t>(count_),
        .maximum_total_payload_bytes = totals_.payload_bytes,
    };
  }

private:
  tensorpack::ResourceBudgetTotals totals_{};
  std::uint64_t count_ = 0U;
};

} // namespace

CohortLayout
cohort_layout(const configuration::ModelConfiguration &model,
              const configuration::ParameterShapeDescriptor &descriptor) {
  using enum configuration::GraphParameterRole;
  const auto model_width = static_cast<std::uint64_t>(model.model_width());
  const auto intermediate_width =
      static_cast<std::uint64_t>(model.intermediate_width());
  const auto block_count = static_cast<std::uint64_t>(model.block_count());
  const auto final_base =
      model_width + (block_count * (model_width + intermediate_width));
  const auto output_base = final_base + model_width;
  switch (descriptor.graph_role()) {
  case input_projection_weight:
    return {
        .base = 0U,
        .divisor = static_cast<std::uint64_t>(model.input_width()),
        .kind = CohortIndexKind::row,
    };
  case block_normalization_scale:
    return {
        .base = block_base(model, descriptor),
        .divisor = 1U,
        .kind = CohortIndexKind::flat,
    };
  case block_up_projection_weight:
  case block_gate_projection_weight:
    return {
        .base = block_base(model, descriptor) + model_width,
        .divisor = model_width,
        .kind = CohortIndexKind::row,
    };
  case block_down_projection_weight:
    return {
        .base = block_base(model, descriptor) + model_width,
        .divisor = intermediate_width,
        .kind = CohortIndexKind::column,
    };
  case final_normalization_scale:
    return {
        .base = final_base,
        .divisor = 1U,
        .kind = CohortIndexKind::flat,
    };
  case output_projection_weight:
    return {
        .base = output_base,
        .divisor = model_width,
        .kind = CohortIndexKind::row,
    };
  case output_projection_bias:
    return {
        .base = output_base,
        .divisor = 1U,
        .kind = CohortIndexKind::flat,
    };
  }
  throw ArtifactError(ArtifactErrorCode::invalid_artifact,
                      "parameter role is outside GRAPH-001");
}

std::uint64_t
cohort_ordinal(const configuration::ModelConfiguration &model,
               const configuration::ParameterShapeDescriptor &descriptor,
               std::uint64_t flat_index) {
  return cohort_layout(model, descriptor).ordinal(flat_index);
}

bool q8_eligible(configuration::OptimizerVariant optimizer_variant,
                 const configuration::ParameterShapeDescriptor &descriptor) {
  return optimizer_variant ==
             configuration::OptimizerVariant::hybrid_blockwise_adamw8bit &&
         descriptor.kind() == configuration::ParameterKind::matrix_weight &&
         descriptor.shape().rank() == 2U &&
         is_q8_graph_role(descriptor.graph_role()) &&
         descriptor.shape().checked_element_count() >= 4096U;
}

std::uint64_t q8_block_count(std::uint64_t element_count) noexcept {
  return (element_count / q8_block_element_count) +
         static_cast<std::uint64_t>((element_count % q8_block_element_count) !=
                                    0U);
}

std::uint64_t q8_block_count(const configuration::TensorShape &shape) {
  return q8_block_count(shape.checked_element_count());
}

tensorpack::ResourceBudget optimizer_state_resource_budget(
    const configuration::ModelConfiguration &model,
    const configuration::OptimizerConfiguration &optimizer) {
  try {
    const auto plan = configuration::plan_parameter_shapes(model);
    const std::uint64_t records_per_parameter =
        optimizer.optimizer_variant() ==
                configuration::OptimizerVariant::hybrid_blockwise_adamw8bit
            ? 4U
            : 2U;
    if (plan.size() > (std::numeric_limits<std::uint32_t>::max() - 3U) /
                          records_per_parameter) {
      throw ArtifactError(ArtifactErrorCode::extent_unrepresentable,
                          "optimizer-state record count exceeds uint32");
    }
    StateBudgetAccumulator budget;
    configuration::visit_parameter_prototypes(
        model, [&](const configuration::ParameterShapeDescriptor &parameter,
                   std::uint64_t copies) {
          if (q8_eligible(optimizer.optimizer_variant(), parameter)) {
            budget.add_q8_moment(parameter, ".first_moment", copies);
            budget.add_q8_moment(parameter, ".second_moment", copies);
          } else {
            budget.add_fp32_moment(parameter, ".first_moment", copies);
            budget.add_fp32_moment(parameter, ".second_moment", copies);
          }
        });
    const auto cohorts = configuration::update_cohort_count(model);
    budget.add_record({
        .rank = 1U,
        .name_bytes =
            std::string_view("optimizer_state.first_beta_product").size(),
        .element_count = cohorts,
        .element_bytes = sizeof(float),
        .copies = 1U,
    });
    budget.add_record({
        .rank = 1U,
        .name_bytes =
            std::string_view("optimizer_state.second_beta_product").size(),
        .element_count = cohorts,
        .element_bytes = sizeof(float),
        .copies = 1U,
    });
    budget.add_record({
        .rank = 0U,
        .name_bytes = std::string_view("optimizer_state.update_count").size(),
        .element_count = 1U,
        .element_bytes = sizeof(std::uint64_t),
        .copies = 1U,
    });
    return budget.finish();
  } catch (const tensorpack::TensorPackFormatError &error) {
    throw ArtifactError(ArtifactErrorCode::extent_unrepresentable,
                        error.what());
  }
}

} // namespace kamerton::optimizer::representation
