#include "kamerton/optimizer/representation/neuron_reset_artifact.hpp"
#include "kamerton/optimizer/representation/optimizer_layout.hpp"
#include "optimizer_internal.hpp"
#include "persistence/persistence_internal.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "kamerton/cryptography/sha256.hpp"

namespace kamerton::hip::optimizer::detail {
namespace {

namespace shared_repr = ::kamerton::optimizer::representation;

[[nodiscard]] std::size_t checked_size(std::uint64_t value,
                                       std::string_view role) {
  return configuration::checked_native_extent(
      value, role, [](const std::string &message) {
        return OptimizerError(OptimizerErrorCode::extent_unrepresentable,
                              message);
      });
}

} // namespace

std::size_t native_extent(std::uint64_t extent) {
  return checked_size(extent, "optimizer extent");
}

std::size_t
cohort_count(const configuration::ModelConfiguration &model_configuration) {
  return checked_size(configuration::update_cohort_count(model_configuration),
                      "optimizer cohort count");
}

device_port::CohortLayout
cohort_layout(const configuration::ModelConfiguration &model,
              const configuration::ParameterShapeDescriptor &descriptor) {
  try {
    return shared_repr::cohort_layout(model, descriptor);
  } catch (const shared_repr::ArtifactError &error) {
    throw OptimizerError(OptimizerErrorCode::inventory_mismatch, error.what());
  }
}

std::size_t
cohort_ordinal(const configuration::ModelConfiguration &model,
               const configuration::ParameterShapeDescriptor &descriptor,
               std::uint64_t flat_index) {
  return checked_size(cohort_layout(model, descriptor).ordinal(flat_index),
                      "optimizer cohort");
}

tensorpack::ResourceBudget
state_resource_budget(const configuration::ModelConfiguration &model,
                      const configuration::OptimizerConfiguration &optimizer) {
  try {
    return shared_repr::optimizer_state_resource_budget(model, optimizer);
  } catch (const shared_repr::ArtifactError &error) {
    throw OptimizerError(OptimizerErrorCode::extent_unrepresentable,
                         error.what());
  }
}

std::vector<std::uint8_t>
frozen_cohort_mask(std::size_t cohorts,
                   const OptimizerFreezeSelection &selection) {
  std::vector<std::uint8_t> frozen(cohorts, 0U);
  for (const std::uint64_t ordinal : selection.update_cohort_ordinals()) {
    if (ordinal >= cohorts) {
      throw OptimizerError(OptimizerErrorCode::invalid_freeze_selection,
                           "freeze cohort is outside OPT-AGE-001");
    }
    frozen[static_cast<std::size_t>(ordinal)] = 1U;
  }
  return frozen;
}

void require_incrementable_update_count(std::uint64_t update_count) {
  if (update_count == std::numeric_limits<std::uint64_t>::max()) {
    throw OptimizerError(OptimizerErrorCode::update_count_overflow,
                         "optimizer update_count would wrap");
  }
}

std::string block_prefix(std::uint32_t block_number) {
  return configuration::format_graph_block_prefix(block_number, [] {
    return OptimizerError(OptimizerErrorCode::invalid_reset_request,
                          "block number cannot be rendered");
  });
}

bool lowercase_sha256(std::string_view value) noexcept {
  return cryptography::is_lowercase_sha256(value);
}

std::string slice_sha256(std::string_view parameter_name,
                         std::span<const float> values) {
  return ::kamerton::optimizer::representation::slice_sha256(parameter_name,
                                                             values);
}

engine::ParameterRegistry
build_parameter_registry(const engine::ParameterRegistry &source,
                         std::vector<std::vector<float>> values) {
  if (values.size() != source.entries().size()) {
    throw OptimizerError(OptimizerErrorCode::inventory_mismatch,
                         "parameter candidate count changed");
  }
  std::vector<engine::ParameterRegistryEntry> entries;
  entries.reserve(values.size());
  for (std::size_t index = 0U; index < values.size(); ++index) {
    entries.push_back(engine::detail::ParameterRegistryBuilder::entry(
        source.entries()[index].descriptor(), std::move(values[index])));
  }
  return engine::detail::ParameterRegistryBuilder::registry(std::move(entries));
}

} // namespace kamerton::hip::optimizer::detail
