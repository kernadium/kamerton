#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "../../../../test/doctest/error_support.hpp"
#include "../../../source/engine/engine_internal.hpp"
#include "../../../source/optimizer/device/device_step.hpp"
#include "../../../source/optimizer/optimizer_internal.hpp"
#include "../../engine/engine_test_support.hpp"
#include "../../optimizer/optimizer_state_test_support.hpp"
#include "../../optimizer/wide_optimizer_fixture_support.hpp"
#include "doctest/doctest.h"
#include "hip_optimizer_test_support.hpp"
#include "kamerton/cryptography/sha256.hpp"
#include "kamerton/hip/engine/engine.hpp"
#include "kamerton/hip/optimizer/persistence.hpp"

namespace kamerton::hip::backend::optimizer_route_test_support {

namespace configuration = kamerton::configuration;

namespace dtypes = kamerton::dtypes;

namespace engine = kamerton::hip::engine;

namespace optimizer = kamerton::hip::optimizer;

namespace port = optimizer::device_port;

namespace support = engine::test_support;

namespace device_support = optimizer_test_support;

namespace state_support = optimizer::optimizer_state_test_support;

[[nodiscard]] inline optimizer::DeviceParameterGradientViews
uploaded_views(const engine::ParameterRegistry &parameters,
               const engine::GradientRegistry &gradients) {
  optimizer::DeviceParameterGradientViews views;
  for (std::size_t index = 0U; index < parameters.entries().size(); ++index) {
    views.parameters.push_back(
        device_support::upload(parameters.entries()[index].tensor().values()));
    views.gradients.push_back(
        device_support::upload(gradients.entries()[index].tensor().values()));
  }
  return views;
}

/** Admits one host state, applies once on the device and publishes. */
[[nodiscard]] inline optimizer::OptimizerStepCandidate
device_step(const configuration::AdmittedConfiguration &configuration,
            const optimizer::OptimizerStepContentIdentities &content,
            const engine::ParameterRegistry &parameters,
            const engine::GradientRegistry &gradients,
            const optimizer::OptimizerState &state,
            const optimizer::OptimizerFreezeSelection &selection) {
  auto &device = device_support::optimizer_port();
  const auto resident = optimizer::admit_state_on_device(
      configuration, parameters, state, device);
  const auto frozen = optimizer::admit_freeze_selection_on_device(
      configuration.model_configuration(), selection, device);
  const auto candidate = optimizer::apply_step_on_device(
      configuration, uploaded_views(parameters, gradients), resident, frozen,
      device);
  return optimizer::publish_device_step(configuration, content, parameters,
                                        state, selection, candidate, device);
}

[[nodiscard]] inline std::string
code_digest(std::span<const std::uint8_t> codes) {
  return kamerton::cryptography::sha256_hex(std::as_bytes(codes));
}

/** The first binary32 first- and second-moment words of one parameter. */
[[nodiscard]] inline std::array<std::uint32_t, 2U>
first_moment_words(const optimizer::OptimizerState &state,
                   std::string_view name) {
  const auto &moments = state_support::parameter_state(state, name);
  return {std::bit_cast<std::uint32_t>(
              std::get<dtypes::OwnedTensor<float>>(moments.first_moment())
                  .values()
                  .front()),
          std::bit_cast<std::uint32_t>(
              std::get<dtypes::OwnedTensor<float>>(moments.second_moment())
                  .values()
                  .front())};
}

[[nodiscard]] inline float
parameter_word(const engine::ParameterRegistry &registry,
               std::string_view name) {
  const auto *entry = registry.find(name);
  REQUIRE(entry != nullptr);
  return entry->tensor().values().front();
}

/** Every parameter word of two registries in registry order. */
[[nodiscard]] inline std::vector<std::uint32_t>
registry_words(const engine::ParameterRegistry &registry) {
  std::vector<std::uint32_t> result;
  for (const auto &entry : registry.entries()) {
    const auto entry_words = device_support::words(entry.tensor().values());
    result.insert(result.end(), entry_words.begin(), entry_words.end());
  }
  return result;
}

inline void require_same_candidate(
    const configuration::AdmittedConfiguration &configuration,
    const optimizer::OptimizerStepCandidate &actual,
    const optimizer::OptimizerStepCandidate &expected) {
  const auto &actual_registry = actual.parameter_registry();
  const auto &expected_registry = expected.parameter_registry();
  CHECK(registry_words(actual_registry) == registry_words(expected_registry));
  CHECK(actual_registry.generation_identity() ==
        expected_registry.generation_identity());
  CHECK(actual_registry.fingerprint_sha256() ==
        expected_registry.fingerprint_sha256());
  CHECK(optimizer::dump_state_tensorpack(configuration, actual_registry,
                                         actual.optimizer_state()) ==
        optimizer::dump_state_tensorpack(configuration, expected_registry,
                                         expected.optimizer_state()));
}

using state_support::CanonicalCandidateDigest;
using state_support::wide_canonical_digests;
using state_support::wide_fixture;

inline void require_canonical_candidate(
    const configuration::AdmittedConfiguration &configuration,
    const optimizer::OptimizerStepCandidate &actual,
    const CanonicalCandidateDigest &expected) {
  CHECK(actual.parameter_registry().fingerprint_sha256() ==
        expected.parameter_fp);
  CHECK(kamerton::cryptography::sha256_hex(optimizer::dump_state_tensorpack(
            configuration, actual.parameter_registry(),
            actual.optimizer_state())) == expected.state_tp);
  CHECK(actual.parameter_registry().generation_identity().value() ==
        expected.generation);
}

/** Deterministic nonzero gradients bound to the owner's parameter generation.
 */
[[nodiscard]] inline engine::GradientRegistry
graph_gradients(const engine::InitializedEngine &owner) {
  return state_support::deterministic_gradients(owner.parameter_registry());
}

/** The same gradient values bound to another parameter generation. */
[[nodiscard]] inline engine::GradientRegistry
rebound(const engine::GradientRegistry &gradients,
        const engine::ParameterRegistry &parameters) {
  std::vector<engine::GradientRegistryEntry> entries;
  for (const auto &entry : gradients.entries()) {
    entries.push_back(engine::detail::GradientRegistryBuilder::entry(
        entry.canonical_name(),
        dtypes::OwnedTensor<float>(
            std::vector<float>(entry.tensor().values().begin(),
                               entry.tensor().values().end()),
            entry.tensor().shape())));
  }
  return engine::detail::GradientRegistryBuilder::build(parameters,
                                                        std::move(entries));
}

/** The host state after two applies with one intermediate cohort reset to its
 * fresh age: both products exactly one and its up row, gate row and down
 * column moments positive zero (OPT-AGE-001 neuron_reset_transaction age
 * effect), while update_count stays two. */
[[nodiscard]] inline std::uint64_t
block_zero_intermediate_cohort(const configuration::ModelConfiguration &model,
                               std::uint32_t intermediate_index) {
  // OPT-AGE-001: D input cohorts, then block 0's D normalization cohorts.
  const auto model_width = static_cast<std::uint64_t>(model.model_width());
  return (2U * model_width) + intermediate_index;
}

[[nodiscard]] inline optimizer::OptimizerState
neuron_reset_state(const configuration::AdmittedConfiguration &config,
                   const optimizer::OptimizerState &aged,
                   std::uint32_t intermediate_index) {
  const auto &model = config.model_configuration();
  const auto cohort = block_zero_intermediate_cohort(model, intermediate_index);
  const auto model_width = static_cast<std::size_t>(model.model_width());
  const auto intermediate =
      static_cast<std::size_t>(model.intermediate_width());
  const auto &ages = aged.cohort_ages();
  std::vector<float> first(ages.first_beta_product().begin(),
                           ages.first_beta_product().end());
  std::vector<float> second(ages.second_beta_product().begin(),
                            ages.second_beta_product().end());
  first.at(cohort) = 1.0F;
  second.at(cohort) = 1.0F;
  std::vector<optimizer::OptimizerParameterState> parameters;
  for (const auto &entry : aged.parameter_states()) {
    const auto &first_tensor =
        std::get<dtypes::OwnedTensor<float>>(entry.first_moment());
    std::vector<float> first_moment(first_tensor.values().begin(),
                                    first_tensor.values().end());
    const auto &second_tensor =
        std::get<dtypes::OwnedTensor<float>>(entry.second_moment());
    std::vector<float> second_moment(second_tensor.values().begin(),
                                     second_tensor.values().end());
    const auto &shape = first_tensor.shape();
    const std::string &name = entry.canonical_name();
    for (std::size_t element = 0U; element < first_moment.size(); ++element) {
      const bool row = (name.ends_with("up_projection.weight") ||
                        name.ends_with("gate_projection.weight")) &&
                       element / model_width == intermediate_index;
      const bool column = name.ends_with("down_projection.weight") &&
                          element % intermediate == intermediate_index;
      if (name.starts_with("blocks.00000000.") && (row || column)) {
        first_moment[element] = 0.0F;
        second_moment[element] = 0.0F;
      }
    }
    parameters.push_back(optimizer::detail::OptimizerStateAccess::parameter(
        name, dtypes::OwnedTensor<float>(std::move(first_moment), shape),
        dtypes::OwnedTensor<float>(std::move(second_moment), shape)));
  }
  return optimizer::detail::OptimizerStateAccess::state(
      aged.optimizer_variant(), std::move(parameters),
      optimizer::detail::OptimizerStateAccess::ages(
          std::move(first), std::move(second),
          aged.cohort_ages().update_count()),
      aged.parameter_generation_identity(), aged.configuration_sha256(),
      aged.compatibility());
}

template <typename Operation>
void require_optimizer_error(Operation &&operation,
                             optimizer::OptimizerErrorCode expected) {
  ::kamerton::test::require_doctest_error_code<optimizer::OptimizerError>(
      std::forward<Operation>(operation), expected,
      "the device route did not refuse");
}

} // namespace kamerton::hip::backend::optimizer_route_test_support
