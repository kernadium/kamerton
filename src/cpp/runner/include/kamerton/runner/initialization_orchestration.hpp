#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <utility>

#include "kamerton/configuration/configuration.hpp"
#include "kamerton/configuration/initialization.hpp"

namespace kamerton::runner {

/** Output paths for the shared PROTOCOL-001 `init` artifact builder. */
struct InitializationPaths final {
  std::string parameter_path;
  std::optional<std::string> optimizer_state_path;
};

/** Orchestrate the shared PROTOCOL-001 `init` two-branch sequence:
 * materialize initial parameters, bind the parameter reference into the
 * initialization record, and when training is configured bind the unrooted
 * optimizer state reference before invoking `bind_optimizer_state` to root
 * the ledger and verify byte stability. */
template <typename Result, typename InitializeEngine, typename DumpParameters,
          typename BindOptimizerState>
[[nodiscard]] Result initialize_artifacts(
    const configuration::AdmittedConfiguration &configuration,
    const configuration::AuthenticatedInitializationInput &initialization,
    InitializationPaths paths, const InitializeEngine &initialize_engine,
    const DumpParameters &dump_parameters,
    const BindOptimizerState &bind_optimizer_state) {
  const auto owner = initialize_engine(configuration, initialization);
  auto parameters = dump_parameters(owner);
  configuration::InitializationTensorReference parameter_reference(
      configuration::InitializationTensorRole::parameters,
      std::move(paths.parameter_path), parameters.artifact().byte_count(),
      parameters.artifact().sha256());
  const std::string &generation = owner.parameter_generation_identity().value();
  if (!configuration.optimizer_configuration().has_value()) {
    auto record = configuration::make_initialization_record(
        configuration.model_configuration(), initialization,
        std::move(parameter_reference), generation, std::nullopt);
    return Result{
        .parameters = std::move(parameters),
        .initialization_record = std::move(record),
        .optimizer_state = std::nullopt,
    };
  }
  if (!paths.optimizer_state_path.has_value()) {
    throw std::bad_optional_access();
  }
  std::string optimizer_state_path = std::move(*paths.optimizer_state_path);
  auto [record, optimizer_state] = bind_optimizer_state(
      owner, [&](std::uint64_t state_byte_count, std::string state_sha256) {
        configuration::InitializationTensorReference state_reference(
            configuration::InitializationTensorRole::optimizer_state,
            std::move(optimizer_state_path), state_byte_count,
            std::move(state_sha256));
        return configuration::make_initialization_record(
            configuration.model_configuration(), initialization,
            std::move(parameter_reference), generation,
            std::move(state_reference));
      });
  return Result{
      .parameters = std::move(parameters),
      .initialization_record = std::move(record),
      .optimizer_state = std::move(optimizer_state),
  };
}

/** Verify that the initial optimizer state TensorPack bytes did not change
 * while binding the rooted initialization lineage, throwing `make_error()` on
 * drift. */
template <typename MakeDriftError>
void require_stable_initial_state_bytes(
    std::span<const std::byte> initial_bytes,
    std::span<const std::byte> rooted_bytes, const MakeDriftError &make_error) {
  if (!std::ranges::equal(initial_bytes, rooted_bytes)) {
    throw make_error();
  }
}

} // namespace kamerton::runner
