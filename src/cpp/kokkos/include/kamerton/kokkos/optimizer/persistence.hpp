#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "kamerton/configuration/optimizer_state_descriptor.hpp"
#include "kamerton/kokkos/configuration/configuration.hpp"
#include "kamerton/kokkos/engine/parameter_registry.hpp"
#include "kamerton/kokkos/optimizer/reset.hpp"
#include "kamerton/kokkos/optimizer/state.hpp"

namespace kamerton::kokkos::optimizer {

/** Exact authority for one complete optimizer-state TensorPack. */
class OptimizerStateArtifact final {
public:
  OptimizerStateArtifact(
      std::uint64_t byte_count, std::string sha256,
      std::string compatibility_sha256,
      engine::ParameterGenerationIdentity parameter_generation,
      configuration::OptimizerVariant optimizer_variant,
      std::uint64_t update_count);

  [[nodiscard]] std::uint64_t byte_count() const noexcept {
    return byte_count_;
  }
  [[nodiscard]] const std::string &sha256() const & noexcept { return sha256_; }
  [[nodiscard]] const std::string &sha256() const && = delete;
  [[nodiscard]] const std::string &compatibility_sha256() const & noexcept {
    return compatibility_sha256_;
  }
  [[nodiscard]] const std::string &compatibility_sha256() const && = delete;
  [[nodiscard]] const engine::ParameterGenerationIdentity &
  parameter_generation_identity() const & noexcept {
    return parameter_generation_;
  }
  [[nodiscard]] const engine::ParameterGenerationIdentity &
  parameter_generation_identity() const && = delete;
  [[nodiscard]] configuration::OptimizerVariant
  optimizer_variant() const noexcept {
    return optimizer_variant_;
  }
  [[nodiscard]] std::uint64_t update_count() const noexcept {
    return update_count_;
  }

private:
  std::uint64_t byte_count_;
  std::string sha256_;
  std::string compatibility_sha256_;
  engine::ParameterGenerationIdentity parameter_generation_;
  configuration::OptimizerVariant optimizer_variant_;
  std::uint64_t update_count_;
};

/** One canonical in-memory optimizer-state projection and its authority. */
class OptimizerStateDump final {
public:
  OptimizerStateDump(const OptimizerStateDump &) = delete;
  OptimizerStateDump &operator=(const OptimizerStateDump &) = delete;
  OptimizerStateDump(OptimizerStateDump &&) noexcept = default;
  OptimizerStateDump &operator=(OptimizerStateDump &&) noexcept = default;
  ~OptimizerStateDump() = default;

  [[nodiscard]] std::span<const std::byte> bytes() const & noexcept {
    return bytes_;
  }
  [[nodiscard]] std::span<const std::byte> bytes() const && = delete;
  [[nodiscard]] const OptimizerStateArtifact &artifact() const & noexcept {
    return artifact_;
  }
  [[nodiscard]] const OptimizerStateArtifact &artifact() const && = delete;

private:
  friend OptimizerStateDump
  dump_state(const configuration::AdmittedConfiguration &configuration,
             const engine::ParameterRegistry &parameter_registry,
             const OptimizerState &optimizer_state);
  OptimizerStateDump(std::vector<std::byte> bytes,
                     OptimizerStateArtifact artifact);

  std::vector<std::byte> bytes_;
  OptimizerStateArtifact artifact_;
};

/** Captures complete resident fp32 optimizer state through an explicit
 * transfer. */
[[nodiscard]] OptimizerStateDump
dump_state(const configuration::AdmittedConfiguration &configuration,
           const engine::ParameterRegistry &parameter_registry,
           const OptimizerState &optimizer_state);

/** Authenticates and materializes one complete private fresh state candidate.
 */
[[nodiscard]] OptimizerState
load_state(const configuration::AdmittedConfiguration &configuration,
           const engine::ParameterRegistry &parameter_registry,
           std::span<const std::byte> bytes,
           const OptimizerStateArtifact &artifact);

/** Current three-member optimizer checkpoint and exact outer identity. */
struct OptimizerCheckpointDump final {
  std::vector<std::byte> descriptor_bytes;
  std::vector<std::byte> state_tensorpack_bytes;
  std::vector<std::byte> neuron_reset_generation_ledger_bytes;
  ::kamerton::configuration::PayloadIdentity descriptor_identity;
};

/** Private restored state with its authenticated reset-continuity ledger. */
struct LoadedOptimizerCheckpoint final {
  OptimizerState optimizer_state;
  NeuronResetLedgerState ledger_state;
  std::string source_configuration_sha256;
};

[[nodiscard]] OptimizerCheckpointDump
dump_checkpoint(const configuration::AdmittedConfiguration &configuration,
                const engine::ParameterRegistry &parameters,
                const OptimizerState &state,
                const NeuronResetLedgerState &ledger);

[[nodiscard]] LoadedOptimizerCheckpoint load_checkpoint(
    const configuration::AdmittedConfiguration &configuration,
    const engine::ParameterRegistry &parameters,
    std::span<const std::byte> descriptor_bytes,
    std::span<const std::byte> state_tensorpack_bytes,
    std::span<const std::byte> neuron_reset_generation_ledger_bytes,
    const ::kamerton::configuration::PayloadIdentity &descriptor_identity);

} // namespace kamerton::kokkos::optimizer
