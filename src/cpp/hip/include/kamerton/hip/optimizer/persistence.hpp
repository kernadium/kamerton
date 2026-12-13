#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "kamerton/configuration/configuration.hpp"
#include "kamerton/hip/engine/parameter_registry.hpp"
#include "kamerton/hip/optimizer/ledger.hpp"
#include "kamerton/hip/optimizer/state.hpp"

namespace kamerton::hip::optimizer {

/** Exact nonempty byte-member identity. */
class PayloadIdentity final {
public:
  PayloadIdentity(std::uint64_t byte_count, std::string sha256);

  [[nodiscard]] std::uint64_t byte_count() const noexcept {
    return byte_count_;
  }
  [[nodiscard]] const std::string &sha256() const & noexcept { return sha256_; }

  friend bool operator==(const PayloadIdentity &,
                         const PayloadIdentity &) = default;

private:
  std::uint64_t byte_count_;
  std::string sha256_;
};

/** Complete live optimizer state and its reset-continuity ledger. */
class OptimizerStateAndLedger final {
public:
  OptimizerStateAndLedger(OptimizerState optimizer_state,
                          NeuronResetGenerationLedger ledger);

  [[nodiscard]] const OptimizerState &optimizer_state() const & noexcept {
    return optimizer_state_;
  }
  [[nodiscard]] const NeuronResetGenerationLedger &
  neuron_reset_generation_ledger() const & noexcept {
    return ledger_;
  }

private:
  OptimizerState optimizer_state_;
  NeuronResetGenerationLedger ledger_;
};

/** Three exact current optimizer-state artifact members. */
class OptimizerStateArtifactPayloads final {
public:
  /** Small compatibility constructor; ordinary model-bound artifacts use the
   * configuration overload rather than increasing its fixed safety ceiling. */
  OptimizerStateArtifactPayloads(
      std::vector<std::byte> descriptor_bytes,
      std::vector<std::byte> state_tensorpack_bytes,
      std::vector<std::byte> neuron_reset_generation_ledger_bytes);
  OptimizerStateArtifactPayloads(
      const configuration::AdmittedConfiguration &configuration,
      std::vector<std::byte> descriptor_bytes,
      std::vector<std::byte> state_tensorpack_bytes,
      std::vector<std::byte> neuron_reset_generation_ledger_bytes);

  [[nodiscard]] std::span<const std::byte> descriptor_bytes() const & noexcept {
    return descriptor_bytes_;
  }
  [[nodiscard]] std::span<const std::byte>
  state_tensorpack_bytes() const & noexcept {
    return state_tensorpack_bytes_;
  }
  [[nodiscard]] std::span<const std::byte>
  neuron_reset_generation_ledger_bytes() const & noexcept {
    return neuron_reset_generation_ledger_bytes_;
  }

private:
  OptimizerStateArtifactPayloads(
      std::vector<std::byte> descriptor_bytes,
      std::vector<std::byte> state_tensorpack_bytes,
      std::vector<std::byte> neuron_reset_generation_ledger_bytes,
      std::uint64_t state_byte_bound);
  std::vector<std::byte> descriptor_bytes_;
  std::vector<std::byte> state_tensorpack_bytes_;
  std::vector<std::byte> neuron_reset_generation_ledger_bytes_;
};

/** Complete private persistence output plus its outer descriptor identity. */
class OptimizerStateDump final {
public:
  OptimizerStateDump(OptimizerStateArtifactPayloads payloads,
                     PayloadIdentity descriptor_identity);

  [[nodiscard]] const OptimizerStateArtifactPayloads &
  payloads() const & noexcept {
    return payloads_;
  }
  [[nodiscard]] const PayloadIdentity &descriptor_identity() const & noexcept {
    return descriptor_identity_;
  }

private:
  OptimizerStateArtifactPayloads payloads_;
  PayloadIdentity descriptor_identity_;
};

/** Checked model/optimizer-derived bound before reading a state TensorPack.
 * Derives record metadata and payload extents, never allocates a fresh state.
 */
[[nodiscard]] std::uint64_t maximum_state_tensorpack_bytes(
    const configuration::AdmittedConfiguration &configuration);

[[nodiscard]] OptimizerStateDump
dump_state(const configuration::AdmittedConfiguration &configuration,
           const engine::ParameterRegistry &parameter_registry,
           const OptimizerStateAndLedger &candidate);

/** Canonical moment/age payload before ordinary initialization binds its
 * ledger. */
[[nodiscard]] std::vector<std::byte>
dump_state_tensorpack(const configuration::AdmittedConfiguration &configuration,
                      const engine::ParameterRegistry &parameter_registry,
                      const OptimizerState &state);

[[nodiscard]] OptimizerStateAndLedger
load_state(const configuration::AdmittedConfiguration &configuration,
           const engine::ParameterRegistry &parameter_registry,
           const OptimizerStateArtifactPayloads &payloads,
           const PayloadIdentity &descriptor_identity);

} // namespace kamerton::hip::optimizer
