#include "kamerton/hip/optimizer/persistence.hpp"

#include <cstddef>
#include <utility>

#include "../optimizer_internal.hpp"
#include "persistence_internal.hpp"

namespace kamerton::hip::optimizer {
namespace {

void require_member(std::span<const std::byte> bytes, std::uint64_t maximum,
                    std::string_view role) {
  if (bytes.empty() || bytes.size() > maximum) {
    throw OptimizerError(OptimizerErrorCode::artifact_mismatch,
                         std::string(role) + " has an invalid extent");
  }
}

} // namespace

PayloadIdentity::PayloadIdentity(std::uint64_t byte_count, std::string sha256)
    : byte_count_(byte_count), sha256_(std::move(sha256)) {
  if (byte_count_ == 0U || !detail::lowercase_sha256(sha256_)) {
    throw OptimizerError(OptimizerErrorCode::artifact_mismatch,
                         "payload identity is invalid");
  }
}

OptimizerStateAndLedger::OptimizerStateAndLedger(
    OptimizerState optimizer_state, NeuronResetGenerationLedger ledger)
    : optimizer_state_(std::move(optimizer_state)), ledger_(std::move(ledger)) {
}

OptimizerStateArtifactPayloads::OptimizerStateArtifactPayloads(
    std::vector<std::byte> descriptor_bytes,
    std::vector<std::byte> state_tensorpack_bytes,
    std::vector<std::byte> neuron_reset_generation_ledger_bytes)
    : OptimizerStateArtifactPayloads(
          std::move(descriptor_bytes), std::move(state_tensorpack_bytes),
          std::move(neuron_reset_generation_ledger_bytes),
          detail::maximum_member_byte_count) {}

OptimizerStateArtifactPayloads::OptimizerStateArtifactPayloads(
    const configuration::AdmittedConfiguration &configuration,
    std::vector<std::byte> descriptor_bytes,
    std::vector<std::byte> state_tensorpack_bytes,
    std::vector<std::byte> neuron_reset_generation_ledger_bytes)
    : OptimizerStateArtifactPayloads(
          std::move(descriptor_bytes), std::move(state_tensorpack_bytes),
          std::move(neuron_reset_generation_ledger_bytes),
          maximum_state_tensorpack_bytes(configuration)) {}

OptimizerStateArtifactPayloads::OptimizerStateArtifactPayloads(
    std::vector<std::byte> descriptor_bytes,
    std::vector<std::byte> state_tensorpack_bytes,
    std::vector<std::byte> neuron_reset_generation_ledger_bytes,
    std::uint64_t state_byte_bound)
    : descriptor_bytes_(std::move(descriptor_bytes)),
      state_tensorpack_bytes_(std::move(state_tensorpack_bytes)),
      neuron_reset_generation_ledger_bytes_(
          std::move(neuron_reset_generation_ledger_bytes)) {
  require_member(descriptor_bytes_, detail::maximum_descriptor_byte_count,
                 "optimizer-state descriptor");
  require_member(state_tensorpack_bytes_, state_byte_bound,
                 "optimizer-state TensorPack");
  require_member(neuron_reset_generation_ledger_bytes_,
                 detail::maximum_member_byte_count, "neuron reset ledger");
}

OptimizerStateDump::OptimizerStateDump(OptimizerStateArtifactPayloads payloads,
                                       PayloadIdentity descriptor_identity)
    : payloads_(std::move(payloads)),
      descriptor_identity_(std::move(descriptor_identity)) {}

} // namespace kamerton::hip::optimizer
