#pragma once

#include <cstddef>
#include <span>
#include <string>
#include <vector>

#include "kamerton/configuration/optimizer_state_descriptor.hpp"
#include "kamerton/hip/optimizer/persistence.hpp"
#include "kamerton/tensorpack/tensorpack.hpp"

namespace kamerton::hip::optimizer::detail {

inline constexpr std::size_t maximum_descriptor_byte_count = 1404U;
inline constexpr std::size_t maximum_member_byte_count =
    std::size_t{16U} * 1024U * 1024U;

[[nodiscard]] tensorpack::ResourceBudget
state_resource_budget(const configuration::ModelConfiguration &model,
                      const configuration::OptimizerConfiguration &optimizer);

using configuration::OptimizerStateDescriptor;

[[nodiscard]] PayloadIdentity
payload_identity(std::span<const std::byte> bytes);
[[nodiscard]] configuration::PayloadIdentity
configuration_payload_identity(std::span<const std::byte> bytes);
[[nodiscard]] std::vector<std::byte>
encode_descriptor(const OptimizerStateDescriptor &descriptor);
[[nodiscard]] OptimizerStateDescriptor
decode_descriptor(std::span<const std::byte> bytes,
                  const PayloadIdentity &identity);

void validate_ledger(
    const configuration::ModelConfiguration &model_configuration,
    const NeuronResetGenerationLedger &ledger);
[[nodiscard]] std::vector<std::byte>
encode_ledger(const configuration::ModelConfiguration &model_configuration,
              const NeuronResetGenerationLedger &ledger);
[[nodiscard]] NeuronResetGenerationLedger
decode_ledger(const configuration::ModelConfiguration &model_configuration,
              std::span<const std::byte> bytes,
              const PayloadIdentity &identity);

[[nodiscard]] std::vector<std::byte> encode_state_tensorpack(
    const configuration::ModelConfiguration &model_configuration,
    const configuration::OptimizerConfiguration &optimizer_configuration,
    const engine::ParameterRegistry &parameter_registry,
    const OptimizerState &optimizer_state);
[[nodiscard]] OptimizerState decode_state_tensorpack(
    const configuration::AdmittedConfiguration &configuration,
    const engine::ParameterRegistry &parameter_registry,
    std::span<const std::byte> bytes,
    const OptimizerStateDescriptor &descriptor);

} // namespace kamerton::hip::optimizer::detail
