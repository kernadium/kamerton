#include "persistence/persistence_internal.hpp"

#include "kamerton/configuration/optimizer_state_descriptor.hpp"

namespace kamerton::hip::optimizer::detail {

static_assert(maximum_descriptor_byte_count ==
              configuration::maximum_optimizer_descriptor_byte_count);

// Only engine-owned DTO/error translation remains; wire grammar lives once
// in Configuration. These adapters do not touch resident optimizer state.
configuration::PayloadIdentity
configuration_payload_identity(std::span<const std::byte> bytes) try {
  return configuration::payload_identity(bytes);
} catch (const configuration::ConfigurationError &error) {
  throw OptimizerError(OptimizerErrorCode::artifact_mismatch, error.what());
}

PayloadIdentity payload_identity(std::span<const std::byte> bytes) {
  const auto identity = configuration_payload_identity(bytes);
  return PayloadIdentity(identity.byte_count(), identity.sha256());
}

std::vector<std::byte>
encode_descriptor(const OptimizerStateDescriptor &descriptor) try {
  return configuration::encode_optimizer_state_descriptor(descriptor);
} catch (const configuration::ConfigurationError &error) {
  throw OptimizerError(OptimizerErrorCode::artifact_mismatch, error.what());
}

OptimizerStateDescriptor
decode_descriptor(std::span<const std::byte> bytes,
                  const PayloadIdentity &identity) try {
  return configuration::decode_optimizer_state_descriptor(
      bytes,
      configuration::PayloadIdentity(identity.byte_count(), identity.sha256()));
} catch (const configuration::ConfigurationError &error) {
  throw OptimizerError(OptimizerErrorCode::artifact_mismatch, error.what());
}

} // namespace kamerton::hip::optimizer::detail
