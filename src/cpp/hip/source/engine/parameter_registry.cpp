#include "kamerton/hip/engine/parameter_registry.hpp"

#include <cmath>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "engine_internal.hpp"
#include "kamerton/cryptography/sha256.hpp"
#include "kamerton/hip/engine/engine_error.hpp"

namespace kamerton::hip::engine {
namespace {

[[nodiscard]] std::string
fingerprint(std::span<const ParameterRegistryEntry> entries) {
  cryptography::Sha256 digest;
  for (const ParameterRegistryEntry &entry : entries) {
    cryptography::update_parameter_fingerprint_entry(
        digest, entry.canonical_name(), entry.shape().dimensions(),
        entry.tensor().values());
  }
  return digest.finalize_hex();
}

[[nodiscard]] dtypes::OwnedTensor<float>
parameter_tensor(const configuration::ParameterShapeDescriptor &descriptor,
                 std::vector<float> values) {
  if (descriptor.shape().checked_element_count() != values.size()) {
    throw EngineError(EngineErrorCode::parameter_plan_mismatch,
                      "parameter extent disagrees with its shape descriptor");
  }
  for (const float value : values) {
    if (!std::isfinite(value)) {
      throw EngineError(EngineErrorCode::nonfinite_parameter,
                        "parameter registry contains a nonfinite value");
    }
  }
  return dtypes::OwnedTensor<float>(std::move(values), descriptor.shape());
}

} // namespace

ParameterRegistryEntry::ParameterRegistryEntry(
    configuration::ParameterShapeDescriptor descriptor,
    std::vector<float> values)
    : ParameterDescriptorEntryBase(std::move(descriptor)),
      tensor_(parameter_tensor(this->descriptor(), std::move(values))) {}

ParameterRegistry::ParameterRegistry(
    std::vector<ParameterRegistryEntry> entries,
    ParameterGenerationIdentity generation_identity,
    std::string fingerprint_sha256)
    : CanonicalEntryRegistryBase(std::move(entries)),
      generation_identity_(std::move(generation_identity)),
      fingerprint_sha256_(std::move(fingerprint_sha256)) {}

ParameterRegistryEntry detail::ParameterRegistryBuilder::entry(
    configuration::ParameterShapeDescriptor descriptor,
    std::vector<float> values) {
  return ParameterRegistryEntry(std::move(descriptor), std::move(values));
}

ParameterRegistry detail::ParameterRegistryBuilder::registry(
    std::vector<ParameterRegistryEntry> entries) {
  std::string bytes_identity = fingerprint(entries);
  ParameterGenerationIdentity identity(bytes_identity);
  return ParameterRegistry(std::move(entries), std::move(identity),
                           std::move(bytes_identity));
}

ParameterRegistry detail::ParameterRegistryBuilder::adopt_generation(
    ParameterRegistry registry, ParameterGenerationIdentity generation,
    std::string_view expected_fingerprint_sha256) {
  if (registry.fingerprint_sha256() != expected_fingerprint_sha256) {
    throw EngineError(
        EngineErrorCode::parameter_generation_mismatch,
        "parameter fingerprint differs from authenticated payload authority");
  }
  registry.generation_identity_ = std::move(generation);
  return registry;
}

} // namespace kamerton::hip::engine
