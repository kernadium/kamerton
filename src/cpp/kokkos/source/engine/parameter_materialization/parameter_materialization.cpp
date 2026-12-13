#include "parameter_materialization.hpp"

#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include "../../backend/device_storage/device_tensor_internal.hpp"
#include "kamerton/cryptography/sha256.hpp"
#include "kamerton/kokkos/backend/device_tensor.hpp"
#include "kamerton/kokkos/engine/error.hpp"

namespace kamerton::kokkos::engine::detail {
namespace {

void require_parameter(const HostParameter &parameter) {
  if (parameter.descriptor.shape().checked_element_count() !=
      static_cast<std::uint64_t>(parameter.values.size())) {
    throw EngineError(EngineErrorCode::parameter_plan_mismatch,
                      "parameter extent disagrees with its shape descriptor");
  }
  for (const float value : parameter.values) {
    if (!std::isfinite(value)) {
      throw EngineError(EngineErrorCode::nonfinite_parameter,
                        "parameter generation contains a nonfinite value");
    }
  }
}

[[nodiscard]] backend::DeviceFloatStorage
upload(const HostParameter &parameter) {
  return backend::detail::upload_host_storage<backend::DeviceFloatStorage>(
      parameter.values, parameter.descriptor.name().canonical_name());
}

} // namespace

ParameterGenerationIdentity
fingerprint_host_parameters(std::span<const HostParameter> parameters) {
  cryptography::Sha256 digest;
  for (const HostParameter &parameter : parameters) {
    require_parameter(parameter);
    cryptography::update_parameter_fingerprint_entry(
        digest, parameter.descriptor.name().canonical_name(),
        parameter.descriptor.shape().dimensions(), parameter.values);
  }
  return ParameterGenerationIdentity(digest.finalize_hex());
}

ParameterRegistry materialize_parameter_registry(
    std::vector<HostParameter> parameters,
    ParameterGenerationIdentity generation_identity) {
  if (!Kokkos::is_initialized()) {
    throw backend::DeviceError(
        backend::DeviceErrorCode::kokkos_not_initialized,
        "Kokkos must be initialized before parameter materialization");
  }
  std::vector<ParameterRegistryEntry> entries;
  entries.reserve(parameters.size());
  for (HostParameter &parameter : parameters) {
    require_parameter(parameter);
    backend::DeviceFloatStorage storage = upload(parameter);
    entries.push_back(ParameterRegistryBuilder::entry(
        std::move(parameter.descriptor), std::move(storage)));
  }
  Kokkos::fence();
  return ParameterRegistryBuilder::registry(std::move(entries),
                                            std::move(generation_identity));
}

} // namespace kamerton::kokkos::engine::detail
