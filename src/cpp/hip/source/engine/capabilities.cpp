#include "kamerton/hip/engine/capabilities.hpp"

#include <array>
#include <string_view>

namespace kamerton::hip::engine {

CapabilitySnapshot::CapabilitySnapshot(
    bool strict_scalar_semantics_supported,
    std::string_view strict_scalar_provider_identity,
    std::array<DataTypeCapability, 2U> data_type_capabilities) noexcept
    : strict_scalar_semantics_supported_(strict_scalar_semantics_supported),
      strict_scalar_provider_identity_(strict_scalar_provider_identity),
      data_type_capabilities_(data_type_capabilities) {}

CapabilitySnapshot query_capabilities() {
  // This backend-free facade advertises no public CPU route.
  // GPU facts require the ordinary runner's executed HIP observations.
  return CapabilitySnapshot(
      false, {},
      std::array<DataTypeCapability, 2U>{
          DataTypeCapability(dtypes::ElementDataType::bfloat16, {}),
          DataTypeCapability(dtypes::ElementDataType::binary32, {}),
      });
}

} // namespace kamerton::hip::engine
