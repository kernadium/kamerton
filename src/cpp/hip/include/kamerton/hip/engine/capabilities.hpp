#pragma once

#include <array>
#include <string_view>

#include "kamerton/contracts/capability_snapshot.hpp"
#include "kamerton/dtypes/element_data_type.hpp"

namespace kamerton::hip::engine {

// Value representation is shared; HIP retains query and snapshot construction.
using contracts::DataTypeCapability;

class CapabilitySnapshot final {
public:
  [[nodiscard]] bool strict_scalar_semantics_supported() const noexcept {
    return strict_scalar_semantics_supported_;
  }
  [[nodiscard]] std::string_view
  strict_scalar_provider_identity() const noexcept {
    return strict_scalar_provider_identity_;
  }
  [[nodiscard]] const std::array<DataTypeCapability, 2U> &
  data_type_capabilities() const & noexcept {
    return data_type_capabilities_;
  }
  [[nodiscard]] const std::array<DataTypeCapability, 2U> &
  data_type_capabilities() const && = delete;
  [[nodiscard]] static constexpr bool runtime_topology_exposed() noexcept {
    return false;
  }
  [[nodiscard]] static constexpr bool
  vector_instruction_route_present() noexcept {
    return false;
  }
  [[nodiscard]] static constexpr bool
  software_managed_shared_memory_route_present() noexcept {
    return false;
  }

private:
  friend CapabilitySnapshot query_capabilities();
  CapabilitySnapshot(
      bool strict_scalar_semantics_supported,
      std::string_view strict_scalar_provider_identity,
      std::array<DataTypeCapability, 2U> data_type_capabilities) noexcept;

  bool strict_scalar_semantics_supported_;
  std::string_view strict_scalar_provider_identity_;
  std::array<DataTypeCapability, 2U> data_type_capabilities_;
};

/** Backend-free snapshot: no public CPU route is admitted. Runtime GPU
 * capability facts are published by the ordinary runner, not inferred here. */
[[nodiscard]] CapabilitySnapshot query_capabilities();

} // namespace kamerton::hip::engine
