#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>

#include "kamerton/contracts/element_data_type.hpp"

namespace kamerton::contracts {

/** Only the three dtype questions admit an unclaimed answer. No implicit
 * boolean conversion: missing proof is neither a positive nor a negative. */
enum class CapabilityAnswer : std::uint8_t {
  proven_false,
  proven_true,
  not_claimed,
};

[[nodiscard]] constexpr CapabilityAnswer
capability_answer(bool value) noexcept {
  return value ? CapabilityAnswer::proven_true : CapabilityAnswer::proven_false;
}

/** Named independent answers prevent positional interchange or Boolean
 * coercion. */
struct DataTypeCapabilityAnswers final {
  CapabilityAnswer type_present = CapabilityAnswer::not_claimed;
  CapabilityAnswer library_accelerated = CapabilityAnswer::not_claimed;
  CapabilityAnswer native_matrix_core_on_this_device =
      CapabilityAnswer::not_claimed;
};

/** One immutable dtype capability row without engine selection logic. */
class DataTypeCapability final {
public:
  constexpr DataTypeCapability(ElementDataType element_data_type,
                               DataTypeCapabilityAnswers answers) noexcept
      : element_data_type_(element_data_type), answers_(answers) {}

  [[nodiscard]] constexpr ElementDataType element_data_type() const noexcept {
    return element_data_type_;
  }
  [[nodiscard]] constexpr CapabilityAnswer type_present() const noexcept {
    return answers_.type_present;
  }
  [[nodiscard]] constexpr CapabilityAnswer
  library_accelerated() const noexcept {
    return answers_.library_accelerated;
  }
  [[nodiscard]] constexpr CapabilityAnswer
  native_matrix_core_on_this_device() const noexcept {
    return answers_.native_matrix_core_on_this_device;
  }

private:
  ElementDataType element_data_type_;
  DataTypeCapabilityAnswers answers_;
};

/** Backend-free immutable representation of one engine capability query. */
class CapabilitySnapshot final {
public:
  CapabilitySnapshot(bool strict_scalar_semantics_supported,
                     std::string_view strict_scalar_provider_identity,
                     std::array<DataTypeCapability, 2U> data_type_capabilities,
                     bool runtime_topology_exposed,
                     bool vector_instruction_route_present,
                     bool software_managed_shared_memory_route_present)
      : strict_scalar_semantics_supported_(strict_scalar_semantics_supported),
        strict_scalar_provider_identity_(strict_scalar_provider_identity),
        data_type_capabilities_(data_type_capabilities),
        runtime_topology_exposed_(runtime_topology_exposed),
        vector_instruction_route_present_(vector_instruction_route_present),
        software_managed_shared_memory_route_present_(
            software_managed_shared_memory_route_present) {}

  [[nodiscard]] constexpr bool
  strict_scalar_semantics_supported() const noexcept {
    return strict_scalar_semantics_supported_;
  }
  [[nodiscard]] std::string_view
  strict_scalar_provider_identity() const & noexcept {
    return strict_scalar_provider_identity_;
  }
  [[nodiscard]] std::string_view
  strict_scalar_provider_identity() const && = delete;
  [[nodiscard]] constexpr const std::array<DataTypeCapability, 2U> &
  data_type_capabilities() const & noexcept {
    return data_type_capabilities_;
  }
  [[nodiscard]] const std::array<DataTypeCapability, 2U> &
  data_type_capabilities() const && = delete;
  [[nodiscard]] constexpr bool runtime_topology_exposed() const noexcept {
    return runtime_topology_exposed_;
  }
  [[nodiscard]] constexpr bool
  vector_instruction_route_present() const noexcept {
    return vector_instruction_route_present_;
  }
  [[nodiscard]] constexpr bool
  software_managed_shared_memory_route_present() const noexcept {
    return software_managed_shared_memory_route_present_;
  }

private:
  bool strict_scalar_semantics_supported_;
  std::string strict_scalar_provider_identity_;
  std::array<DataTypeCapability, 2U> data_type_capabilities_;
  bool runtime_topology_exposed_;
  bool vector_instruction_route_present_;
  bool software_managed_shared_memory_route_present_;
};

} // namespace kamerton::contracts
