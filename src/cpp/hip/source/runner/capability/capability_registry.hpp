#pragma once

#include <cstdint>
#include <span>
#include <string_view>

#include "../../backend/hip_device/hip_execution_routes.hpp"

namespace kamerton::hip::runner::detail {

/** The PROTOCOL-001 evidence_reference provenance class that evaluates one
 * registered predicate. */
enum class CapabilityEvaluation : std::uint8_t {
  runtime_query,
  compile_target,
};

/** One engine-local capability-predicate registration with the fields of
 * PROTOCOL-001 capabilities.dtype_capabilities.predicate_join
 * .registration_fields. The mainline shared registries do not name cpp_hip yet;
 * these rows are the candidates the cpp_hip registration plan routes to them.
 */
struct CapabilityRegistration final {
  std::string_view provider_route_id;
  /** Empty for a provider-wide predicate. */
  std::string_view dtype;
  std::string_view predicate_kind;
  std::string_view predicate_id;
  CapabilityEvaluation evaluation;
  std::string_view unsupported_reason_code;
};

inline constexpr std::string_view bf16_provider_route_id =
    backend::detail::hip_execution_routes.bf16.provider_route_id;

/** PROTOCOL-001 capabilities.target_identity.refusal: an absent observation or
 * an observed identity other than the resolved device refuses under this
 * registered predicate (the python_triton candidate spelling). */
inline constexpr std::string_view target_identity_observed_kind =
    "target_identity_observed";
inline constexpr std::string_view target_identity_not_observed_reason =
    "target_identity_not_observed";

inline constexpr std::string_view type_present_kind = "type_present";
inline constexpr std::string_view library_accelerated_kind =
    "library_accelerated";
inline constexpr std::string_view native_matrix_core_kind =
    "native_matrix_core_on_this_device";

/** Every registration, ascending by predicate identity. */
[[nodiscard]] std::span<const CapabilityRegistration>
capability_registrations() noexcept;

/** The registration of one predicate identity, or null when unregistered. */
[[nodiscard]] const CapabilityRegistration *
find_capability_registration(std::string_view predicate_id) noexcept;

/** The registration of one route predicate; `dtype` is empty for a
 * provider-wide kind. Throws when no such registration exists. */
[[nodiscard]] const CapabilityRegistration &
capability_registration(std::string_view provider_route_id,
                        std::string_view dtype, std::string_view kind);

} // namespace kamerton::hip::runner::detail
