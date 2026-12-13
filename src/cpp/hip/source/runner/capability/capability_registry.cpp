#include "capability_registry.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <string_view>

namespace kamerton::hip::runner::detail {
namespace {

constexpr std::string_view dtype_not_present_reason = "dtype_not_present";
constexpr std::string_view library_not_supported_reason =
    "library_acceleration_not_supported";
constexpr std::string_view matrix_core_not_supported_reason =
    "native_matrix_core_not_supported_on_this_device";

[[nodiscard]] constexpr CapabilityRegistration
device_dtype(std::string_view dtype, std::string_view kind,
             std::string_view predicate_id, CapabilityEvaluation evaluation,
             std::string_view reason) {
  return {
      .provider_route_id = bf16_provider_route_id,
      .dtype = dtype,
      .predicate_kind = kind,
      .predicate_id = predicate_id,
      .evaluation = evaluation,
      .unsupported_reason_code = reason,
  };
}

// Contract: PROTOCOL-001 dtype_capabilities.predicate_join requires exactly one
// registration per route, dtype and predicate kind; the denominator is bf16,
// fp32 (capabilities.dtype_denominator). The device route registers the
// three dtype kinds for each and the target-identity predicate on the route.
// Ascending predicate_id order is the predicate_rows canonical order.
constexpr std::array<CapabilityRegistration, 7U> registrations{
    {
        device_dtype("bf16", library_accelerated_kind,
                     "cpp_hip.rocm_hip.hipblaslt.bf16.library_accelerated",
                     CapabilityEvaluation::runtime_query,
                     library_not_supported_reason),
        device_dtype(
            "bf16", native_matrix_core_kind,
            "cpp_hip.rocm_hip.hipblaslt.bf16.native_matrix_core_on_this_device",
            CapabilityEvaluation::compile_target,
            matrix_core_not_supported_reason),
        device_dtype("bf16", type_present_kind,
                     "cpp_hip.rocm_hip.hipblaslt.bf16.type_present",
                     CapabilityEvaluation::runtime_query,
                     dtype_not_present_reason),
        device_dtype("fp32", library_accelerated_kind,
                     "cpp_hip.rocm_hip.hipblaslt.fp32.library_accelerated",
                     CapabilityEvaluation::compile_target,
                     library_not_supported_reason),
        device_dtype(
            "fp32", native_matrix_core_kind,
            "cpp_hip.rocm_hip.hipblaslt.fp32.native_matrix_core_on_this_device",
            CapabilityEvaluation::compile_target,
            matrix_core_not_supported_reason),
        device_dtype("fp32", type_present_kind,
                     "cpp_hip.rocm_hip.hipblaslt.fp32.type_present",
                     CapabilityEvaluation::compile_target,
                     dtype_not_present_reason),
        {
            .provider_route_id = bf16_provider_route_id,
            .dtype = "",
            .predicate_kind = target_identity_observed_kind,
            .predicate_id =
                "cpp_hip.rocm_hip.hipblaslt.target_identity_observed",
            .evaluation = CapabilityEvaluation::runtime_query,
            .unsupported_reason_code = target_identity_not_observed_reason,
        },
    },
};

} // namespace

std::span<const CapabilityRegistration> capability_registrations() noexcept {
  return registrations;
}

const CapabilityRegistration *
find_capability_registration(std::string_view predicate_id) noexcept {
  const auto *const found = std::ranges::find(
      registrations, predicate_id, &CapabilityRegistration::predicate_id);
  return found == registrations.end() ? nullptr : found;
}

const CapabilityRegistration &
capability_registration(std::string_view provider_route_id,
                        std::string_view dtype, std::string_view kind) {
  const auto *const found =
      std::ranges::find_if(registrations, [&](const auto &registration) {
        return registration.provider_route_id == provider_route_id &&
               registration.dtype == dtype &&
               registration.predicate_kind == kind;
      });
  if (found == registrations.end()) {
    throw std::logic_error("capability predicate is not registered: " +
                           std::string(provider_route_id) + " " +
                           std::string(dtype) + " " + std::string(kind));
  }
  return *found;
}

} // namespace kamerton::hip::runner::detail
