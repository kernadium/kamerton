#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "../runner_internal.hpp"
#include "capability_registry.hpp"
#include "kamerton/configuration/configuration.hpp"
#include "kamerton/contracts/capability_snapshot.hpp"
#include "kamerton/hip/runner/application.hpp"

/** The cpp_hip capability surface: executed device-route observations, the
 * predicates they drive for both advertisement (the capabilities verb) and
 * refusal (exit 5), the RFC 8785 capability evidence and its reader. */
namespace kamerton::hip::runner::detail {

/** A capability refusal raised below execute_request, which reports it. */
class CapabilityRefusalError final : public std::runtime_error {
public:
  explicit CapabilityRefusalError(CapabilityRefusal refusal);

  [[nodiscard]] const CapabilityRefusal &refusal() const noexcept {
    return refusal_;
  }

private:
  CapabilityRefusal refusal_;
};

/** Executed HIP device properties. Zero means no positive exposed value. */
struct RuntimeDeviceObservation final {
  std::uint64_t device_ordinal;
  std::string device_name;
  /** The exact hipDeviceProp_t.gcnArchName token, suffixes retained. */
  std::string architecture;
  std::uint64_t compute_unit_count;
  std::uint64_t wave_width;
  std::uint64_t shared_memory_per_block;
  std::string target_scheme = "hip_gcn_arch_name";
};

/** The known answer the admitted device route executed on the device. */
struct RouteKnownAnswer final {
  bool executed = false;
  std::vector<std::uint32_t> observed_words;
  std::string numeric_route;
  std::string reduction_route;
  std::string contraction_policy;
  std::string runtime_architecture;
  std::uint64_t device_ordinal = 0U;
};

/** How the device route's own admission answered one denominator dtype. */
enum class RouteAdmission : std::uint8_t {
  admitted,
  /** The closed execution catalog refuses this recipe identity. */
  execution_catalog_refused,
  /** The ordinary device route's admission refuses the identity. */
  device_route_refused,
};

/** Denominator order of PROTOCOL-001 capabilities.dtype_denominator. */
inline constexpr std::array<std::string_view, 2U> dtype_denominator{
    "bf16",
    "fp32",
};

/** Everything the device route observed for one execution identity. */
struct DeviceRouteObservation final {
  std::optional<RuntimeDeviceObservation> device;
  std::array<RouteAdmission, 2U> admission{};
  /** compile_target: the HIP offload architectures this executable's device
   * code was compiled for (CMAKE_HIP_ARCHITECTURES); empty without HIP. */
  std::string compiled_offload_architectures;
  RouteKnownAnswer bf16_known_answer = {};
  /** Capability-verb-only executed owner rows. Ordinary train/forward route
   * admission never executes this extra probe inside measured work. */
  std::optional<std::vector<std::byte>> resident_forward_sequence =
      std::nullopt;
};

/** The three independently evaluated predicates of one dtype. */
using DtypePredicates = contracts::DataTypeCapabilityAnswers;

inline constexpr std::array<std::uint32_t, 6U> bf16_known_answer_left_words{
    0x3f800000U, 0x40000000U, 0x40400000U,
    0x40800000U, 0x40a00000U, 0x40c00000U,
};
inline constexpr std::array<std::uint32_t, 3U> bf16_known_answer_right_words{
    0x3f800000U,
    0x40000000U,
    0x40400000U,
};
inline constexpr std::array<std::uint32_t, 2U> bf16_known_answer_expected_words{
    0x41600000U,
    0x42000000U,
};

/** PROTOCOL-001 target_identity.selected_device_join: the observed
 * gcnArchName is the requested device or that device plus feature suffixes
 * (the executor's own device binding rule), never a host compiler target. */
[[nodiscard]] bool
target_identity_observed(const DeviceRouteObservation &observation,
                         std::string_view requested_device);

/** The executed triple of every denominator dtype, in denominator order. */
[[nodiscard]] std::array<DtypePredicates, 2U>
dtype_predicates(const DeviceRouteObservation &observation);

/** The first refusal-governing device-route predicate that evaluated false
 * for one execution identity: target identity, then its compute dtype. */
[[nodiscard]] std::optional<CapabilityRefusal>
device_route_refusal(const DeviceRouteObservation &observation,
                     const configuration::ExecutionConfiguration &execution);

/** The device refusal when its exact runtime target identity is absent. */
[[nodiscard]] CapabilityRefusal device_target_identity_refusal();

/** Executes the device observation for one admitted device identity. In an
 * executable built without the HIP device route nothing is observable. */
[[nodiscard]] DeviceRouteObservation
observe_device_route(const configuration::ExecutionConfiguration &execution);

/** Refuses (CapabilityRefusalError) unless the device route's
 * refusal-governing predicates hold for this execution identity. */
void require_device_route_capabilities(
    const configuration::ExecutionConfiguration &execution);

struct CapabilityPublication final {
  std::string producer_identity_sha256;
  std::vector<std::string> producer_argv;
};

struct CapabilityProduct final {
  std::vector<std::byte> evidence_bytes;
  JsonValue capabilities;
};

/** Composes the RFC 8785 capability evidence and the four-field
 * capabilities result of one observed device route. */
[[nodiscard]] CapabilityProduct compose_device_capabilities(
    const configuration::ExecutionConfiguration &execution,
    const ::kamerton::contracts::protocol::OutputDeclaration &declaration,
    const DeviceRouteObservation &observation,
    const CapabilityPublication &publication);

/** The successful capabilities report of one observed device route: its
 * evidence artifact (published create-once before the report) and the
 * four-field result. The verb supplies an executed observation; tests may
 * supply an injected one to reach every predicate outcome. */
[[nodiscard]] ExecutionResult
capability_result(const ::kamerton::contracts::protocol::RunnerRequest &request,
                  const configuration::ExecutionConfiguration &execution,
                  const DeviceRouteObservation &observation,
                  const CapabilityPublication &publication);

/** The RFC 6901 pointer target inside `document`, or null. */
[[nodiscard]] const JsonValue *resolve_json_pointer(const JsonValue &document,
                                                    std::string_view pointer);

/** Reader: the closed PROTOCOL-001 refusal record and its registration. */
void validate_capability_refusal(const JsonValue &refusal);

/** Reader: the closed capabilities result, its joins, and every evidence
 * reference reverified against the one published evidence artifact. */
void validate_capabilities_result(
    const JsonValue &capabilities,
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    std::span<const ::kamerton::artifacts::ArtifactPayload> outputs);

} // namespace kamerton::hip::runner::detail
