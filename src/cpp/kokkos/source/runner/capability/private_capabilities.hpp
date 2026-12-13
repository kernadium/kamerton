#pragma once

#include <functional>

#include "../../engine/capability_assessment.hpp"
#include "../application/application_internal.hpp"

namespace kamerton::kokkos::runner::detail {

struct PrivateCapabilityRegistration final {
  std::string provider_route_id;
  std::string dtype;
  std::string predicate_kind;
  std::string predicate_id;
  std::string evaluation_classification;
  std::string unsupported_reason_code;
};

/** Existing closed six-field registrations carried by authenticated bytes.
 * A proposal's authentication is not approval or installed admission. */
[[nodiscard]] std::vector<PrivateCapabilityRegistration>
private_capability_registrations(const artifacts::ArtifactPayload &proposal);

/** Ordinary capabilities using authenticated build-owned approved prospective
 * rows and the actual selected-context query. Registration remains false;
 * exact public roster/resources must follow the .NET-owned selftest
 * installation. No request/cwd resource or caller-supplied observation enters
 * this branch. */
[[nodiscard]] ExecutionResult
capabilities_request(const contracts::protocol::RunnerRequest &request,
                     std::span<const std::string> producer_argv);

/** Complete ordinary capability outcome using supplied engine observations.
 * The executable supplies its actual query; focused host controls may exercise
 * projection without a GPU. Neither use installs prospective registration. */
struct CapabilityObservations final {
  engine::detail::CapabilityAssessment device;
  std::optional<JsonValue> resident_forward_sequence;
};

[[nodiscard]] ExecutionResult compose_private_capabilities_report(
    const contracts::protocol::RunnerRequest &request,
    const artifacts::ArtifactPayload &registration_proposal,
    std::span<const std::byte> inventory, std::span<const std::byte> roster,
    const CapabilityObservations &observations,
    std::span<const std::string> producer_argv);

using ResidentSequenceProbe = std::function<void(const JsonValue &)>;

/** Executes each available route through its own owner and real witness. */
[[nodiscard]] JsonValue observe_resident_prediction(
    const engine::detail::CapabilityAssessment &assessment);
/** Explicit dependency for host synthetic controls, never hardware evidence. */
[[nodiscard]] JsonValue observe_resident_prediction(
    const engine::detail::CapabilityAssessment &assessment,
    const ResidentSequenceProbe &probe);

void require_capability_observation(
    const engine::detail::CapabilityAssessment &assessment);

namespace capability_detail {
struct Binding final {
  const contracts::protocol::RunnerRequest *request;
  const engine::detail::CapabilityAssessment *assessment;
  std::span<const PrivateCapabilityRegistration> registrations;
  std::span<const std::string> producer_argv;
  std::string producer_sha256;
  const contracts::protocol::ArtifactReference *registration_proposal;
  const JsonValue *resident_forward_sequence = nullptr;
};
struct ReferenceTarget final {
  std::string_view pointer;
  std::string_view identity;
};

[[nodiscard]] JsonValue device_key(const Binding &binding);
[[nodiscard]] JsonValue dtype_rows(const Binding &binding);
[[nodiscard]] contracts::CapabilityAnswer
predicate_value(const Binding &binding,
                const PrivateCapabilityRegistration &row);
[[nodiscard]] JsonValue
evidence_reference(const Binding &binding,
                   const contracts::protocol::ArtifactReference &evidence,
                   ReferenceTarget target,
                   const PrivateCapabilityRegistration *registration = nullptr);
[[nodiscard]] JsonValue topology_queries(const Binding &binding);
[[nodiscard]] JsonValue
topology(const Binding &binding,
         const contracts::protocol::ArtifactReference &evidence);
[[nodiscard]] std::vector<std::byte> evidence_bytes(const Binding &binding);
[[nodiscard]] JsonValue
capability_envelope(const Binding &binding,
                    const contracts::protocol::ArtifactReference &evidence,
                    std::string roster_sha256);
} // namespace capability_detail
} // namespace kamerton::kokkos::runner::detail
