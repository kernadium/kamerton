#include "private_capabilities.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <utility>

#include "../selftest/common_selftest_execution.hpp"
#include "kamerton/artifacts/filesystem.hpp"
#include "kamerton/artifacts/selftest_catalog.hpp"
#include "kamerton/cryptography/sha256.hpp"
#include "kamerton/kokkos/runner/dispatch.hpp"
#include "kamerton/kokkos/runner/runner_error.hpp"

namespace kamerton::kokkos::runner::detail {
namespace wire = contracts::protocol::detail;
namespace protocol = contracts::protocol;

void require_capability_observation(
    const engine::detail::CapabilityAssessment &assessment) {
  constexpr std::array types{
      contracts::ElementDataType::bfloat16,
      contracts::ElementDataType::binary32,
  };
  const auto &rows = assessment.snapshot.data_type_capabilities();
  for (std::size_t index = 0U; index < types.size(); ++index) {
    if (rows[index].element_data_type() != types[index] ||
        rows[index].library_accelerated() !=
            contracts::CapabilityAnswer::not_claimed ||
        rows[index].native_matrix_core_on_this_device() !=
            contracts::CapabilityAnswer::not_claimed) {
      throw RunnerError(
          RunnerErrorCode::invalid_artifact,
          "capability observation contradicts compiled cpp_kokkos routes");
    }
  }
  if (rows[0U].type_present() != assessment.runtime.bfloat16_type_answer() ||
      rows[1U].type_present() != assessment.runtime.binary32_type_answer() ||
      assessment.runtime.device_ordinal < 0) {
    throw RunnerError(
        RunnerErrorCode::invalid_artifact,
        "capability type presence contradicts executed storage probes");
  }
}

namespace {
void require_invocation(const protocol::RunnerRequest &request,
                        std::span<const std::string> argv) {
  if (dispatch(request) != ProtocolCommand::capabilities || argv.size() != 6U ||
      std::filesystem::path(argv[0U]).filename() !=
          "kamerton-engine-" +
              request.requested_execution().target().engine_id ||
      argv[1U] != request.verb() || argv[2U] != "--request" ||
      argv[3U].empty() || argv[4U] != "--report" || argv[5U].empty()) {
    throw RunnerError(RunnerErrorCode::invalid_operation_shape,
                      "capability outcome requires its actual invocation");
  }
}

ExecutionResult
target_refusal(const protocol::RunnerRequest &request,
               std::span<const PrivateCapabilityRegistration> registrations) {
  const auto found =
      std::ranges::find(registrations, "target_identity_observed",
                        &PrivateCapabilityRegistration::predicate_kind);
  const std::string explanation =
      "The selected Kokkos context did not observe the exact requested "
      "device identity.";
  JsonObject refusal;
  append(refusal, "reason_code", {.storage = found->unsupported_reason_code});
  append(refusal, "explanation", {.storage = explanation});
  append(refusal, "capability_predicate_id", {.storage = found->predicate_id});
  append(refusal, "predicate_value", {.storage = false});
  ReportProvenance provenance;
  provenance.refusal.storage = std::move(refusal);
  return report_result(request, {},
                       ProtocolFailure{
                           .exit_code = 5U,
                           .reason_code = found->unsupported_reason_code,
                           .message = explanation,
                           .reached_route = std::nullopt,
                       },
                       std::move(provenance));
}
} // namespace

ExecutionResult
capabilities_request(const protocol::RunnerRequest &request,
                     std::span<const std::string> producer_argv) {
  require_invocation(request, producer_argv);
  const auto directory =
      std::filesystem::read_symlink("/proc/self/exe").parent_path();
  // Same finite metadata cap as ordinary native control-file ingress.
  constexpr std::uint64_t maximum_control_bytes = 16ULL * 1024ULL * 1024ULL;
  auto registration_bytes = artifacts::read_bounded_file(
      directory / "cpp-kokkos-capability-registration-proposal.json",
      maximum_control_bytes);
  const protocol::ArtifactReference reference{
      "capability_registration_proposal",
      std::string(protocol::engine_protocol_contract_id),
      "application/json",
      "cpp-kokkos-capability-registration-proposal.json",
      std::to_string(registration_bytes.size()),
      cryptography::sha256_hex(registration_bytes)};
  const artifacts::ArtifactPayload registrations{reference,
                                                 std::move(registration_bytes)};
  const auto inventory_resource = artifacts::read_selftest_inventory(
      directory / "cpp-kokkos-private-selftest-inventory.json");
  const auto inventory = inventory_resource.bytes();
  const auto roster = private_declared_selftest_roster(
      inventory, inventory_resource.reference());
  // Authenticate the complete resources before any runtime work. The selected
  // .NET-owned selftest material is not new answer generation or a
  // public selftest PASS.
  static_cast<void>(private_capability_registrations(registrations));
  static_cast<void>(private_authenticated_selftest_roster_sha256({
      .inventory = inventory,
      .roster = roster,
  }));
  const auto assessment = engine::detail::observe_capability_assessment();
  require_capability_observation(assessment);
  const CapabilityObservations observations{
      .device = assessment,
      .resident_forward_sequence = observe_resident_prediction(assessment),
  };
  return compose_private_capabilities_report(
      request, registrations, inventory, roster, observations, producer_argv);
}

ExecutionResult compose_private_capabilities_report(
    const protocol::RunnerRequest &request,
    const artifacts::ArtifactPayload &registration_proposal,
    std::span<const std::byte> inventory, std::span<const std::byte> roster,
    const CapabilityObservations &observations,
    std::span<const std::string> producer_argv) {
  const auto &assessment = observations.device;
  require_invocation(request, producer_argv);
  const auto registrations =
      private_capability_registrations(registration_proposal);
  const auto digest = private_authenticated_selftest_roster_sha256({
      .inventory = inventory,
      .roster = roster,
  });
  require_capability_observation(assessment);
  if (assessment.runtime.runtime_architecture.empty() ||
      assessment.runtime.runtime_architecture !=
          request.requested_execution().target().device_id) {
    return target_refusal(request, registrations);
  }
  const capability_detail::Binding binding{
      .request = &request,
      .assessment = &assessment,
      .registrations = registrations,
      .producer_argv = producer_argv,
      .producer_sha256 = cryptography::sha256_hex(
          wire::canonicalize_protocol_json(producer_identity())),
      .registration_proposal = &registration_proposal.reference(),
      .resident_forward_sequence =
          observations.resident_forward_sequence
              ? &*observations.resident_forward_sequence
              : nullptr,
  };
  std::vector<artifacts::ArtifactPayload> outputs;
  outputs.emplace_back(request.expected_outputs().front(),
                       capability_detail::evidence_bytes(binding));
  ReportProvenance provenance;
  provenance.capabilities = capability_detail::capability_envelope(
      binding, outputs.front().reference(), digest);
  return completed_result(request, std::move(outputs), std::move(provenance));
}
} // namespace kamerton::kokkos::runner::detail
