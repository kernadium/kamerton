#include "application_internal.hpp"

#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../capability/capability_route.hpp"
#include "kamerton/contracts/protocol/training_state_residency.hpp"
#include "kamerton/cryptography/sha256.hpp"
#ifdef KAMERTON_HAS_HIP_DEVICE
#include <array>

#include "../../backend/hip_device/hip_device_types.hpp"
#include "kamerton/hip/engine/engine.hpp"
#include "kamerton/hip/engine/resident_prediction.hpp"
#endif

namespace kamerton::hip::runner {

ExecutionResult detail::capability_result(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::ExecutionConfiguration &execution,
    const DeviceRouteObservation &observation,
    const CapabilityPublication &publication) {
  const auto &declaration = request.expected_outputs().front();
  auto product = compose_device_capabilities(execution, declaration,
                                             observation, publication);
  std::vector<::kamerton::artifacts::ArtifactPayload> outputs;
  outputs.emplace_back(declaration, std::move(product.evidence_bytes));
  return report_result(request, std::move(outputs),
                       {
                           .exit_code = 0U,
                           .error = {.storage = nullptr},
                           .refusal = {.storage = nullptr},
                           .capabilities = std::move(product.capabilities),
                       });
}

ExecutionResult
refusal_result(const ::kamerton::contracts::protocol::RunnerRequest &request,
               const CapabilityRefusal &refusal) {
  const auto *registration =
      detail::find_capability_registration(refusal.capability_predicate_id);
  if (registration == nullptr ||
      registration->unsupported_reason_code != refusal.reason_code ||
      refusal.explanation.empty()) {
    throw RunnerError(
        RunnerErrorCode::invalid_operation_shape,
        "capability refusal does not name a registered predicate and reason");
  }
  JsonObject record;
  append(record, "reason_code", {.storage = refusal.reason_code});
  append(record, "explanation", {.storage = refusal.explanation});
  append(record, "capability_predicate_id",
         {.storage = refusal.capability_predicate_id});
  append(record, "predicate_value", {.storage = false});
  return report_result(request, {},
                       {
                           .exit_code = 5U,
                           .error = {.storage = nullptr},
                           .refusal = {.storage = std::move(record)},
                           .capabilities = {.storage = nullptr},
                       });
}

namespace {

constexpr std::string_view engine_executable = "kamerton-engine-cpp_hip";

#ifdef KAMERTON_HAS_HIP_DEVICE
configuration::AdmittedConfiguration
resident_probe_configuration(const JsonValue &execution) {
  JsonObject document;
  append(document, "contract_id",
         {.storage = std::string("kamerton:configuration:1.0")});
  append(document, "execution_configuration",
         detail::parse_protocol_json(
             detail::canonicalize_protocol_json(execution)));
  // Minimal capability fixture only, not a benchmark/scenario substitute.
  constexpr std::string_view model =
      R"({"block_count":1,"input_width":1,"intermediate_width":1,"model_width":1,"output_bias":false,"output_width":1,"rms_epsilon":0.25})";
  append(document, "model_configuration",
         detail::parse_protocol_json(std::as_bytes(std::span(model))));
  append(document, "optimizer_configuration", {.storage = nullptr});
  constexpr std::string_view workload =
      R"({"batch_size":1,"loss_identity":null})";
  append(document, "workload_configuration",
         detail::parse_protocol_json(std::as_bytes(std::span(workload))));
  const auto bytes =
      detail::canonicalize_protocol_json({.storage = std::move(document)});
  return configuration::validate_configuration(
      configuration::parse_configuration(bytes, bytes.size(),
                                         cryptography::sha256_hex(bytes)));
}
#endif

bool observe_resident_owner(const JsonValue &execution) {
#ifdef KAMERTON_HAS_HIP_DEVICE
  try {
    const auto admitted = resident_probe_configuration(execution);
    // Derived support fixture: fixed seed and two exactly representable
    // distinct values, not a numerical golden or benchmark workload.
    constexpr std::string_view seed =
        R"({"parameter_seed":"0x0000000000000123"})";
    const auto seed_bytes = std::as_bytes(std::span(seed));
    const auto initialized =
        engine::initialize(admitted, configuration::parse_initialization_input(
                                         seed_bytes, seed_bytes.size(),
                                         cryptography::sha256_hex(seed_bytes)));
    const std::array<float, 1U> first{0.25F};
    const std::array<float, 1U> second{-0.5F};
    const configuration::TensorShape shape(
        std::array<std::uint64_t, 2U>{1U, 1U});
    const std::array inputs{
        dtypes::TensorView<float>::contiguous(first, shape),
        dtypes::TensorView<float>::contiguous(second, shape),
    };
    engine::ResidentPredictionOwner owner(initialized, inputs.front());
    owner.observe_resident_forward_sequence(inputs);
    return true;
  } catch (const backend::DeviceBackendError &error) {
    if (error.code() == backend::DeviceBackendErrorCode::no_device) {
      return false;
    }
    throw;
  }
#else
  static_cast<void>(execution);
  return false;
#endif
}

std::vector<std::byte> resident_owner_observation() {
  namespace protocol = ::kamerton::contracts::protocol;
  const auto routes = detail::declared_execution_routes();
  std::vector<protocol::TrainingStateResidencyRow> rows;
  for (const auto &route : routes) {
    rows.push_back({
        .resolved_execution = detail::parse_protocol_json(
            detail::canonicalize_protocol_json(route)),
        .status = observe_resident_owner(route)
                      ? protocol::TrainingStateResidencyStatus::implemented
                      : protocol::TrainingStateResidencyStatus::not_started,
    });
  }
  return detail::canonicalize_protocol_json(
      protocol::training_state_residency_json(rows, routes));
}

} // namespace

inline namespace application_internal {

/** PROTOCOL-001 capabilities_verb_evidence. Each route refuses when its target
 * identity is unobserved and otherwise publishes its executed evidence
 * (create-once, before the report) with the five-field result. */
[[nodiscard]] ExecutionResult capabilities_result(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::ExecutionConfiguration &execution,
    const ProducerInvocation &invocation) {
  auto observation = detail::observe_device_route(execution);
  if (!detail::target_identity_observed(observation,
                                        execution.target().device_id)) {
    // An unobserved target identity is the refusal's first predicate.
    if (auto refusal = detail::device_route_refusal(observation, execution)) {
      throw detail::CapabilityRefusalError(std::move(*refusal));
    }
    throw std::logic_error("an unobserved target identity must refuse");
  }
  observation.resident_forward_sequence = resident_owner_observation();
  return detail::capability_result(
      request, execution, observation,
      {
          .producer_identity_sha256 = cryptography::sha256_hex(
              detail::canonicalize_protocol_json(detail::producer_identity())),
          .producer_argv =
              {
                  std::string(engine_executable),
                  request.verb(),
                  "--request",
                  invocation.request_path,
                  "--report",
                  invocation.report_path,
              },
      });
}

} // namespace application_internal

} // namespace kamerton::hip::runner
