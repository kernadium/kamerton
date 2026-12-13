#include "application_internal.hpp"

#include <optional>
#include <span>
#include <utility>

#include "kamerton/cryptography/sha256.hpp"
#include "kamerton/hip/runner/initialization.hpp"

namespace kamerton::hip::runner {

configuration::AdmittedConfiguration detail::admit_configuration(
    const ::kamerton::contracts::protocol::RunnerRequest &request) {
  const auto bytes = std::as_bytes(std::span(request.configuration_json()));
  auto admitted =
      configuration::validate_configuration(configuration::parse_configuration(
          bytes, bytes.size(), cryptography::sha256_hex(bytes)));
  const auto request_document =
      detail::parse_protocol_json(request.canonical_json());
  const auto &request_object =
      detail::require_object(request_document, "request");
  const auto configuration_document = detail::parse_protocol_json(bytes);
  const auto &configuration_object =
      detail::require_object(configuration_document, "configuration");
  if (detail::canonicalize_protocol_json(detail::required(
          configuration_object, "execution_configuration", "configuration")) !=
      detail::canonicalize_protocol_json(
          detail::required(request_object, "requested_execution", "request"))) {
    throw RunnerError(
        RunnerErrorCode::invalid_execution,
        "configuration execution differs from requested execution");
  }
  return admitted;
}

inline namespace application_internal {

[[nodiscard]] ExecutionResult initialize_request(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs) {
  return result(request,
                ::kamerton::runner::initialization::execute_initialization<
                    configuration::parse_initialization_input>(
                    request, configuration, inputs,
                    [](const auto &admitted, const auto &seed,
                       const auto &parameters, auto state_path) {
                      return create_initialization_artifacts(
                          admitted, seed, parameters, std::move(state_path));
                    }),
                std::nullopt);
}

} // namespace application_internal

} // namespace kamerton::hip::runner
