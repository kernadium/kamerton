#include "kamerton/runner/request_validation.hpp"

#include <exception>
#include <set>
#include <string_view>

#include "kamerton/contracts/protocol/json.hpp"
#include "kamerton/runner/protocol_command.hpp"
#include "kamerton/runner/runner_error.hpp"

namespace kamerton::runner {
namespace {

namespace protocol = contracts::protocol;
namespace wire = protocol::detail;

[[noreturn]] void fail(RunnerErrorCode code, std::string_view message) {
  throw RunnerError(code, message);
}

template <typename Descriptor>
[[nodiscard]] bool
has_canonical_descriptor_fields(const Descriptor &item) noexcept {
  return wire::is_artifact_name(item.name()) &&
         wire::is_contract_id(item.contract_id()) &&
         wire::is_media_type(item.media_type()) &&
         wire::is_declared_path(item.path());
}

[[nodiscard]] bool has_canonical_input_identity(
    const protocol::ArtifactReference &input) noexcept {
  return has_canonical_descriptor_fields(input) &&
         wire::is_canonical_positive_u64(input.byte_count()) &&
         wire::is_lower_sha256(input.sha256());
}

struct UniqueDeclarationMessages final {
  std::string_view invalid;
  std::string_view duplicate;
};

template <typename Declarations, typename CanonicalPredicate>
void validate_unique_declarations(const Declarations &declarations,
                                  const CanonicalPredicate &is_canonical,
                                  const UniqueDeclarationMessages &messages) {
  std::set<std::string_view> names;
  for (const auto &entry : declarations) {
    if (!is_canonical(entry)) {
      fail(RunnerErrorCode::invalid_artifact, messages.invalid);
    }
    if (!names.insert(entry.name()).second) {
      fail(RunnerErrorCode::invalid_artifact, messages.duplicate);
    }
  }
}

[[nodiscard]] bool
has_capabilities_shape(const protocol::RunnerRequest &request) {
  const auto outputs = request.expected_outputs();
  return request.configuration_json() == "{}" && request.inputs().empty() &&
         outputs.size() == 1U &&
         outputs.front().name() == "capability_evidence" &&
         outputs.front().contract_id() ==
             protocol::engine_protocol_contract_id &&
         outputs.front().media_type() == "application/json";
}

} // namespace

ProtocolCommand validate_request_envelope_and_artifacts(
    const protocol::RunnerRequest &request) {
  const auto command = find_protocol_command(request.verb());
  if (!command.has_value()) {
    fail(RunnerErrorCode::unsupported_verb,
         "verb is outside the frozen ordinary-operation denominator");
  }
  if (request.contract_id() != protocol::engine_protocol_contract_id) {
    fail(RunnerErrorCode::unsupported_protocol,
         "request contract identity is unsupported");
  }
  if (!wire::is_request_id(request.request_id())) {
    fail(RunnerErrorCode::noncanonical_request_id,
         "request_id is outside the canonical identifier grammar");
  }
  if (!wire::is_declared_path(request.output_directory())) {
    fail(RunnerErrorCode::invalid_artifact,
         "output_directory is not a declared path");
  }
  if (!request.configuration_is_object()) {
    fail(RunnerErrorCode::invalid_operation_shape,
         "configuration must be a JSON object");
  }
  if (request.allow_substitution()) {
    fail(RunnerErrorCode::substitution_not_allowed,
         "this implementation does not permit execution substitution");
  }
  validate_unique_declarations(
      request.inputs(), has_canonical_input_identity,
      {
          .invalid = "input artifact identity is not canonical",
          .duplicate = "input artifact names must be unique",
      });
  validate_unique_declarations(
      request.expected_outputs(),
      [](const protocol::OutputDeclaration &output) noexcept {
        return has_canonical_descriptor_fields(output);
      },
      {
          .invalid = "output artifact identity is not canonical",
          .duplicate = "output artifact names must be unique",
      });
  return *command;
}

void validate_request_verb_shape(const protocol::RunnerRequest &request,
                                 ProtocolCommand command) {
  if (command == ProtocolCommand::capabilities &&
      !has_capabilities_shape(request)) {
    fail(RunnerErrorCode::invalid_operation_shape,
         "capabilities request has an invalid operation shape");
  }
  if (command == ProtocolCommand::selftest &&
      (request.configuration_json() != "{}" || !request.inputs().empty() ||
       !request.expected_outputs().empty())) {
    fail(RunnerErrorCode::invalid_operation_shape,
         "selftest request has an invalid operation shape");
  }
}

namespace detail {

bool is_output_commit_failure() noexcept {
  const std::exception_ptr active = std::current_exception();
  if (!active) {
    return false;
  }
  try {
    std::rethrow_exception(active);
  } catch (const artifacts::ArtifactError &error) {
    return error.code() == artifacts::ArtifactErrorCode::output_commit_failed;
  } catch (const RunnerError &error) {
    return error.code() == RunnerErrorCode::output_commit_failed;
  } catch (const std::exception &) {
    return false;
  }
}

int ordinary_process_exception_exit_code() noexcept {
  const std::exception_ptr active = std::current_exception();
  if (!active) {
    return 4;
  }
  try {
    std::rethrow_exception(active);
  } catch (const contracts::protocol::ProtocolError &error) {
    return error.code() == contracts::protocol::ProtocolErrorCode::
                               invalid_request_schema
               ? 2
               : 4;
  } catch (const artifacts::ArtifactError &error) {
    return error.code() == artifacts::ArtifactErrorCode::invalid_artifact ? 2
                                                                          : 4;
  } catch (const RunnerError &error) {
    return (error.code() == RunnerErrorCode::invalid_request_schema ||
            error.code() == RunnerErrorCode::invalid_artifact)
               ? 2
               : 4;
  } catch (const std::exception &) {
    return 4;
  }
}

} // namespace detail

} // namespace kamerton::runner
