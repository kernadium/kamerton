#include "application/application_internal.hpp"
#include "capability/capability_route.hpp"
#include "runner_internal.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "kamerton/runner/protocol_command.hpp"

namespace kamerton::hip::runner::detail {

std::optional<std::string_view>
protocol_exit_status(std::uint8_t exit_code) noexcept {
  return ::kamerton::runner::protocol_exit_status(exit_code);
}

} // namespace kamerton::hip::runner::detail

namespace kamerton::hip::runner::inline application_internal {

std::string status(std::uint8_t exit_code) {
  const auto resolved = detail::protocol_exit_status(exit_code);
  if (!resolved.has_value()) {
    throw RunnerError(RunnerErrorCode::invalid_operation_shape,
                      "ordinary result exit code is invalid");
  }
  return std::string(*resolved);
}

ExecutionResult
report_result(const ::kamerton::contracts::protocol::RunnerRequest &request,
              std::vector<::kamerton::artifacts::ArtifactPayload> outputs,
              ReportOutcome outcome, JsonValue::Array snapshots,
              StateProvenance state) {
  auto report_bytes = ::kamerton::runner::serialize_engine_report({
      .request = &request,
      .outputs = outputs,
      .exit_code = outcome.exit_code,
      .refusal = std::move(outcome.refusal),
      .error = std::move(outcome.error),
      .capabilities = std::move(outcome.capabilities),
      .snapshots = std::move(snapshots),
      .train_steps = std::move(state.train_steps),
      .selftest = std::move(state.selftest),
      .update_evidence = std::move(state.update_evidence),
      .source_state_configuration_sha256 =
          std::move(state.source_state_configuration_sha256),
  });
  return ExecutionResult(outcome.exit_code, std::move(report_bytes),
                         std::move(outputs));
}

ExecutionResult
result(const ::kamerton::contracts::protocol::RunnerRequest &request,
       std::vector<::kamerton::artifacts::ArtifactPayload> outputs,
       const std::optional<ProtocolFailure> &failure,
       JsonValue::Array snapshots, StateProvenance state) {
  ReportOutcome outcome;
  if (failure.has_value()) {
    outcome.exit_code = failure->exit_code;
    outcome.error = ::kamerton::runner::protocol_failure_error_json({
        .exit_code = failure->exit_code,
        .reason_code = failure->reason_code,
        .message = failure->message,
        .reached_route = &failure->reached_route,
    });
  }
  return report_result(request, std::move(outputs), std::move(outcome),
                       std::move(snapshots), std::move(state));
}

ExecutionResult completed_train_result(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    detail::TrainArtifacts trained) {
  auto completed = result(
      request, std::move(trained.outputs), std::nullopt, {},
      {
          .update_evidence = std::move(trained.update_evidence),
          .source_state_configuration_sha256 =
              {.storage = std::move(trained.source_configuration_sha256)},
          .train_steps = std::move(trained.train_steps),
      });
  detail::authenticate_report(request, completed);
  return completed;
}

ExecutionResult completed_reset_result(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    detail::ResetArtifacts reset) {
  auto completed =
      result(request, std::move(reset.outputs), std::nullopt, {},
             {
                 .update_evidence = {.storage = nullptr},
                 .source_state_configuration_sha256 =
                     {.storage = std::move(reset.source_configuration_sha256)},
                 .train_steps = {},
             });
  detail::authenticate_report(request, completed);
  return completed;
}

} // namespace kamerton::hip::runner::inline application_internal

namespace kamerton::hip::runner::detail {
namespace {

[[noreturn]] void mismatch(std::string_view message) {
  throw RunnerError(RunnerErrorCode::output_set_mismatch, message);
}

[[nodiscard]] std::uint8_t report_exit_code(const JsonValue &value) {
  const auto *number = std::get_if<JsonNumber>(&value.storage);
  if (number == nullptr || !std::isfinite(number->value) ||
      number->value < 0.0 || number->value > 255.0 ||
      number->value !=
          static_cast<double>(static_cast<std::uint8_t>(number->value))) {
    mismatch("report exit_code must be a closed integer exit code");
  }
  return static_cast<std::uint8_t>(number->value);
}

[[nodiscard]] std::string_view expected_status(std::uint8_t exit_code) {
  const auto resolved = protocol_exit_status(exit_code);
  if (!resolved.has_value()) {
    mismatch("report exit_code is outside the closed protocol taxonomy");
  }
  return *resolved;
}

void validate_outcome_fields(const JsonObject &report,
                             std::string_view report_verb,
                             std::uint8_t exit_code) {
  const bool refusal_is_null = is_null(required(report, "refusal", "report"));
  const bool error_is_null = is_null(required(report, "error", "report"));
  const bool capabilities_is_null =
      is_null(required(report, "capabilities", "report"));
  const bool expects_refusal = exit_code == 5U;
  const bool expects_error = exit_code != 0U && exit_code != 5U;
  const bool valid_primary =
      refusal_is_null == !expects_refusal && error_is_null == !expects_error;
  const bool expects_capabilities =
      exit_code == 0U && report_verb == "capabilities";
  const bool valid_capabilities = capabilities_is_null == !expects_capabilities;
  if (!valid_primary || !valid_capabilities) {
    mismatch("report payload does not match its outcome classification");
  }
  if (expects_refusal) {
    validate_capability_refusal(required(report, "refusal", "report"));
  }
  if (expects_capabilities) {
    static_cast<void>(require_object(required(report, "capabilities", "report"),
                                     "capabilities"));
  }
  if (expects_error) {
    const auto &error =
        require_object(required(report, "error", "report"), "error");
    const auto &reason =
        require_string(required(error, "reason_code", "error"), "reason_code");
    const auto &message =
        require_string(required(error, "message", "error"), "message");
    if (reason.empty() || message.empty()) {
      mismatch("error text must be nonempty");
    }
    if (reason == "operation_not_implemented") {
      constexpr std::array fields{
          std::string_view{"reason_code"},
          std::string_view{"message"},
          std::string_view{"reached_route"},
      };
      require_exact_fields(error, fields, "error");
      if (exit_code != 1U ||
          require_string(required(error, "reached_route", "error"),
                         "reached_route")
              .empty()) {
        mismatch(
            "unimplemented operation requires a reached route and failed exit");
      }
    } else {
      constexpr std::array fields{
          std::string_view{"reason_code"},
          std::string_view{"message"},
      };
      require_exact_fields(error, fields, "error");
    }
  }
}

} // namespace

std::uint8_t validate_report_outcome(const JsonObject &report) {
  const auto exit_code =
      report_exit_code(required(report, "exit_code", "report"));
  if (require_string(required(report, "status", "report"), "status") !=
      expected_status(exit_code)) {
    mismatch(
        "report identity or exit classification does not match its request");
  }
  validate_outcome_fields(
      report, require_string(required(report, "verb", "report"), "verb"),
      exit_code);
  if (exit_code != 0U &&
      !require_array(required(report, "outputs", "report"), "outputs")
           .empty()) {
    mismatch("failed reports cannot publish output artifacts");
  }
  return exit_code;
}

} // namespace kamerton::hip::runner::detail
