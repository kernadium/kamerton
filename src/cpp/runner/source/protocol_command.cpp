#include "kamerton/runner/protocol_command.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <string>
#include <utility>

// POSIX getopt_long declares symbols in glibc <bits/getopt_*.h>.
// Owner: CPP shared.
// NOLINTNEXTLINE(misc-include-cleaner)
#include <getopt.h>

#include "kamerton/contracts/protocol/content_identity.hpp"

namespace kamerton::runner {
namespace {

using contracts::protocol::json_fields::append;
using contracts::protocol::json_fields::text;

/** PROTOCOL-001's ordinary verbs, indexed by their command's enumerator. */
constexpr std::array<std::pair<std::string_view, ProtocolCommand>, 12U>
    protocol_commands{
        {
            {"capabilities", ProtocolCommand::capabilities},
            {"init", ProtocolCommand::initialize},
            {"forward", ProtocolCommand::forward},
            {"backward", ProtocolCommand::backward},
            {"backward-from-cache", ProtocolCommand::backward_from_cache},
            {"apply-optimizer", ProtocolCommand::apply_optimizer},
            {"train-step", ProtocolCommand::train_step},
            {"train", ProtocolCommand::train},
            {"inspect", ProtocolCommand::inspect},
            {"reset-neurons", ProtocolCommand::reset_neurons},
            {"dump-activations", ProtocolCommand::dump_activations},
            {"selftest", ProtocolCommand::selftest},
        },
};

[[nodiscard]] consteval bool verbs_follow_enumerator_order() {
  for (std::size_t index = 0U; index < protocol_commands.size(); ++index) {
    if (std::to_underlying(protocol_commands[index].second) != index) {
      return false;
    }
  }
  return protocol_commands.size() ==
         std::to_underlying(ProtocolCommand::selftest) + 1U;
}

static_assert(verbs_follow_enumerator_order());

} // namespace

std::optional<ProtocolCommand>
find_protocol_command(std::string_view verb) noexcept {
  for (const auto &[candidate, command] : protocol_commands) {
    if (candidate == verb) {
      return command;
    }
  }
  return std::nullopt;
}

std::string_view protocol_verb(ProtocolCommand command) {
  const auto index = std::to_underlying(command);
  if (index >= protocol_commands.size()) {
    throw RunnerError(RunnerErrorCode::unsupported_verb,
                      "dispatch route is outside the closed registry");
  }
  return protocol_commands[index].first;
}

std::optional<std::string_view>
protocol_exit_status(std::uint8_t exit_code) noexcept {
  constexpr std::array<std::string_view, 6U> values{
      "success",
      "failed",
      "usage_or_configuration_error",
      "non_finite",
      "io_or_format_error",
      "capability_refused",
  };
  if (exit_code >= values.size()) {
    return std::nullopt;
  }
  return values[exit_code];
}

void validate_protocol_failure(ProtocolFailureFields failure) {
  const bool unimplemented = failure.reason_code == "operation_not_implemented";
  const bool has_route =
      failure.reached_route != nullptr && failure.reached_route->has_value();
  if (failure.exit_code == 0U || failure.exit_code > 4U ||
      failure.reason_code.empty() || failure.message.empty() ||
      unimplemented != has_route ||
      (unimplemented &&
       (failure.exit_code != 1U || (*failure.reached_route)->empty()))) {
    throw RunnerError(
        RunnerErrorCode::invalid_operation_shape,
        "failure report violates the closed protocol error shape");
  }
}

contracts::protocol::detail::JsonValue
protocol_failure_error_json(ProtocolFailureFields failure) {
  contracts::protocol::detail::JsonObject record;
  append(record, "reason_code", text(failure.reason_code));
  append(record, "message", text(failure.message));
  if (failure.reached_route != nullptr && failure.reached_route->has_value()) {
    append(record, "reached_route", {.storage = **failure.reached_route});
  }
  return {.storage = std::move(record)};
}

std::vector<std::byte> serialize_engine_report(EngineReportFields fields) {
  namespace wire = contracts::protocol::detail;
  const auto status_name = protocol_exit_status(fields.exit_code);
  if (!status_name.has_value()) {
    throw RunnerError(RunnerErrorCode::invalid_operation_shape,
                      "ordinary result exit code is invalid");
  }
  const auto document =
      wire::parse_protocol_json(fields.request->canonical_json());
  const auto &envelope = wire::require_object(document, "request");
  const auto execution_bytes = wire::canonicalize_protocol_json(
      wire::required(envelope, "requested_execution", "request"));
  wire::JsonValue::Array input_json;
  for (const auto &input : fields.request->inputs()) {
    input_json.push_back(contracts::protocol::artifact_reference_json(input));
  }
  wire::JsonValue::Array output_json;
  for (const auto &output : fields.outputs) {
    output_json.push_back(
        contracts::protocol::artifact_reference_json(output.reference()));
  }
  wire::JsonObject provenance;
  append(provenance, "snapshots", {.storage = std::move(fields.snapshots)});
  append(provenance, "train_steps", {.storage = std::move(fields.train_steps)});
  append(provenance, "selftest", std::move(fields.selftest));
  append(provenance, "update_evidence", std::move(fields.update_evidence));
  append(provenance, "source_state_configuration_sha256",
         std::move(fields.source_state_configuration_sha256));
  wire::JsonObject report;
  append(report, "contract_id", {.storage = fields.request->contract_id()});
  append(report, "request_id", {.storage = fields.request->request_id()});
  append(report, "request_sha256", {.storage = fields.request->sha256()});
  append(report, "verb", {.storage = fields.request->verb()});
  append(report, "status", {.storage = std::string(*status_name)});
  append(report, "exit_code",
         {
             .storage =
                 wire::JsonNumber{
                     .lexeme = std::to_string(fields.exit_code),
                     .value = static_cast<double>(fields.exit_code),
                 },
         });
  append(report, "requested_execution",
         wire::parse_protocol_json(execution_bytes));
  append(report, "resolved_execution",
         wire::parse_protocol_json(execution_bytes));
  append(report, "inputs", {.storage = std::move(input_json)});
  append(report, "outputs", {.storage = std::move(output_json)});
  append(report, "refusal", std::move(fields.refusal));
  append(report, "error", std::move(fields.error));
  append(report, "capabilities", std::move(fields.capabilities));
  append(report, "provenance", {.storage = std::move(provenance)});
  return wire::canonicalize_protocol_json({.storage = std::move(report)});
}

namespace {

constexpr int request_option = 1000;
constexpr int report_option = 1001;
constexpr int session_option = 1002;
constexpr int refused_option = 1003;
constexpr int session_cli_argument_count = 5;
constexpr int ordinary_cli_argument_count = 6;
constexpr std::size_t maximum_batch_item_id_length = 128U;
constexpr std::size_t ordinary_argument_count = 5U;
constexpr std::string_view step_role_prefix = "step_";
constexpr std::size_t step_ordinal_digits = 8U;

constexpr std::array ordinary_options{
    option{
        .name = "request",
        .has_arg = required_argument,
        .flag = nullptr,
        .val = request_option,
    },
    option{
        .name = "report",
        .has_arg = required_argument,
        .flag = nullptr,
        .val = report_option,
    },
    option{.name = nullptr, .has_arg = 0, .flag = nullptr, .val = 0},
};

constexpr std::array session_options{
    option{
        .name = "session",
        .has_arg = no_argument,
        .flag = nullptr,
        .val = session_option,
    },
    option{
        .name = "report",
        .has_arg = required_argument,
        .flag = nullptr,
        .val = report_option,
    },
    // Refusal-only ambiguity guards, never public options: getopt_long would
    // otherwise broaden the original session CLI by accepting unique prefixes.
    option{
        .name = "session-",
        .has_arg = no_argument,
        .flag = nullptr,
        .val = refused_option,
    },
    option{
        .name = "report-",
        .has_arg = no_argument,
        .flag = nullptr,
        .val = refused_option,
    },
    option{.name = nullptr, .has_arg = 0, .flag = nullptr, .val = 0},
};

[[nodiscard]] bool
append_process_option(int selected, const char *option_argument,
                      std::vector<std::string_view> &arguments) {
  if (selected == session_option) {
    arguments.emplace_back("--session");
    return true;
  }
  if (option_argument == nullptr) {
    return false;
  }
  if (selected == request_option) {
    arguments.emplace_back("--request");
  } else if (selected == report_option) {
    arguments.emplace_back("--report");
  } else if (selected != 1) {
    return false;
  }
  arguments.emplace_back(option_argument);
  return true;
}

[[nodiscard]] bool valid_item_id_character(unsigned char character) noexcept {
  const bool letter = (character >= 'a' && character <= 'z') ||
                      (character >= 'A' && character <= 'Z');
  const bool digit = character >= '0' && character <= '9';
  const bool separator = character == '.' || character == '_' ||
                         character == ':' || character == '-';
  return letter || digit || separator;
}

struct ParsedStepRole final {
  std::uint32_t ordinal;
  std::string_view source;
};

/** PROTOCOL-001 train_input_roles.train_step_roles: exactly
 * ^step_[0-9]{8}_(input|target)$, the eight digits a zero-based ordinal. */
[[nodiscard]] std::optional<ParsedStepRole>
parse_step_role_token(std::string_view role,
                      const TrainStepRoleMessages &messages) {
  if (!role.starts_with(step_role_prefix)) {
    return std::nullopt;
  }
  const std::string_view rest = role.substr(step_role_prefix.size());
  const std::string_view digits = rest.substr(0U, step_ordinal_digits);
  if (rest.size() <= step_ordinal_digits || rest[step_ordinal_digits] != '_' ||
      !std::ranges::all_of(digits, [](char character) noexcept {
        return character >= '0' && character <= '9';
      })) {
    throw RunnerError(RunnerErrorCode::invalid_operation_shape,
                      messages.invalid_digits);
  }
  const std::string_view source = rest.substr(step_ordinal_digits + 1U);
  if (source != "input" && source != "target") {
    throw RunnerError(RunnerErrorCode::invalid_operation_shape,
                      messages.invalid_suffix);
  }
  std::uint32_t ordinal = 0U;
  for (const char character : digits) {
    ordinal = (ordinal * 10U) + static_cast<std::uint32_t>(character - '0');
  }
  return ParsedStepRole{.ordinal = ordinal, .source = source};
}

} // namespace

std::optional<ParsedProcessArguments>
parse_process_arguments(int argument_count, char *const *argument_values) {
  if ((argument_count != session_cli_argument_count &&
       argument_count != ordinary_cli_argument_count) ||
      argument_values == nullptr || *argument_values == nullptr) {
    return std::nullopt;
  }
  const auto *options = argument_count == session_cli_argument_count
                            ? session_options.data()
                            : ordinary_options.data();
  ParsedProcessArguments parsed{
      .executable = *argument_values,
      .arguments = {},
  };
  // libc consumes the count/argv boundary. Leading '-' returns positional
  // arguments in place, preserving the protocol's verb/request/report order.
  optind = 0;
  opterr = 0;
  for (;;) {
    const int selected =
        ::getopt_long(argument_count, argument_values, "-", options, nullptr);
    if (selected == -1) {
      return parsed;
    }
    if (!append_process_option(selected, optarg, parsed.arguments)) {
      return std::nullopt;
    }
  }
}

bool is_canonical_batch_item_id(std::string_view value) noexcept {
  return !value.empty() && value.size() <= maximum_batch_item_id_length &&
         std::ranges::all_of(value, valid_item_id_character);
}

bool is_ordinary_process_arguments(
    std::span<const std::string_view> arguments) noexcept {
  return arguments.size() == ordinary_argument_count &&
         arguments[1U] == "--request" && arguments[3U] == "--report";
}

OrdinaryProcessRequest
open_ordinary_process_request(std::span<const std::string_view> arguments,
                              std::uint64_t maximum_control_bytes) {
  if (!is_ordinary_process_arguments(arguments)) {
    throw RunnerError(RunnerErrorCode::invalid_request_schema,
                      "ordinary process requires --request and --report paths");
  }
  auto request_path =
      std::filesystem::absolute(arguments[2U]).lexically_normal();
  auto report_path =
      std::filesystem::absolute(arguments[4U]).lexically_normal();
  auto request = contracts::protocol::parse_request(
      artifacts::read_bounded_file(request_path, maximum_control_bytes));
  artifacts::PublicationPlan plan(
      request, {
                   .request_directory = request_path.parent_path(),
                   .report_destination = report_path,
               });
  return {
      .request_path = std::move(request_path),
      .report_path = std::move(report_path),
      .request = std::move(request),
      .plan = std::move(plan),
  };
}

std::optional<std::string_view>
train_step_source_role(std::string_view role,
                       const TrainStepRoleMessages &messages) {
  const auto parsed = parse_step_role_token(role, messages);
  return parsed ? std::optional{parsed->source} : std::nullopt;
}

/** Every step pair, numerically ordered, contiguous from 00000000 and
 * complete, independent of the physical request order (PROTOCOL-001
 * train_input_roles.ordering). Artifact names are already unique. */
std::vector<OrderedTrainStep>
parse_ordered_train_steps(const contracts::protocol::RunnerRequest &request,
                          const TrainStepRoleMessages &messages,
                          void (*validate_step_input)(
                              const contracts::protocol::ArtifactReference &)) {
  std::vector<std::pair<ParsedStepRole, std::string_view>> roles;
  for (const auto &input : request.inputs()) {
    if (const auto parsed = parse_step_role_token(input.name(), messages)) {
      if (validate_step_input != nullptr) {
        validate_step_input(input);
      }
      roles.emplace_back(*parsed, input.name());
    }
  }
  if (roles.empty()) {
    throw RunnerError(RunnerErrorCode::invalid_operation_shape,
                      messages.empty_steps);
  }
  std::ranges::sort(roles, {}, [](const auto &entry) {
    return std::pair{entry.first.ordinal, entry.first.source != "input"};
  });
  if (roles.size() % 2U != 0U) {
    throw RunnerError(RunnerErrorCode::invalid_operation_shape,
                      messages.incomplete_pair);
  }
  std::vector<OrderedTrainStep> steps;
  for (std::size_t index = 0U; index < roles.size(); index += 2U) {
    const auto &[input_role, input_name] = roles[index];
    const auto &[target_role, target_name] = roles[index + 1U];
    const auto expected = static_cast<std::uint32_t>(steps.size());
    if (input_role.ordinal != expected || target_role.ordinal != expected ||
        input_role.source != "input" || target_role.source != "target") {
      throw RunnerError(RunnerErrorCode::invalid_operation_shape,
                        messages.noncontiguous);
    }
    steps.push_back({
        .ordinal = std::string(
            input_name.substr(step_role_prefix.size(), step_ordinal_digits)),
        .input_role = std::string(input_name),
        .target_role = std::string(target_name),
    });
  }
  return steps;
}

std::optional<AdmittedParameterProducer> admit_parameter_producer_inputs(
    std::span<const artifacts::ArtifactPayload> inputs,
    bool consumes_training_state,
    contracts::protocol::detail::JsonValue (*read_report)(
        const artifacts::ArtifactPayload &, std::span<const std::string_view>),
    void (*refuse_identity)(std::string_view)) {
  namespace wire = contracts::protocol::detail;
  const auto find = [&](std::string_view role) {
    return std::ranges::find_if(inputs, [role](const auto &input) {
      return input.reference().name() == role;
    });
  };
  const auto producer = find("parameter_state_report");
  const auto reset = find("last_reset_event");
  if (producer == inputs.end()) {
    if (reset != inputs.end()) {
      constexpr std::string_view orphan_reset_message =
          "a reset event cannot replace its producer report";
      refuse_identity(orphan_reset_message);
      throw RunnerError(RunnerErrorCode::invalid_artifact,
                        orphan_reset_message);
    }
    return std::nullopt;
  }
  constexpr auto verbs = std::to_array<std::string_view>({
      "apply-optimizer",
      "train-step",
      "train",
      "reset-neurons",
  });
  contracts::protocol::detail::JsonValue document =
      read_report(*producer, verbs);
  const auto &report = wire::require_object(document, "parameter producer");
  const bool reset_producer =
      wire::require_string(
          wire::required(report, "verb", "parameter authority"), "verb") ==
      "reset-neurons";
  const artifacts::ArtifactPayload *reset_payload =
      reset == inputs.end() ? nullptr : &*reset;
  if ((reset_producer && reset_payload == nullptr) ||
      (!consumes_training_state && !reset_producer &&
       reset_payload != nullptr)) {
    constexpr std::string_view mismatched_reset_message =
        "reset event presence differs from the named producer";
    refuse_identity(mismatched_reset_message);
    throw RunnerError(RunnerErrorCode::invalid_artifact,
                      mismatched_reset_message);
  }
  return AdmittedParameterProducer{
      .document = std::move(document),
      .reset_payload = reset_payload,
      .reset_producer = reset_producer,
  };
}

} // namespace kamerton::runner
