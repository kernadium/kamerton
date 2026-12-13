#pragma once

#include <cstdint>
#include <exception>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "kamerton/artifacts/error.hpp"
#include "kamerton/artifacts/filesystem.hpp"
#include "kamerton/contracts/protocol/error.hpp"
#include "kamerton/contracts/protocol/json.hpp"
#include "kamerton/runner/runner_error.hpp"

namespace kamerton::runner {

/** The twelve PROTOCOL-001 ordinary commands, in the protocol's verb order.
 * A command's wire identity is its verb; enumerator values are never
 * persisted or serialized. */
enum class ProtocolCommand : std::uint8_t {
  capabilities,
  initialize,
  forward,
  backward,
  backward_from_cache,
  apply_optimizer,
  train_step,
  train,
  inspect,
  reset_neurons,
  dump_activations,
  selftest,
};

/** The command a request verb names, or nothing outside the twelve. */
[[nodiscard]] std::optional<ProtocolCommand>
find_protocol_command(std::string_view verb) noexcept;

/** The verb that names `command`. */
[[nodiscard]] std::string_view protocol_verb(ProtocolCommand command);

/** One engine's command table: the engine-owned route of every command.
 * Routes may serve several commands. The engine builds its table in its own
 * entry point and passes it to route_protocol_command; the family owns no
 * route, admission or result. */
template <typename Route> struct ProtocolCommandRoutes final {
  Route *capabilities;
  Route *initialize;
  Route *forward;
  Route *backward;
  Route *backward_from_cache;
  Route *apply_optimizer;
  Route *train_step;
  Route *train;
  Route *inspect;
  Route *reset_neurons;
  Route *dump_activations;
  Route *selftest;

  /** The engine route of `command`; nothing outside the twelve commands. */
  [[nodiscard]] Route *route(ProtocolCommand command) const noexcept {
    switch (command) {
    case ProtocolCommand::capabilities:
      return capabilities;
    case ProtocolCommand::initialize:
      return initialize;
    case ProtocolCommand::forward:
      return forward;
    case ProtocolCommand::backward:
      return backward;
    case ProtocolCommand::backward_from_cache:
      return backward_from_cache;
    case ProtocolCommand::apply_optimizer:
      return apply_optimizer;
    case ProtocolCommand::train_step:
      return train_step;
    case ProtocolCommand::train:
      return train;
    case ProtocolCommand::inspect:
      return inspect;
    case ProtocolCommand::reset_neurons:
      return reset_neurons;
    case ProtocolCommand::dump_activations:
      return dump_activations;
    case ProtocolCommand::selftest:
      return selftest;
    }
    return nullptr;
  }
};

/** Run the engine's own route for `command` with the engine's arguments. A
 * command without a route is refused as outside the closed registry. */
template <typename Route, typename... Arguments>
decltype(auto)
route_protocol_command(ProtocolCommand command,
                       const ProtocolCommandRoutes<Route> &routes,
                       Arguments &&...arguments) {
  Route *const route = routes.route(command);
  if (route == nullptr) {
    throw RunnerError(RunnerErrorCode::unsupported_verb,
                      "dispatch route is outside the closed registry");
  }
  return route(std::forward<Arguments>(arguments)...);
}

struct ParsedProcessArguments final {
  std::string_view executable;
  std::vector<std::string_view> arguments;
};

/** Parse the exact PROTOCOL-001 ordinary (`--request`/`--report`) or session
 * (`--session`/`--report`) CLI argv through getopt_long without prefix
 * broadening, returning nothing for usage refusal (exit 2). */
[[nodiscard]] std::optional<ParsedProcessArguments>
parse_process_arguments(int argument_count, char *const *argument_values);

/** Parse the CLI argv once and invoke the engine's process entry point,
 * mapping pre-admission std::exception failures without an authenticated
 * report path to PROTOCOL-001 exit 4. */
template <typename RunProcess>
[[nodiscard]] int run_main_process(int argument_count,
                                   char *const *argument_values,
                                   RunProcess &&run_process) {
  try {
    const auto parsed =
        parse_process_arguments(argument_count, argument_values);
    if (!parsed.has_value()) {
      return 2;
    }
    return std::forward<RunProcess>(run_process)(
        parsed->executable,
        std::span<const std::string_view>(parsed->arguments));
  } catch (const std::exception &) {
    return 4;
  }
}

/** Map a closed PROTOCOL-001 exit code (0..5) to its wire status string. */
[[nodiscard]] std::optional<std::string_view>
protocol_exit_status(std::uint8_t exit_code) noexcept;

struct ProtocolFailureFields final {
  std::uint8_t exit_code = 1U;
  std::string_view reason_code;
  std::string_view message;
  const std::optional<std::string> *reached_route = nullptr;
};

/** Validate an exit 1..4 protocol failure shape, including reached_route
 * presence iff reason_code is operation_not_implemented. */
void validate_protocol_failure(ProtocolFailureFields failure);

/** Project a validated exit 1..4 protocol failure to its JSON error object. */
[[nodiscard]] contracts::protocol::detail::JsonValue
protocol_failure_error_json(ProtocolFailureFields failure);

struct EngineReportFields final {
  const contracts::protocol::RunnerRequest *request;
  std::span<const artifacts::ArtifactPayload> outputs;
  std::uint8_t exit_code = 0U;
  contracts::protocol::detail::JsonValue refusal{.storage = nullptr};
  contracts::protocol::detail::JsonValue error{.storage = nullptr};
  contracts::protocol::detail::JsonValue capabilities{.storage = nullptr};
  contracts::protocol::detail::JsonValue::Array snapshots;
  contracts::protocol::detail::JsonValue::Array train_steps;
  contracts::protocol::detail::JsonValue selftest{.storage = nullptr};
  contracts::protocol::detail::JsonValue update_evidence{.storage = nullptr};
  contracts::protocol::detail::JsonValue source_state_configuration_sha256{
      .storage = nullptr,
  };
};

/** Serialize a complete 14-field PROTOCOL-001 engine report to RFC 8785
 * canonical JSON bytes. */
[[nodiscard]] std::vector<std::byte>
serialize_engine_report(EngineReportFields fields);

/** Whether `value` is a nonempty ASCII batch-item identifier of at most 128
 * letters, digits or `._:-` separators. */
[[nodiscard]] bool is_canonical_batch_item_id(std::string_view value) noexcept;

/** Whether `arguments` has the five-element `<verb> --request <path> --report
 * <path>` ordinary CLI shape produced by `parse_process_arguments`. */
[[nodiscard]] bool is_ordinary_process_arguments(
    std::span<const std::string_view> arguments) noexcept;

/** Resolved request/report paths, parsed PROTOCOL-001 request envelope and
 * publication plan for one ordinary CLI invocation. */
struct OrdinaryProcessRequest final {
  std::filesystem::path request_path;
  std::filesystem::path report_path;
  contracts::protocol::RunnerRequest request;
  artifacts::PublicationPlan plan;
};

/** Open and parse one ordinary CLI request file and construct its publication
 * plan. Requires `is_ordinary_process_arguments(arguments)` (refuses otherwise
 * with `RunnerErrorCode::invalid_request_schema`). */
[[nodiscard]] OrdinaryProcessRequest
open_ordinary_process_request(std::span<const std::string_view> arguments,
                              std::uint64_t maximum_control_bytes);

namespace detail {

/** Whether the active exception is an output-commit publication failure. */
[[nodiscard]] bool is_output_commit_failure() noexcept;

/** Map the active ordinary-process std::exception to PROTOCOL-001 exit 2 or 4.
 */
[[nodiscard]] int ordinary_process_exception_exit_code() noexcept;

} // namespace detail

/** Execute and publish one ordinary CLI request with report-last rollback
 * handling and PROTOCOL-001 exit-code translation. */
template <typename Execute, typename Publish, typename FailureResult>
[[nodiscard]] int
run_ordinary_process(std::span<const std::string_view> arguments,
                     std::uint64_t maximum_control_bytes,
                     const Execute &execute, const Publish &publish,
                     const FailureResult &failure_result) {
  if (!is_ordinary_process_arguments(arguments)) {
    return 2;
  }
  try {
    const auto opened =
        open_ordinary_process_request(arguments, maximum_control_bytes);
    const auto result = execute(opened);
    artifacts::FilesystemArtifactWriter writer;
    try {
      static_cast<void>(publish(opened.plan, result, writer));
    } catch (const std::exception &error) {
      if (!detail::is_output_commit_failure()) {
        throw;
      }
      const auto failed = failure_result(opened.request, error.what());
      static_cast<void>(publish(opened.plan, failed, writer));
      return static_cast<int>(failed.exit_code());
    }
    return static_cast<int>(result.exit_code());
  } catch (const std::exception &) {
    return detail::ordinary_process_exception_exit_code();
  }
}

/** One validated PROTOCOL-001 multi-step `train` pair (`step_NNNNNNNN_input`
 * and `step_NNNNNNNN_target`) in contiguous ascending ordinal order. */
struct OrderedTrainStep final {
  std::string ordinal;
  std::string input_role;
  std::string target_role;
};

/** Engine-specific diagnostic messages for PROTOCOL-001 `train` step-role
 * grammar and contiguous-pair validation failures. */
struct TrainStepRoleMessages final {
  std::string_view invalid_digits;
  std::string_view invalid_suffix;
  std::string_view empty_steps;
  std::string_view incomplete_pair;
  std::string_view noncontiguous;
};

/** Return `"input"` or `"target"` when `role` starts with `step_` and matches
 * `^step_[0-9]{8}_(input|target)$`, nothing when `role` is not a `step_` role,
 * or throw `RunnerError(invalid_operation_shape)` for malformed `step_` roles.
 */
[[nodiscard]] std::optional<std::string_view>
train_step_source_role(std::string_view role,
                       const TrainStepRoleMessages &messages);

/** Parse, optionally validate via `validate_step_input`, sort, and verify a
 * nonempty contiguous zero-based sequence of complete `step_NNNNNNNN` input and
 * target pairs (`PROTOCOL-001` `train_input_roles.ordering`). */
[[nodiscard]] std::vector<OrderedTrainStep> parse_ordered_train_steps(
    const contracts::protocol::RunnerRequest &request,
    const TrainStepRoleMessages &messages,
    void (*validate_step_input)(
        const contracts::protocol::ArtifactReference &) = nullptr);

/** Admitted `parameter_state_report` JSON document, optional `last_reset_event`
 * payload pointer into `inputs`, and whether the producer verb was
 * `reset-neurons`. */
struct AdmittedParameterProducer final {
  contracts::protocol::detail::JsonValue document;
  const artifacts::ArtifactPayload *reset_payload = nullptr;
  bool reset_producer = false;
};

/** Admit optional `parameter_state_report` and `last_reset_event` inputs for a
 * graph or training-state consumer, enforcing reset-event presence rules and
 * failing closed if `refuse_identity` returns without throwing. */
[[nodiscard]] std::optional<AdmittedParameterProducer>
admit_parameter_producer_inputs(
    std::span<const artifacts::ArtifactPayload> inputs,
    bool consumes_training_state,
    contracts::protocol::detail::JsonValue (*read_report)(
        const artifacts::ArtifactPayload &, std::span<const std::string_view>),
    void (*refuse_identity)(std::string_view));

/** Shared ordinary/session prepared forward-sequence owner: enforces one
 * RUN/prefix/retirement lifecycle across engines while each engine supplies
 * only its device step execution and final output publication. */
template <typename Result, typename FinalOutput, typename ErrorType,
          auto InvalidShapeCode>
class PreparedForwardSequenceOwner {
public:
  virtual ~PreparedForwardSequenceOwner() = default;
  PreparedForwardSequenceOwner(const PreparedForwardSequenceOwner &) = delete;
  PreparedForwardSequenceOwner &
  operator=(const PreparedForwardSequenceOwner &) = delete;
  PreparedForwardSequenceOwner(PreparedForwardSequenceOwner &&) = delete;
  PreparedForwardSequenceOwner &
  operator=(PreparedForwardSequenceOwner &&) = delete;

  void run(std::uint32_t count) {
    if (terminal_ || count == 0U || count > limit_ - completed_) {
      terminal_ = true;
      throw ErrorType(
          InvalidShapeCode,
          "forward sequence requires a live nonempty remaining prefix");
    }
    try {
      for (std::uint32_t index = 0U; index < count; ++index) {
        final_.emplace(run_step(completed_));
        ++completed_;
      }
    } catch (...) {
      terminal_ = true;
      throw;
    }
  }

  [[nodiscard]] Result finish() {
    if (completed_ != limit_) {
      throw ErrorType(
          InvalidShapeCode,
          "forward sequence publication requires its complete live prefix");
    }
    return finish_completed_prefix();
  }

  [[nodiscard]] Result finish_completed_prefix() {
    if (terminal_ || completed_ == 0U || completed_ > limit_ ||
        !final_.has_value()) {
      throw ErrorType(
          InvalidShapeCode,
          "forward sequence publication requires its complete live prefix");
    }
    terminal_ = true;
    return publish_final_output(*final_);
  }

  [[nodiscard]] Result finish_all() {
    run(limit_);
    return finish();
  }

  [[nodiscard]] std::uint32_t work_limit() const noexcept { return limit_; }
  [[nodiscard]] std::uint64_t completed_work() const noexcept {
    return completed_;
  }

protected:
  explicit PreparedForwardSequenceOwner(std::uint32_t limit) noexcept
      : limit_(limit) {}

  [[nodiscard]] virtual FinalOutput run_step(std::uint64_t step_index) = 0;
  [[nodiscard]] virtual Result
  publish_final_output(const FinalOutput &final_output) = 0;

private:
  std::uint32_t limit_ = 0U;
  std::uint64_t completed_ = 0U;
  bool terminal_ = false;
  std::optional<FinalOutput> final_;
};

/** Assemble the canonical PROTOCOL-001 `capabilities.topology` JSON object
 * from a caller-supplied slot builder indexed over the nine topology facts. */
template <typename SlotBuilder>
[[nodiscard]] contracts::protocol::detail::JsonValue
compose_capability_topology(const SlotBuilder &slot) {
  using contracts::protocol::detail::JsonObject;
  using contracts::protocol::detail::JsonValue;
  using contracts::protocol::json_fields::append;
  const auto cache_level = [&](std::size_t first_index) {
    JsonObject level;
    append(level, "capacity", slot(first_index));
    append(level, "line_size", slot(first_index + 1U));
    return JsonValue{.storage = std::move(level)};
  };
  JsonObject hierarchy;
  append(hierarchy, "l1", cache_level(2U));
  append(hierarchy, "l2", cache_level(4U));
  append(hierarchy, "llc", cache_level(6U));
  JsonObject result;
  append(result, "compute_unit_count", slot(0U));
  append(result, "wave_width", slot(1U));
  append(result, "cache_hierarchy", {.storage = std::move(hierarchy)});
  append(result, "shared_memory_size", slot(8U));
  return {.storage = std::move(result)};
}

} // namespace kamerton::runner
