#include "kamerton/hip/runner/process.hpp"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include "forward_sequence.hpp"
#include "kamerton/artifacts/error.hpp"
#include "kamerton/artifacts/filesystem.hpp"
#include "kamerton/hip/engine/engine_error.hpp"
#include "kamerton/hip/engine/materialization_capacity.hpp"
#include "kamerton/hip/optimizer/persistence.hpp"
#include "kamerton/hip/runner/application.hpp"
#include "kamerton/hip/runner/dispatch.hpp"
#include "kamerton/hip/runner/runner_error.hpp"
#include "kamerton/runner/protocol_command.hpp"
#include "ordinary_session_process.hpp"
#include "runner_internal.hpp"
#include "training/train_internal.hpp"

namespace kamerton::hip::runner {
namespace {

constexpr std::uint64_t maximum_control_bytes = 16ULL * 1024ULL * 1024ULL;

[[nodiscard]] ::kamerton::contracts::protocol::ForwardSequenceMode
forward_sequence_mode(::kamerton::runner::TrainSchedule schedule) noexcept {
  return schedule.is_session()
             ? ::kamerton::contracts::protocol::ForwardSequenceMode::
                   session_maximum
             : ::kamerton::contracts::protocol::ForwardSequenceMode::exact;
}

void validate_input_extents(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const std::filesystem::path &directory,
    std::span<const std::uint64_t> limits) {
  for (std::size_t index = 0U; index < request.inputs().size(); ++index) {
    const auto &reference = request.inputs()[index];
    const auto count = std::stoull(reference.byte_count());
    if (count == 0U || count > limits[index]) {
      throw RunnerError(
          RunnerErrorCode::invalid_operation_shape,
          "input declaration exceeds its implementation resource bound");
    }
    // Metadata only, not authentication. The bounded reader still authenticates
    // the retained payload afterward; no declared size authorizes allocation.
    // Fixed non-creating flags have no variadic payload. Owner: CPP HIP.
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg)
    const int descriptor =
        ::open((directory / reference.path()).c_str(),
               O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    struct stat metadata{};
    const bool observed =
        descriptor >= 0 && ::fstat(descriptor, &metadata) == 0;
    if (descriptor >= 0) {
      static_cast<void>(::close(descriptor));
    }
    if (!observed || !S_ISREG(metadata.st_mode) || metadata.st_size < 0 ||
        static_cast<std::uint64_t>(metadata.st_size) != count) {
      throw ::kamerton::artifacts::ArtifactError(
          ::kamerton::artifacts::ArtifactErrorCode::invalid_artifact,
          "input artifact is not the declared regular file extent");
    }
  }
}

template <typename TensorLimit>
[[nodiscard]] std::vector<std::uint64_t> mapped_input_read_limits(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    TensorLimit tensor_limit) {
  std::vector<std::uint64_t> limits;
  for (const auto &reference : request.inputs()) {
    limits.push_back(tensor_limit(reference));
  }
  return limits;
}

template <typename TensorLimit>
[[nodiscard]] std::vector<std::uint64_t> optimizer_input_read_limits(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    TensorLimit tensor_limit) {
  const auto optimizer_bound =
      optimizer::maximum_state_tensorpack_bytes(configuration);
  return mapped_input_read_limits(request, [&](const auto &reference) {
    return reference.name() == "optimizer_state_tensorpack"
               ? optimizer_bound
               : tensor_limit(reference);
  });
}

template <typename Validate, typename TensorLimit>
[[nodiscard]] std::vector<std::uint64_t> configured_input_read_limits(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    Validate validate, TensorLimit tensor_limit) {
  const auto configuration = detail::admit_configuration(request);
  validate(request, configuration);
  return mapped_input_read_limits(request, [&](const auto &reference) {
    return tensor_limit(configuration, reference);
  });
}

/** Graph verbs (forward and backward) read every tensor under its forward
 * bound. */
[[nodiscard]] std::optional<std::vector<std::uint64_t>>
graph_read_limits(const ::kamerton::contracts::protocol::RunnerRequest &request,
                  bool forward) {
  if (!forward && detail::backward_has_unimplemented_features(request)) {
    return std::nullopt;
  }
  const auto configuration = detail::admit_configuration(request);
  if (forward) {
    detail::validate_forward_request(request, configuration);
  } else {
    detail::validate_backward_request(request, configuration);
  }
  std::vector<std::uint64_t> limits;
  for (const auto &reference : request.inputs()) {
    const bool authority = reference.name() == "parameter_state_report" ||
                           reference.name() == "last_reset_event" ||
                           reference.name() == detail::forward_control_role;
    limits.push_back(
        authority ? maximum_control_bytes
                  : detail::forward_input_limit(configuration, reference));
  }
  return limits;
}

[[nodiscard]] std::optional<std::vector<std::uint64_t>> train_step_read_limits(
    const ::kamerton::contracts::protocol::RunnerRequest &request) {
  if (detail::train_step_has_unimplemented_features(request)) {
    return std::nullopt;
  }
  const auto configuration = detail::admit_configuration(request);
  detail::validate_train_step_request(request, configuration);
  // Graph tensors reuse the forward bounds. State descriptor, ledger,
  // initialization record and freeze selection are JSON control members.
  // Optimizer TensorPacks use the same model-derived owner bound as
  // persistence.
  return optimizer_input_read_limits(
      request, configuration, [&](const auto &reference) {
        const bool graph_tensor = reference.name() == "parameters" ||
                                  reference.name() == "input" ||
                                  reference.name() == "target";
        return graph_tensor
                   ? detail::forward_input_limit(configuration, reference)
                   : maximum_control_bytes;
      });
}

[[nodiscard]] std::optional<std::vector<std::uint64_t>>
train_read_limits(const ::kamerton::contracts::protocol::RunnerRequest &request,
                  ::kamerton::runner::TrainInvocationMode mode) {
  return configured_input_read_limits(
      request,
      [mode](const ::kamerton::contracts::protocol::RunnerRequest &admitted,
             const configuration::AdmittedConfiguration &configuration) {
        detail::validate_train_shape(admitted, configuration, mode);
      },
      detail::train_input_limit);
}

[[nodiscard]] std::vector<std::uint64_t> apply_optimizer_read_limits(
    const ::kamerton::contracts::protocol::RunnerRequest &request) {
  const auto configuration = detail::admit_configuration(request);
  detail::validate_apply_optimizer_request(request, configuration);
  const auto tensor_bound = engine::maximum_parameter_state_bytes(
      configuration.model_configuration());
  return optimizer_input_read_limits(
      request, configuration, [&](const auto &reference) {
        const bool parameter_inventory =
            reference.name() == "parameters" ||
            reference.name() == "gradient_snapshot";
        return parameter_inventory ? tensor_bound : maximum_control_bytes;
      });
}

[[nodiscard]] std::optional<std::vector<std::uint64_t>>
reset_neurons_read_limits(
    const ::kamerton::contracts::protocol::RunnerRequest &request) {
  return configured_input_read_limits(request,
                                      detail::validate_reset_neurons_request,
                                      detail::reset_neurons_input_limit);
}

/** Per-input read bounds of an implemented file-reading route, or nothing
 * when the admitted request resolves without reading its input files. */
[[nodiscard]] std::optional<std::vector<std::uint64_t>>
input_read_limits(const ::kamerton::contracts::protocol::RunnerRequest &request,
                  ::kamerton::runner::TrainInvocationMode mode) {
  const auto route = dispatch(request).route();
  switch (route) {
  case ProtocolCommand::backward_from_cache:
  case ProtocolCommand::dump_activations: {
    const auto configuration = detail::admit_configuration(request);
    if (route == ProtocolCommand::backward_from_cache) {
      detail::validate_cached_backward_request(request, configuration);
    } else {
      detail::validate_dump_activations_request(request, configuration);
    }
    const auto &workload = configuration.workload_configuration();
    if (!workload.has_value()) {
      throw RunnerError(RunnerErrorCode::invalid_operation_shape,
                        "cache operation requires a workload");
    }
    const auto cache_bound = engine::activation_cache_resource_budget(
                                 configuration.model_configuration(), *workload)
                                 .maximum_file_bytes;
    std::vector<std::uint64_t> limits;
    for (const auto &reference : request.inputs()) {
      if (reference.name() == "activation_cache_report") {
        limits.push_back(maximum_control_bytes);
      } else if (reference.name() == "activation_cache") {
        limits.push_back(cache_bound);
      } else {
        limits.push_back(detail::forward_input_limit(configuration, reference));
      }
    }
    return limits;
  }
  case ProtocolCommand::forward:
  case ProtocolCommand::backward:
    return graph_read_limits(request, route == ProtocolCommand::forward);
  case ProtocolCommand::train_step:
    return train_step_read_limits(request);
  case ProtocolCommand::apply_optimizer:
    return apply_optimizer_read_limits(request);
  case ProtocolCommand::train:
    return train_read_limits(request, mode);
  case ProtocolCommand::reset_neurons:
    return reset_neurons_read_limits(request);
  case ProtocolCommand::initialize:
    if (request.inputs().size() == 1U &&
        request.inputs().front().name() == "initialization_input") {
      static_cast<void>(detail::admit_configuration(request));
      return std::vector<std::uint64_t>{maximum_control_bytes};
    }
    return std::nullopt;
  default:
    return std::nullopt;
  }
}

[[nodiscard]] std::vector<::kamerton::artifacts::ArtifactPayload>
read_inputs(const ::kamerton::contracts::protocol::RunnerRequest &request,
            const std::filesystem::path &directory,
            std::span<const std::uint64_t> limits,
            const std::optional<engine::capacity::MaterializationLimit> &limit,
            ::kamerton::runner::TrainSchedule train_schedule) {
  std::optional<::kamerton::artifacts::ArtifactPayload> control;
  if (request.verb() == "forward" && detail::is_forward_sequence(request)) {
    const auto found =
        std::ranges::find_if(request.inputs(), [](const auto &input) {
          return input.name() == detail::forward_control_role;
        });
    if (found == request.inputs().end()) {
      throw RunnerError(RunnerErrorCode::invalid_operation_shape,
                        "forward sequence control is missing");
    }
    control.emplace(*found,
                    ::kamerton::artifacts::read_bounded_file(
                        directory / found->path(), maximum_control_bytes));
    static_cast<void>(detail::forward_sequence_count(
        request, *control, forward_sequence_mode(train_schedule)));
  }
  // Inspect the small control before materializing any model/data bytes, then
  // preserve the original authenticated request order without reading it twice.
  const auto configuration = detail::admit_configuration(request);
  if (request.verb() == "forward" && detail::is_forward_sequence(request)) {
    validate_input_extents(request, directory, limits);
    std::uint64_t declared_bytes = 0U;
    for (const auto &reference : request.inputs()) {
      if (reference.name() == "parameters" ||
          reference.name().starts_with("step_")) {
        // ArtifactReference already validated its canonical uint64 decimal.
        declared_bytes = engine::capacity::checked_add(
            declared_bytes, std::stoull(reference.byte_count()),
            "ordinary forward input-byte sum");
      }
    }
    engine::capacity::require_known_materialization(
        declared_bytes, limit, "ordinary forward input files");
  }
  if (train_schedule.is_cyclic()) {
    // Check declared file extents and the combined base + K-pair raw/decoded
    // host footprint before reading any tensor or state bytes from disk.
    validate_input_extents(request, directory, limits);
    if (limit.has_value()) {
      ::kamerton::runner::require_cyclic_train_byte_bound(
          request, configuration,
          {
              .pair_count = train_schedule.cyclic_schedule().pair_count(),
              .base_host_bytes =
                  detail::training_materialization_bytes(configuration).host,
          },
          limit->bytes);
    }
  } else if (request.verb() == "train" || request.verb() == "train-step" ||
             request.verb() == "apply-optimizer") {
    detail::require_training_host_materialization(configuration, limit);
  } else {
    engine::capacity::require_parameter_materialization(
        configuration.model_configuration(), limit);
  }
  std::vector<::kamerton::artifacts::ArtifactPayload> inputs;
  for (std::size_t index = 0U; index < request.inputs().size(); ++index) {
    const auto &reference = request.inputs()[index];
    if (control.has_value() &&
        reference.name() == detail::forward_control_role) {
      inputs.push_back(std::move(*control));
    } else {
      inputs.emplace_back(reference,
                          ::kamerton::artifacts::read_bounded_file(
                              directory / reference.path(), limits[index]));
    }
  }
  return inputs;
}

[[nodiscard]] ExecutionResult execute_files(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const std::filesystem::path &request_directory,
    std::string_view command_verb, const ProducerInvocation &invocation,
    const std::optional<engine::capacity::MaterializationLimit> &host_limit) {
  if (request.verb() != command_verb) {
    return failure_result(request,
                          {
                              .exit_code = 2U,
                              .reason_code = "verb_mismatch",
                              .message = "Command and request verbs differ.",
                              .reached_route = std::nullopt,
                          });
  }
  std::optional<std::vector<std::uint64_t>> limits;
  try {
    limits = input_read_limits(
        request, ::kamerton::runner::TrainInvocationMode::one_shot);
  } catch (const std::exception &) {
    // The shared native admission path classifies the unchanged parsed request.
    return execute_request(request, {}, invocation);
  }
  if (!limits.has_value()) {
    return execute_request(request, {}, invocation);
  }
  try {
    const auto inputs =
        read_inputs(request, request_directory, *limits, host_limit,
                    ::kamerton::runner::TrainSchedule::one_shot());
    return execute_request(request, inputs, invocation);
  } catch (const RunnerError &error) {
    return failure_result(request,
                          {
                              .exit_code = 2U,
                              .reason_code = "invalid_request_or_configuration",
                              .message = error.what(),
                              .reached_route = std::nullopt,
                          });
  } catch (const engine::EngineError &error) {
    const bool capacity =
        error.code() == engine::EngineErrorCode::allocation_failed;
    return failure_result(
        request,
        {
            .exit_code = static_cast<std::uint8_t>(capacity ? 1U : 4U),
            .reason_code = capacity ? "allocation_failed"
                                    : "input_artifact_authentication_failed",
            .message = error.what(),
            .reached_route = std::nullopt,
        });
  } catch (const std::exception &error) {
    return failure_result(
        request, {
                     .exit_code = 4U,
                     .reason_code = "input_artifact_authentication_failed",
                     .message = error.what(),
                     .reached_route = std::nullopt,
                 });
  }
}

} // namespace

std::vector<::kamerton::artifacts::ArtifactPayload> detail::read_process_inputs(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const std::filesystem::path &directory,
    const std::optional<engine::capacity::MaterializationLimit> &host_limit,
    ::kamerton::runner::TrainSchedule train_schedule) {
  const auto limits =
      input_read_limits(request, train_schedule.invocation_mode());
  if (!limits.has_value()) {
    throw RunnerError(RunnerErrorCode::invalid_operation_shape,
                      "session route has no input reader");
  }
  return read_inputs(request, directory, *limits, host_limit, train_schedule);
}

int run_process(
    std::span<const std::string_view> arguments,
    const std::optional<engine::capacity::MaterializationLimit> &host_limit) {
  if (arguments.size() == 4U && arguments[1U] == "--session") {
    return run_session_process(arguments, host_limit);
  }
  return ::kamerton::runner::run_ordinary_process(
      arguments, maximum_control_bytes,
      [&](const ::kamerton::runner::OrdinaryProcessRequest &opened) {
        const auto dir = opened.request_path.parent_path();
        const ProducerInvocation invocation{
            .request_path =
                opened.request_path.lexically_relative(dir).generic_string(),
            .report_path =
                opened.report_path.lexically_relative(dir).generic_string(),
        };
        return execute_files(opened.request, dir, arguments[0U], invocation,
                             host_limit);
      },
      [](const ::kamerton::artifacts::PublicationPlan &plan,
         const ExecutionResult &result,
         ::kamerton::artifacts::ArtifactWriter &writer) {
        return publish_artifacts(plan, result, writer);
      },
      [](const ::kamerton::contracts::protocol::RunnerRequest &request,
         std::string_view message) {
        return failure_result(request,
                              {
                                  .exit_code = 4U,
                                  .reason_code = "output_commit_failed",
                                  .message = std::string(message),
                                  .reached_route = std::nullopt,
                              });
      });
}

} // namespace kamerton::hip::runner
