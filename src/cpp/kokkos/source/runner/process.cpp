#include "kamerton/kokkos/runner/process.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <exception>
#include <filesystem>
#include <optional>
#include <vector>

#include "../engine/state/state_internal.hpp"
#include "../optimizer/persistence/persistence_internal.hpp"
#include "graph/graph_request.hpp"
#include "kamerton/artifacts/error.hpp"
#include "kamerton/artifacts/filesystem.hpp"
#include "kamerton/contracts/protocol/error.hpp"
#include "kamerton/contracts/protocol/forward_sequence.hpp"
#include "kamerton/kokkos/engine/activation_cache.hpp"
#include "kamerton/kokkos/runner/application.hpp"
#include "kamerton/kokkos/runner/dispatch.hpp"
#include "kamerton/kokkos/runner/runner_error.hpp"
#include "kamerton/runner/protocol_command.hpp"
#include "ordinary_session_process.hpp"
#include "training/training_request.hpp"

namespace kamerton::kokkos::runner {
namespace {

constexpr std::uint64_t maximum_control_bytes = 16ULL * 1024ULL * 1024ULL;

std::uint64_t
graph_input_limit(const configuration::AdmittedConfiguration &configuration,
                  const contracts::protocol::ArtifactReference &reference) {
  if (reference.media_type() == "application/json") {
    return maximum_control_bytes;
  }
  if (reference.name() == "parameters" ||
      reference.name() == "gradient_snapshot") {
    return engine::detail::state_internal::resource_budget(
               configuration::plan_parameter_shapes(
                   configuration.model_configuration()))
        .maximum_file_bytes;
  }
  if (reference.name() == "optimizer_state_tensorpack") {
    return optimizer::detail::optimizer_state_resource_budget(configuration)
        .maximum_file_bytes;
  }
  if (reference.name() == "activation_cache") {
    return engine::activation_cache_resource_budget(
               configuration.model_configuration(),
               detail::workload(configuration))
        .maximum_file_bytes;
  }
  const auto source = detail::train_source_role(reference.name());
  const auto record = source.value_or(reference.name());
  return detail::one_tensor_budget(record,
                                   detail::source_shape(configuration, record))
      .maximum_file_bytes;
}

ExecutionResult
execute_context_request(const contracts::protocol::RunnerRequest &request,
                        std::span<const artifacts::ArtifactPayload> inputs,
                        std::span<const std::string> producer_argv) {
  try {
    // The owner outlives every resident value produced by this invocation.
    const Kokkos::ScopeGuard kokkos_scope;
    return execute_request(request, inputs, producer_argv);
  } catch (const std::exception &error) {
    return failure_result(request,
                          {
                              .exit_code = 1U,
                              .reason_code = "runtime_initialization_failed",
                              .message = error.what(),
                          });
  }
}

std::optional<artifacts::ArtifactPayload>
read_forward_control(const contracts::protocol::RunnerRequest &request,
                     const std::filesystem::path &directory,
                     contracts::protocol::ForwardSequenceMode mode) {
  if (request.verb() != "forward" ||
      !contracts::protocol::has_forward_sequence_inputs(request)) {
    return std::nullopt;
  }
  // Admission already validated the complete role inventory.
  const auto control = std::ranges::find(
      request.inputs(), contracts::protocol::forward_sequence_control_role,
      &contracts::protocol::ArtifactReference::name);
  artifacts::ArtifactPayload payload{
      *control, artifacts::read_bounded_file(directory / control->path(),
                                             maximum_control_bytes)};
  // Authenticate control before any tensor I/O or runtime/model construction.
  static_cast<void>(contracts::protocol::forward_sequence_count(
      request, payload.bytes(), mode));
  return payload;
}

std::vector<artifacts::ArtifactPayload>
read_request_inputs(const contracts::protocol::RunnerRequest &request,
                    const configuration::AdmittedConfiguration &configuration,
                    const std::filesystem::path &directory, bool shaped_inputs,
                    contracts::protocol::ForwardSequenceMode mode =
                        contracts::protocol::ForwardSequenceMode::exact) {
  auto control = read_forward_control(request, directory, mode);
  std::vector<artifacts::ArtifactPayload> inputs;
  inputs.reserve(request.inputs().size());
  for (const auto &reference : request.inputs()) {
    if (control && reference.name() ==
                       contracts::protocol::forward_sequence_control_role) {
      // Preserve the authenticated request order without rereading control.
      inputs.push_back(std::move(*control));
    } else {
      const auto limit = shaped_inputs
                             ? graph_input_limit(configuration, reference)
                             : maximum_control_bytes;
      inputs.emplace_back(reference, artifacts::read_bounded_file(
                                         directory / reference.path(), limit));
    }
  }
  return inputs;
}

ExecutionResult execute_files(const contracts::protocol::RunnerRequest &request,
                              const std::filesystem::path &request_directory,
                              std::span<const std::string> producer_argv) {
  const std::string_view command_verb = producer_argv[1U];
  if (request.verb() != command_verb) {
    return failure_result(request,
                          {
                              .exit_code = 2U,
                              .reason_code = "verb_mismatch",
                              .message = "Command and request verbs differ.",
                          });
  }
  ProtocolCommand route{};
  try {
    route = dispatch(request);
  } catch (const std::exception &) {
    return execute_request(request, {});
  }
  if (route == ProtocolCommand::capabilities) {
    return execute_context_request(request, {}, producer_argv);
  }
  const bool graph = route == ProtocolCommand::forward ||
                     route == ProtocolCommand::dump_activations ||
                     route == ProtocolCommand::backward ||
                     route == ProtocolCommand::backward_from_cache;
  const bool training = route == ProtocolCommand::train_step ||
                        route == ProtocolCommand::train ||
                        route == ProtocolCommand::reset_neurons ||
                        route == ProtocolCommand::apply_optimizer;
  if (route != ProtocolCommand::initialize && !graph && !training) {
    return execute_request(request, {});
  }
  std::vector<artifacts::ArtifactPayload> inputs;
  try {
    const auto configuration = admit_configuration(request);
    if (graph) {
      detail::validate_graph_request(request, configuration);
    } else if (training) {
      detail::validate_training_request(request, configuration);
    } else if (request.inputs().size() != 1U ||
               request.inputs().front().name() != "initialization_input") {
      return execute_request(request, {});
    }
    inputs = read_request_inputs(request, configuration, request_directory,
                                 graph || training);
  } catch (const contracts::protocol::ProtocolError &error) {
    return failure_result(request, {
                                       .exit_code = 2U,
                                       .reason_code = "invalid_protocol_record",
                                       .message = error.what(),
                                   });
  } catch (const artifacts::ArtifactError &error) {
    return failure_result(
        request, {
                     .exit_code = 4U,
                     .reason_code = "input_artifact_authentication_failed",
                     .message = error.what(),
                 });
  } catch (const std::filesystem::filesystem_error &error) {
    return failure_result(
        request, {
                     .exit_code = 4U,
                     .reason_code = "input_artifact_authentication_failed",
                     .message = error.what(),
                 });
  } catch (const std::exception &) {
    return execute_request(request, {});
  }
  return execute_context_request(request, inputs, producer_argv);
}

} // namespace

std::uint64_t detail::base_training_host_bytes(
    const configuration::AdmittedConfiguration &config) {
  const auto parameter_bytes =
      engine::detail::state_internal::resource_budget(
          configuration::plan_parameter_shapes(config.model_configuration()))
          .maximum_file_bytes;
  const auto optimizer_bytes =
      optimizer::detail::optimizer_state_resource_budget(config)
          .maximum_file_bytes;
  return engine::detail::state_internal::checked_add(parameter_bytes,
                                                     optimizer_bytes);
}

std::vector<artifacts::ArtifactPayload> detail::read_process_inputs(
    const contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    const std::filesystem::path &directory,
    ::kamerton::runner::TrainSchedule train_schedule,
    std::optional<std::uint64_t> maximum_host_bytes) {
  const auto route = dispatch(request);
  if (route == ProtocolCommand::forward) {
    if (!contracts::protocol::has_forward_sequence_inputs(request)) {
      throw RunnerError(RunnerErrorCode::invalid_operation_shape,
                        "session requires an ordinary forward sequence");
    }
    detail::validate_graph_request(request, configuration);
  } else if (route == ProtocolCommand::train) {
    detail::validate_training_shape(request, configuration,
                                    train_schedule.invocation_mode());
    if (train_schedule.is_cyclic() && maximum_host_bytes.has_value()) {
      ::kamerton::runner::require_cyclic_train_byte_bound(
          request, configuration,
          {
              .pair_count = train_schedule.cyclic_schedule().pair_count(),
              .base_host_bytes = base_training_host_bytes(configuration),
          },
          *maximum_host_bytes);
    }
  } else {
    throw RunnerError(RunnerErrorCode::invalid_operation_shape,
                      "session route is not train or forward");
  }
  return read_request_inputs(
      request, configuration, directory, true,
      contracts::protocol::ForwardSequenceMode::session_maximum);
}

int run_process(std::string_view executable,
                std::span<const std::string_view> arguments) {
  if (arguments.size() == 4U && arguments[1U] == "--session") {
    return run_session_process(arguments);
  }
  return ::kamerton::runner::run_ordinary_process(
      arguments, maximum_control_bytes,
      [&](const ::kamerton::runner::OrdinaryProcessRequest &opened) {
        std::vector<std::string> producer_argv{std::string(executable)};
        for (const auto argument : arguments) {
          producer_argv.emplace_back(argument);
        }
        return execute_files(opened.request, opened.request_path.parent_path(),
                             producer_argv);
      },
      [](const artifacts::PublicationPlan &plan, const ExecutionResult &result,
         artifacts::ArtifactWriter &writer) {
        return artifacts::publish_artifacts(plan, result.outputs(),
                                            result.report_bytes(), writer);
      },
      [](const contracts::protocol::RunnerRequest &request,
         std::string_view message) {
        return failure_result(request,
                              {
                                  .exit_code = 4U,
                                  .reason_code = "output_commit_failed",
                                  .message = std::string(message),
                              });
      });
}

} // namespace kamerton::kokkos::runner
