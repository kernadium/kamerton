#include "kamerton/kokkos/runner/application.hpp"

#include <exception>
#include <optional>
#include <stdexcept>
#include <utility>

#include "../capability/private_capabilities.hpp"
#include "../graph/graph_request.hpp"
#include "../training/training_request.hpp"
#include "application_internal.hpp"
#include "kamerton/artifacts/error.hpp"
#include "kamerton/contracts/protocol/error.hpp"
#include "kamerton/kokkos/engine/error.hpp"
#include "kamerton/kokkos/optimizer/state.hpp"
#include "kamerton/kokkos/runner/dispatch.hpp"
#include "kamerton/kokkos/runner/runner_error.hpp"
#include "kamerton/optimizer/representation/neuron_reset_artifact.hpp"
#include "kamerton/runner/selftest.hpp"

namespace kamerton::kokkos::runner {
namespace protocol = contracts::protocol;

namespace {
using detail::report_result;

// Kokkos's ordinary routes.
using OrdinaryRoute = ExecutionResult(
    const protocol::RunnerRequest &,
    std::span<const artifacts::ArtifactPayload>, std::span<const std::string>);
using OrdinaryRoutes = ::kamerton::runner::ProtocolCommandRoutes<OrdinaryRoute>;

ExecutionResult
capabilities_route(const protocol::RunnerRequest &request,
                   std::span<const artifacts::ArtifactPayload> inputs,
                   std::span<const std::string> producer_argv) {
  if (!inputs.empty()) {
    throw RunnerError(RunnerErrorCode::invalid_operation_shape,
                      "capabilities cannot consume caller artifacts");
  }
  return detail::capabilities_request(request, producer_argv);
}

/** init and every graph and training command: admit the configuration, then
 * run the one operation. */
template <auto Execute>
ExecutionResult
admitted_route(const protocol::RunnerRequest &request,
               std::span<const artifacts::ArtifactPayload> inputs,
               std::span<const std::string> /*producer_argv*/) {
  return Execute(request, admit_configuration(request), inputs);
}

ExecutionResult not_implemented(const protocol::RunnerRequest &request) {
  return failure_result(
      request,
      {
          .exit_code = 1U,
          .reason_code = "operation_not_implemented",
          .message = "This candidate ordinary executable branch is "
                     "not implemented yet.",
          .reached_route = request.requested_execution().target().engine_id +
                           "." + request.verb(),
      });
}

/** inspect admits its configuration before refusing as not implemented. */
ExecutionResult inspect_route(const protocol::RunnerRequest &request,
                              std::span<const artifacts::ArtifactPayload>
                              /*inputs*/,
                              std::span<const std::string> /*producer_argv*/) {
  static_cast<void>(admit_configuration(request));
  return not_implemented(request);
}

ExecutionResult selftest_route(const protocol::RunnerRequest &request,
                               std::span<const artifacts::ArtifactPayload>
                               /*inputs*/,
                               std::span<const std::string> /*producer_argv*/) {
  return not_implemented(request);
}

std::uint8_t runner_failure_exit(RunnerErrorCode code) {
  if (code == RunnerErrorCode::output_set_mismatch) {
    return 1U;
  }
  return code == RunnerErrorCode::invalid_artifact ? 4U : 2U;
}

std::uint8_t optimizer_failure_exit(optimizer::OptimizerErrorCode code) {
  switch (code) {
  case optimizer::OptimizerErrorCode::nonfinite_value:
    return 3U;
  case optimizer::OptimizerErrorCode::artifact_mismatch:
  case optimizer::OptimizerErrorCode::tensorpack_refused:
    return 4U;
  case optimizer::OptimizerErrorCode::invalid_configuration:
  case optimizer::OptimizerErrorCode::invalid_freeze_selection:
  case optimizer::OptimizerErrorCode::invalid_reset_request:
  case optimizer::OptimizerErrorCode::parameter_generation_mismatch:
    return 2U;
  default:
    return 1U;
  }
}

ExecutionResult failed_execution(const protocol::RunnerRequest &request,
                                 std::uint8_t exit, std::string reason,
                                 std::string message) {
  return failure_result(request, {
                                     .exit_code = exit,
                                     .reason_code = std::move(reason),
                                     .message = std::move(message),
                                     .reached_route = std::nullopt,
                                 });
}

template <typename Error>
ExecutionResult coded_failure(const protocol::RunnerRequest &request,
                              std::uint8_t exit, const Error &error) {
  return failed_execution(request, exit, std::string(identifier(error.code())),
                          error.what());
}

} // namespace

ExecutionResult detail::completed_private_selftest_result(
    const protocol::RunnerRequest &request, JsonValue selftest, bool passed) {
  const auto failure = ::kamerton::runner::validate_completed_private_selftest(
      request, selftest, passed);
  ReportProvenance provenance;
  provenance.selftest = std::move(selftest);
  if (!failure.has_value()) {
    return report_result(request, {}, std::nullopt, std::move(provenance));
  }
  return report_result(request, {},
                       ProtocolFailure{
                           .exit_code = failure->exit_code,
                           .reason_code = std::string(failure->reason_code),
                           .message = std::string(failure->message),
                           .reached_route = std::nullopt,
                       },
                       std::move(provenance));
}

ExecutionResult
detail::completed_result(const protocol::RunnerRequest &request,
                         std::vector<artifacts::ArtifactPayload> outputs,
                         ReportProvenance provenance) {
  if (outputs.size() != request.expected_outputs().size()) {
    throw RunnerError(RunnerErrorCode::output_set_mismatch,
                      "successful result must contain every declared output");
  }
  return report_result(request, std::move(outputs), std::nullopt,
                       std::move(provenance));
}

ExecutionResult failure_result(const protocol::RunnerRequest &request,
                               ProtocolFailure failure) {
  ::kamerton::runner::validate_protocol_failure({
      .exit_code = failure.exit_code,
      .reason_code = failure.reason_code,
      .message = failure.message,
      .reached_route = &failure.reached_route,
  });
  return report_result(request, {}, failure, {});
}

ExecutionResult
execute_request(const protocol::RunnerRequest &request,
                std::span<const artifacts::ArtifactPayload> inputs,
                std::span<const std::string> producer_argv) {
  ProtocolCommand route{};
  try {
    route = dispatch(request);
  } catch (
      const ::kamerton::configuration::TrainingRecipeDataTypeError &error) {
    return failed_execution(request, 2U, "fp16_not_in_training_recipe",
                            error.what());
  } catch (const RunnerError &error) {
    return coded_failure(request, 2U, error);
  }
  std::optional<ExecutionResult> completed;
  auto failed = guard_request_operation(request, [&] {
    // Kokkos's command table for the family dispatch, built here in the entry
    // point, never in a namespace-scope initializer.
    const OrdinaryRoutes routes{
        .capabilities = capabilities_route,
        .initialize = admitted_route<detail::initialize_request>,
        .forward = admitted_route<detail::graph_request>,
        .backward = admitted_route<detail::graph_request>,
        .backward_from_cache = admitted_route<detail::graph_request>,
        .apply_optimizer = admitted_route<detail::training_request>,
        .train_step = admitted_route<detail::training_request>,
        .train = admitted_route<detail::training_request>,
        .inspect = inspect_route,
        .reset_neurons = admitted_route<detail::training_request>,
        .dump_activations = admitted_route<detail::graph_request>,
        .selftest = selftest_route,
    };
    completed.emplace(::kamerton::runner::route_protocol_command(
        route, routes, request, inputs, producer_argv));
  });
  if (failed.has_value()) {
    return std::move(*failed);
  }
  if (!completed.has_value()) {
    throw std::logic_error("ordinary operation returned no result");
  }
  return std::move(*completed);
}

std::optional<ExecutionResult>
guard_request_operation(const protocol::RunnerRequest &request,
                        const std::function<void()> &operation) {
  try {
    operation();
    return std::nullopt;
  } catch (const RunnerError &error) {
    return coded_failure(request, runner_failure_exit(error.code()), error);
  } catch (const protocol::ProtocolError &error) {
    const std::uint8_t exit =
        error.code() == protocol::ProtocolErrorCode::invalid_json_format ? 4U
                                                                         : 2U;
    return failed_execution(request, exit, "invalid_protocol_record",
                            error.what());
  } catch (
      const ::kamerton::configuration::TrainingRecipeDataTypeError &error) {
    return failed_execution(request, 2U, "fp16_not_in_training_recipe",
                            error.what());
  } catch (const configuration::ConfigurationError &error) {
    return failed_execution(request, 2U, "invalid_configuration", error.what());
  } catch (const artifacts::ArtifactError &error) {
    return failed_execution(request, 4U, "invalid_artifact", error.what());
  } catch (const tensorpack::TensorPackFormatError &error) {
    return failed_execution(request, 4U, "invalid_tensorpack", error.what());
  } catch (const ::kamerton::optimizer::representation::ArtifactError &error) {
    return failed_execution(request, 4U, "invalid_optimizer_artifact",
                            error.what());
  } catch (const backend::DeviceError &error) {
    const std::uint8_t exit =
        error.code() == backend::DeviceErrorCode::non_finite ? 3U : 1U;
    return coded_failure(request, exit, error);
  } catch (const optimizer::OptimizerError &error) {
    return coded_failure(request, optimizer_failure_exit(error.code()), error);
  } catch (const engine::EngineError &error) {
    const std::uint8_t exit =
        error.code() == engine::EngineErrorCode::nonfinite_parameter ? 3U : 1U;
    return coded_failure(request, exit, error);
  } catch (const std::exception &error) {
    return failed_execution(request, 1U, "execution_failed", error.what());
  }
}

} // namespace kamerton::kokkos::runner
