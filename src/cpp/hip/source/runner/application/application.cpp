// One typed ordinary request and refusal boundary retains its closed exception
// mapping; owner=CPP HIP
#include "kamerton/hip/runner/application.hpp"

#include <exception>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../capability/capability_route.hpp"
#include "../runner_internal.hpp"
#include "application_internal.hpp"
#include "kamerton/artifacts/error.hpp"
#include "kamerton/dtypes/finite_validation.hpp"
#include "kamerton/hip/engine/engine_error.hpp"
#include "kamerton/hip/runner/dispatch.hpp"
#include "kamerton/hip/runner/initialization.hpp"

namespace kamerton::hip::runner {
std::uint8_t detail::runner_error_exit_code(RunnerErrorCode code) noexcept {
  if (code == RunnerErrorCode::output_set_mismatch) {
    return 1U; // An admitted execution produced an invalid result, not input.
  }
  return code == RunnerErrorCode::invalid_json_format ||
                 code == RunnerErrorCode::output_commit_failed
             ? 4U
             : 2U;
}

namespace {

[[nodiscard]] std::uint8_t engine_failure_exit(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    engine::EngineErrorCode error) {
  // Graph/training verbs admit graph artifacts (train under step roles);
  // isolated apply admits the same parameter inventory and format contract.
  const bool graph =
      request.verb() == "forward" || request.verb() == "backward" ||
      request.verb() == "train-step" || request.verb() == "train" ||
      request.verb() == "apply-optimizer";
  switch (error) {
  case engine::EngineErrorCode::nonfinite_parameter:
    return 3U;
  case engine::EngineErrorCode::tensorpack_refused:
    return graph ? 4U : 1U;
  case engine::EngineErrorCode::parameter_inventory_mismatch:
  case engine::EngineErrorCode::target_mismatch:
    return graph ? 2U : 1U;
  default:
    return 1U;
  }
}

} // namespace

ExecutionResult
failure_result(const ::kamerton::contracts::protocol::RunnerRequest &request,
               ProtocolFailure failure) {
  ::kamerton::runner::validate_protocol_failure({
      .exit_code = failure.exit_code,
      .reason_code = failure.reason_code,
      .message = failure.message,
      .reached_route = &failure.reached_route,
  });
  return result(request, {}, failure);
}

namespace {

[[nodiscard]] ExecutionResult configuration_failure(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::ConfigurationError &error, std::string_view reason) {
  return failure_result(request, {
                                     .exit_code = 2U,
                                     .reason_code = std::string(reason),
                                     .message = error.what(),
                                     .reached_route = std::nullopt,
                                 });
}

[[nodiscard]] ExecutionResult train_step_result(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs) {
  auto trained =
      detail::execute_train_step_request(request, configuration, inputs);
  JsonValue::Array snapshots;
  snapshots.push_back(std::move(trained.graph.snapshot));
  return result(
      request, std::move(trained.graph.outputs), std::nullopt,
      std::move(snapshots),
      {
          .update_evidence = std::move(trained.update_evidence),
          .source_state_configuration_sha256 =
              {.storage = std::move(trained.source_configuration_sha256)},
          .train_steps = {},
      });
}

[[nodiscard]] ExecutionResult
train_result(const ::kamerton::contracts::protocol::RunnerRequest &request,
             const configuration::AdmittedConfiguration &configuration,
             std::span<const ::kamerton::artifacts::ArtifactPayload> inputs) {
  auto trained = detail::execute_train_request(request, configuration, inputs);
  return completed_train_result(request, std::move(trained));
}

[[nodiscard]] ExecutionResult reset_neurons_result(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs) {
  auto reset =
      detail::execute_reset_neurons_request(request, configuration, inputs);
  return completed_reset_result(request, std::move(reset));
}

[[nodiscard]] ExecutionResult apply_optimizer_result(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs) {
  auto applied =
      detail::execute_apply_optimizer_request(request, configuration, inputs);
  return result(
      request, std::move(applied.outputs), std::nullopt, {},
      {
          .update_evidence = std::move(applied.update_evidence),
          .source_state_configuration_sha256 =
              {.storage = std::move(applied.source_configuration_sha256)},
          .train_steps = {},
      });
}

using ::kamerton::artifacts::ArtifactPayload;
using ::kamerton::contracts::protocol::RunnerRequest;

// HIP's ordinary routes. Each returns nothing when its admitted route or one
// of its optional features remains unimplemented.
using OrdinaryRoute = std::optional<ExecutionResult>(
    const RunnerRequest &, const DispatchSelection &,
    std::span<const ArtifactPayload>, const ProducerInvocation &);

[[nodiscard]] std::optional<ExecutionResult>
capabilities_route(const RunnerRequest &request,
                   const DispatchSelection &selected,
                   std::span<const ArtifactPayload> /*inputs*/,
                   const ProducerInvocation &invocation) {
  return capabilities_result(request, selected.execution(), invocation);
}

/** init, apply-optimizer, train and reset-neurons: admit the configuration,
 * then run the one operation. */
template <auto Execute>
[[nodiscard]] std::optional<ExecutionResult>
admitted_route(const RunnerRequest &request,
               const DispatchSelection & /*selected*/,
               std::span<const ArtifactPayload> inputs,
               const ProducerInvocation & /*invocation*/) {
  return Execute(request, detail::admit_configuration(request), inputs);
}

/** forward and dump-activations. */
[[nodiscard]] std::optional<ExecutionResult>
forward_route(const RunnerRequest &request, const DispatchSelection &selected,
              std::span<const ArtifactPayload> inputs,
              const ProducerInvocation & /*invocation*/) {
  const auto configuration = detail::admit_configuration(request);
  const bool dump = selected.route() == ProtocolCommand::dump_activations;
  auto computed =
      dump ? detail::execute_dump_activations_request(request, configuration,
                                                      inputs)
           : detail::execute_forward_request(request, configuration, inputs);
  return completed_forward_result(request, std::move(computed));
}

/** backward and backward-from-cache. */
[[nodiscard]] std::optional<ExecutionResult>
backward_route(const RunnerRequest &request, const DispatchSelection &selected,
               std::span<const ArtifactPayload> inputs,
               const ProducerInvocation & /*invocation*/) {
  const auto configuration = detail::admit_configuration(request);
  const bool cached = selected.route() == ProtocolCommand::backward_from_cache;
  if (!cached && detail::backward_has_unimplemented_features(request)) {
    return std::nullopt;
  }
  auto computed =
      cached ? detail::execute_cached_backward_request(request, configuration,
                                                       inputs)
             : detail::execute_backward_request(request, configuration, inputs);
  return completed_backward_result(request, std::move(computed));
}

[[nodiscard]] std::optional<ExecutionResult>
train_step_route(const RunnerRequest &request,
                 const DispatchSelection & /*selected*/,
                 std::span<const ArtifactPayload> inputs,
                 const ProducerInvocation & /*invocation*/) {
  const auto configuration = detail::admit_configuration(request);
  if (detail::train_step_has_unimplemented_features(request)) {
    return std::nullopt;
  }
  return train_step_result(request, configuration, inputs);
}

/** inspect and selftest: no implemented ordinary route. */
[[nodiscard]] std::optional<ExecutionResult>
unimplemented_route(const RunnerRequest & /*request*/,
                    const DispatchSelection & /*selected*/,
                    std::span<const ArtifactPayload> /*inputs*/,
                    const ProducerInvocation & /*invocation*/) {
  return std::nullopt;
}

using OrdinaryRoutes = ::kamerton::runner::ProtocolCommandRoutes<OrdinaryRoute>;

} // namespace

ExecutionResult execute_request(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs) {
  return execute_request(
      request, inputs,
      {
          .request_path = "request.json",
          .report_path = request.output_directory() + "/report.json",
      });
}

ExecutionResult
execute_request(const ::kamerton::contracts::protocol::RunnerRequest &request,
                std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
                const ProducerInvocation &invocation) {
  std::optional<ExecutionResult> completed;
  auto failed = guard_request_operation(request, [&] {
    completed.emplace([&] -> ExecutionResult {
      const auto selected = dispatch(request);
      // HIP's command table for the family dispatch. Ordinary functions are
      // host-only under HIP, so it is built here in the entry point, never in a
      // namespace-scope initializer.
      const OrdinaryRoutes routes{
          .capabilities = capabilities_route,
          .initialize = admitted_route<initialize_request>,
          .forward = forward_route,
          .backward = backward_route,
          .backward_from_cache = backward_route,
          .apply_optimizer = admitted_route<apply_optimizer_result>,
          .train_step = train_step_route,
          .train = admitted_route<train_result>,
          .inspect = unimplemented_route,
          .reset_neurons = admitted_route<reset_neurons_result>,
          .dump_activations = forward_route,
          .selftest = unimplemented_route,
      };
      auto implemented = ::kamerton::runner::route_protocol_command(
          selected.route(), routes, request, selected, inputs, invocation);
      if (implemented.has_value()) {
        return std::move(*implemented);
      }
      if (selected.route() != ProtocolCommand::capabilities &&
          selected.route() != ProtocolCommand::selftest) {
        static_cast<void>(detail::admit_configuration(request));
      }
      return failure_result(request,
                            {
                                .exit_code = 1U,
                                .reason_code = "operation_not_implemented",
                                .message = "The admitted ordinary executable "
                                           "route has not been implemented.",
                                .reached_route = selected.route_id(),
                            });
    }());
  });
  if (failed.has_value()) {
    return std::move(*failed);
  }
  if (!completed.has_value()) {
    throw std::logic_error("ordinary operation completed without its result");
  }
  return std::move(*completed);
}

std::optional<ExecutionResult>
// source-exception: rules=SOURCE_FUNCTION_SIZE; reason=One ordinary and prepared operation boundary preserves ordered typed exception to refusal and failure mapping; owner=CPP HIP
guard_request_operation(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const std::function<void()> &operation) {
  try {
    operation();
    return std::nullopt;
  } catch (const detail::CapabilityRefusalError &error) {
    return refusal_result(request, error.refusal());
  } catch (const ::kamerton::contracts::protocol::ProtocolError &error) {
    const auto classified = detail::protocol_error_code(error.code());
    return failure_result(
        request, {
                     .exit_code = detail::runner_error_exit_code(classified),
                     .reason_code = std::string(identifier(classified)),
                     .message = error.what(),
                     .reached_route = std::nullopt,
                 });
  } catch (const RunnerError &error) {
    const std::uint8_t code = detail::runner_error_exit_code(error.code());
    return failure_result(
        request, {
                     .exit_code = code,
                     .reason_code = std::string(identifier(error.code())),
                     .message = error.what(),
                     .reached_route = std::nullopt,
                 });
  } catch (const ::kamerton::artifacts::ArtifactError &error) {
    return failure_result(request, {
                                       .exit_code = 4U,
                                       .reason_code = "invalid_artifact",
                                       .message = error.what(),
                                       .reached_route = std::nullopt,
                                   });
  } catch (const detail::TrainingStateIdentityError &error) {
    return failure_result(request,
                          {
                              .exit_code = 2U,
                              .reason_code = "invalid_training_state_identity",
                              .message = error.what(),
                              .reached_route = std::nullopt,
                          });
  } catch (const detail::TrainingStateArtifactError &error) {
    return failure_result(request,
                          {
                              .exit_code = 4U,
                              .reason_code = "invalid_optimizer_artifact",
                              .message = error.what(),
                              .reached_route = std::nullopt,
                          });
  } catch (const dtypes::NonFiniteError &error) {
    return failure_result(request, {
                                       .exit_code = 3U,
                                       .reason_code = "non_finite",
                                       .message = error.what(),
                                       .reached_route = std::nullopt,
                                   });
  } catch (const configuration::TrainingRecipeDataTypeError &error) {
    return configuration_failure(request, error, "fp16_not_in_training_recipe");
  } catch (const configuration::ConfigurationError &error) {
    return configuration_failure(request, error, "invalid_configuration");
  } catch (const engine::EngineError &error) {
    return failure_result(
        request,
        {
            .exit_code = engine_failure_exit(request, error.code()),
            .reason_code = std::string(engine::identifier(error.code())),
            .message = error.what(),
            .reached_route = std::nullopt,
        });
  } catch (const optimizer::OptimizerError &error) {
    const std::uint8_t code =
        error.code() == optimizer::OptimizerErrorCode::nonfinite_value ? 3U
                                                                       : 1U;
    return failure_result(request, {
                                       .exit_code = code,
                                       .reason_code = "optimizer_failure",
                                       .message = error.what(),
                                       .reached_route = std::nullopt,
                                   });
  } catch (const std::exception &error) {
    return failure_result(request, {
                                       .exit_code = 1U,
                                       .reason_code = "execution_failed",
                                       .message = error.what(),
                                       .reached_route = std::nullopt,
                                   });
  }
}

} // namespace kamerton::hip::runner
