#include "ordinary_session_process.hpp"

#include <filesystem>
#include <memory>
#include <optional>
#include <utility>

#include "application/application_internal.hpp"
#include "forward_sequence.hpp"
#include "kamerton/artifacts/filesystem.hpp"
#include "kamerton/hip/runner/dispatch.hpp"
#include "kamerton/runner/ordinary_session.hpp"
#include "producer_build.hpp"
#include "training/train_internal.hpp"

namespace kamerton::hip::runner {
namespace {
namespace session = ::kamerton::runner::ordinary_session;
namespace protocol = ::kamerton::contracts::protocol;

struct SessionState final {
  std::optional<configuration::AdmittedConfiguration> configuration;
  std::vector<::kamerton::artifacts::ArtifactPayload> inputs;
  std::optional<engine::InitializedEngine> weights;
  session::SessionPreparedWork<detail::PreparedForwardSequence,
                               detail::PreparedTrain>
      work;
};

void publish_result(const ::kamerton::artifacts::PublicationPlan &plan,
                    const ExecutionResult &result) {
  ::kamerton::artifacts::FilesystemArtifactWriter writer;
  static_cast<void>(publish_artifacts(plan, result, writer));
}

template <typename Operation>
void guard_operation(const protocol::RunnerRequest &request,
                     const ::kamerton::artifacts::PublicationPlan &plan,
                     Operation &&operation) {
  session::guard_session_operation<guard_request_operation, publish_result>(
      request, plan, "ordinary engine operation failed",
      std::forward<Operation>(operation));
}

} // namespace

int
// source-exception: rules=SOURCE_FUNCTION_SIZE; reason=One session process binding keeps prepare run finish and control-failure callbacks together over shared SessionState; owner=CPP HIP
run_session_process(
    std::span<const std::string_view> arguments,
    const std::optional<engine::capacity::MaterializationLimit> &host_limit) {
  SessionState state;
  return session::run_session_process(
      arguments,
      session::SessionProcessCallbacks{
          .source =
              {
                  .committed = detail::build::committed,
                  .tree = detail::build::tree,
                  .roots = detail::build::roots,
              },
          .prepare =
              [&](const protocol::RunnerRequest &request,
                  const ::kamerton::artifacts::PublicationPlan &plan,
                  const std::filesystem::path &directory,
                  ::kamerton::runner::TrainSchedule train_schedule) {
                guard_operation(request, plan, [&] {
                  static_cast<void>(dispatch(request));
                  const auto &admitted_configuration =
                      state.configuration.emplace(
                          detail::admit_configuration(request));
                  state.inputs = detail::read_process_inputs(
                      request, directory, host_limit, train_schedule);
                  if (request.verb() == "forward") {
                    if (!detail::is_forward_sequence(request)) {
                      throw RunnerError(
                          RunnerErrorCode::invalid_operation_shape,
                          "session requires an ordinary forward sequence");
                    }
                    const auto &admitted_weights =
                        state.weights.emplace(detail::load_graph_parameters(
                            request, admitted_configuration, state.inputs));
                    state.work.forward = detail::prepare_forward_sequence(
                        request, admitted_configuration, state.inputs,
                        admitted_weights,
                        protocol::ForwardSequenceMode::session_maximum);
                    return;
                  }
                  state.work.train =
                      detail::prepare_train(request, admitted_configuration,
                                            state.inputs, train_schedule);
                });
                return state.work.work_limit();
              },
          .run =
              [&](const protocol::RunnerRequest &request,
                  const ::kamerton::artifacts::PublicationPlan &plan,
                  std::uint32_t count) {
                std::uint64_t completed = 0U;
                guard_operation(request, plan,
                                [&] { completed = state.work.run(count); });
                return completed;
              },
          .finish =
              [&](const protocol::RunnerRequest &request,
                  const ::kamerton::artifacts::PublicationPlan &plan) {
                guard_operation(request, plan, [&] {
                  state.work.finish(
                      [&](auto artifacts) {
                        publish_result(plan,
                                       completed_forward_result(
                                           request, std::move(artifacts)));
                      },
                      [&](auto artifacts) {
                        publish_result(
                            plan, completed_train_result(request,
                                                         std::move(artifacts)));
                      });
                });
              },
          .publish_control_failure =
              [&](const protocol::RunnerRequest &request,
                  const ::kamerton::artifacts::PublicationPlan &plan,
                  std::uint8_t exit_code, std::string_view reason_code,
                  std::string_view message) {
                publish_result(
                    plan,
                    failure_result(request,
                                   {
                                       .exit_code = exit_code,
                                       .reason_code = std::string(reason_code),
                                       .message = std::string(message),
                                       .reached_route = std::nullopt,
                                   }));
              },
      });
}

} // namespace kamerton::hip::runner
