#include "ordinary_session_process.hpp"

#include <Kokkos_Core.hpp>

#include <memory>
#include <optional>
#include <utility>

#include "graph/graph_request.hpp"
#include "kamerton/artifacts/filesystem.hpp"
#include "kamerton/artifacts/host_memory_limit.hpp"
#include "kamerton/kokkos/runner/dispatch.hpp"
#include "kamerton/runner/ordinary_session.hpp"
#include "producer_build.hpp"
#include "training/training_request.hpp"

namespace kamerton::kokkos::runner {
namespace {
namespace pipe = ::kamerton::runner::ordinary_session;
namespace protocol = contracts::protocol;

/** Kokkos owns its runtime and admitted model lifetimes; the family adapter
 * alone parses/sequences frames and verifies completed-work witnesses. */
struct SessionState final {
  std::optional<configuration::AdmittedConfiguration> configuration;
  std::vector<artifacts::ArtifactPayload> inputs;
  // Declared before the prepared operations so they die before Kokkos
  // finalizes.
  std::unique_ptr<Kokkos::ScopeGuard> runtime;
  pipe::SessionPreparedWork<detail::PreparedForwardSequence,
                            detail::PreparedTrain>
      work;
};

void commit_result(const artifacts::PublicationPlan &plan,
                   const ExecutionResult &result) {
  artifacts::FilesystemArtifactWriter writer;
  static_cast<void>(artifacts::publish_artifacts(
      plan, result.outputs(), result.report_bytes(), writer));
}

template <typename Operation>
void execute_operation(const protocol::RunnerRequest &request,
                       const artifacts::PublicationPlan &plan,
                       Operation &&operation) {
  pipe::guard_session_operation<guard_request_operation, commit_result>(
      request, plan, "prepared Kokkos operation failed",
      std::forward<Operation>(operation));
}

} // namespace

int
// source-exception: rules=SOURCE_FUNCTION_SIZE; reason=One session process binding keeps prepare run finish and control-failure callbacks together over shared SessionState; owner=CPP Kokkos
run_session_process(std::span<const std::string_view> arguments) {
  SessionState state;
  return pipe::run_session_process(
      arguments,
      {
          .source =
              {
                  .committed = detail::build::committed,
                  .tree = detail::build::tree,
                  .roots = detail::build::roots,
              },
          .messages =
              {
                  .verb_mismatch =
                      "Kokkos command differs from embedded ordinary verb",
                  .missing_source_reference =
                      "Kokkos session requires its source artifact reference",
              },
          .prepare =
              [&](const protocol::RunnerRequest &request,
                  const artifacts::PublicationPlan &plan,
                  const std::filesystem::path &directory,
                  ::kamerton::runner::TrainSchedule train_schedule) {
                execute_operation(request, plan, [&] {
                  const auto &admitted_configuration =
                      state.configuration.emplace(admit_configuration(request));
                  const auto host_limit =
                      ::kamerton::artifacts::query_host_materialization_limit();
                  state.inputs = detail::read_process_inputs(
                      request, admitted_configuration, directory,
                      train_schedule,
                      host_limit.has_value()
                          ? std::optional<std::uint64_t>(host_limit->bytes)
                          : std::nullopt);
                });
                if (!state.configuration.has_value()) {
                  throw pipe::SessionError(
                      4U, "Kokkos configuration is not prepared");
                }
                try {
                  state.runtime = std::make_unique<Kokkos::ScopeGuard>();
                } catch (const std::exception &error) {
                  commit_result(
                      plan,
                      failure_result(
                          request,
                          {
                              .exit_code = 1U,
                              .reason_code = "runtime_initialization_failed",
                              .message = error.what(),
                          }));
                  throw pipe::SessionError(
                      1U, "Kokkos runtime initialization failed", true);
                }
                const auto &admitted_configuration = *state.configuration;
                execute_operation(request, plan, [&] {
                  if (request.verb() == "forward") {
                    state.work.forward = detail::prepare_forward_sequence(
                        request, admitted_configuration, state.inputs,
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
                  const artifacts::PublicationPlan &plan, std::uint32_t count) {
                std::uint64_t completed = 0U;
                execute_operation(request, plan,
                                  [&] { completed = state.work.run(count); });
                return completed;
              },
          .finish =
              [&](const protocol::RunnerRequest &request,
                  const artifacts::PublicationPlan &plan) {
                execute_operation(request, plan, [&] {
                  state.work.finish(
                      [&](const auto &result) { commit_result(plan, result); });
                });
              },
          .publish_control_failure =
              [&](const protocol::RunnerRequest &request,
                  const artifacts::PublicationPlan &plan,
                  std::uint8_t exit_code, std::string_view reason_code,
                  std::string_view message) {
                commit_result(
                    plan,
                    failure_result(request,
                                   {
                                       .exit_code = exit_code,
                                       .reason_code = std::string(reason_code),
                                       .message = std::string(message),
                                   }));
              },
      });
}
} // namespace kamerton::kokkos::runner
