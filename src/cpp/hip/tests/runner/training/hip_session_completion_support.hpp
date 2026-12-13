#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../../../../test/runner/shared_ordinary_session_gated_owners.hpp"
#include "../../../source/runner/application/application_internal.hpp"
#include "../../../source/runner/forward_sequence.hpp"
#include "../../../source/runner/training/train_internal.hpp"
#include "../forward/forward_sequence_test_helpers.hpp"
#include "kamerton/artifacts/filesystem.hpp"
#include "kamerton/runner/ordinary_session.hpp"

namespace kamerton::hip::runner::session_completion_support {

namespace forward_helpers =
    kamerton::hip::runner::forward_sequence_test_helpers;
namespace protocol = kamerton::contracts::protocol;
namespace runner = kamerton::hip::runner;
namespace session = kamerton::runner::ordinary_session;
namespace session_support = kamerton::test::ordinary_session_support;

inline void
publish_hip_session_result(const kamerton::artifacts::PublicationPlan &plan,
                           const runner::ExecutionResult &result) {
  kamerton::artifacts::FilesystemArtifactWriter writer;
  static_cast<void>(runner::publish_artifacts(plan, result, writer));
}

struct PreparedHipForwardRequest final {
  std::string request_json;
  std::vector<kamerton::artifacts::ArtifactPayload> inputs;
};

[[nodiscard]] inline PreparedHipForwardRequest
build_hip_forward_session_request(std::uint32_t limit) {
  auto inputs = forward_helpers::inputs_for(true, "");
  inputs.pop_back();
  inputs.push_back(forward_helpers::control_input(limit));
  inputs.push_back(forward_helpers::make_step_input(0U, "step_00000000_input"));
  inputs.push_back(forward_helpers::make_step_input(1U, "step_00000001_input"));
  std::string text = forward_helpers::request_json(true, "", inputs);
  return {
      .request_json = std::move(text),
      .inputs = std::move(inputs),
  };
}

template <typename PrepareFn>
[[nodiscard]] inline int run_hip_guarded_session(
    std::string_view verb, const session_support::SourceBindingFixture &binding,
    session::SessionPreparedWork<runner::detail::PreparedForwardSequence,
                                 runner::detail::PreparedTrain> &work,
    PrepareFn &&prepare_fn) {
  return session_support::run_guarded_session_process<
      runner::guard_request_operation, publish_hip_session_result,
      runner::failure_result>(
      {.verb = verb, .source = binding.compiled()}, work,
      std::forward<PrepareFn>(prepare_fn),
      [&](const protocol::RunnerRequest &request,
          const kamerton::artifacts::PublicationPlan &plan) {
        work.finish(
            [&](auto forward_artifacts) {
              publish_hip_session_result(
                  plan, runner::completed_forward_result(
                            request, std::move(forward_artifacts)));
            },
            [&](auto train_artifacts) {
              publish_hip_session_result(
                  plan, runner::completed_train_result(
                            request, std::move(train_artifacts)));
            });
      });
}

} // namespace kamerton::hip::runner::session_completion_support
