#pragma once

#include <cstddef>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../../../test/runner/shared_ordinary_session_gated_owners.hpp"
#include "../../source/runner/application/application_internal.hpp"
#include "../../source/runner/graph/graph_request.hpp"
#include "../../source/runner/training/training_request.hpp"
#include "kamerton/artifacts/filesystem.hpp"
#include "kamerton/contracts/protocol/forward_sequence.hpp"
#include "kamerton/contracts/protocol/train_sequence.hpp"
#include "kamerton/kokkos/runner/application.hpp"
#include "kamerton/kokkos/runner/dispatch.hpp"
#include "kamerton/runner/ordinary_session.hpp"
#include "process_fixture_support.hpp"

namespace kamerton::kokkos::runner::session_completion_support {

namespace fixture = kamerton::kokkos::runner::process_fixture;
namespace protocol = kamerton::contracts::protocol;
namespace runner = kamerton::kokkos::runner;
namespace session = kamerton::runner::ordinary_session;
namespace session_support = kamerton::test::ordinary_session_support;
namespace wire = protocol::detail;

inline void
commit_kokkos_session_result(const kamerton::artifacts::PublicationPlan &plan,
                             const runner::ExecutionResult &result) {
  kamerton::artifacts::FilesystemArtifactWriter writer;
  static_cast<void>(kamerton::artifacts::publish_artifacts(
      plan, result.outputs(), result.report_bytes(), writer));
}

struct PreparedKokkosSessionRequest final {
  std::string request_json;
  std::vector<kamerton::artifacts::ArtifactPayload> inputs;
  std::vector<std::string> output_paths;
};

[[nodiscard]] inline PreparedKokkosSessionRequest
materialize_kokkos_session_request(
    const std::filesystem::path &root, std::string_view request_id,
    std::string_view verb,
    std::span<const kamerton::artifacts::ArtifactPayload> inputs,
    std::span<const std::string_view> output_names) {
  auto doc = fixture::json(
      R"({"allow_substitution":false,"configuration":{},"contract_id":"kamerton:engine_protocol:1.0","expected_outputs":[],"inputs":[],"output_directory":"outputs","request_id":"kokkos_session","requested_execution":{},"verb":"train"})");
  fixture::replace(doc, "request_id", {.storage = std::string(request_id)});
  fixture::replace(doc, "verb", {.storage = std::string(verb)});
  auto cfg = fixture::current_configuration(
      fixture::configuration::NumericDataType::fp32,
      fixture::configuration::OptimizerVariant::adamw32, verb == "train");
  if (verb == "forward") {
    fixture::replace(cfg, "optimizer_configuration", {.storage = nullptr});
    fixture::replace(cfg, "workload_configuration",
                     fixture::json(R"({"batch_size":1,"loss_identity":null})"));
  }
  fixture::replace(doc, "configuration", std::move(cfg));
  fixture::replace(
      doc, "requested_execution",
      fixture::execution(fixture::configuration::NumericDataType::fp32));
  std::filesystem::create_directories(root / "inputs");
  std::vector<kamerton::artifacts::ArtifactPayload> bound_inputs;
  bound_inputs.reserve(inputs.size());
  for (const auto &item : inputs) {
    const std::string rel = "inputs/" + item.reference().name();
    fixture::process::write_fixture(root / rel, item.bytes());
    bound_inputs.emplace_back(
        protocol::OutputDeclaration(item.reference().name(),
                                    item.reference().contract_id(),
                                    item.reference().media_type(), rel),
        std::vector<std::byte>(item.bytes().begin(), item.bytes().end()));
  }
  fixture::replace(doc, "inputs",
                   {.storage = fixture::input_reference_rows(inputs)});
  fixture::replace(doc, "expected_outputs",
                   {.storage = fixture::expected_output_rows(output_names)});
  std::vector<std::string> output_paths;
  output_paths.reserve(output_names.size());
  for (const auto name : output_names) {
    output_paths.push_back(fixture::declaration(std::string(name)).path());
  }
  return {
      .request_json = session_support::bytes_to_string(
          wire::canonicalize_protocol_json(doc)),
      .inputs = std::move(bound_inputs),
      .output_paths = std::move(output_paths),
  };
}

template <typename PrepareForwardFn, typename PrepareTrainFn>
[[nodiscard]] inline int run_kokkos_guarded_session(
    std::string_view verb, const session_support::SourceBindingFixture &binding,
    PrepareForwardFn &&prepare_forward, PrepareTrainFn &&prepare_train) {
  std::optional<kamerton::kokkos::configuration::AdmittedConfiguration> cfg;
  session::SessionPreparedWork<runner::detail::PreparedForwardSequence,
                               runner::detail::PreparedTrain>
      work;
  return session_support::run_guarded_session_process<
      runner::guard_request_operation, commit_kokkos_session_result,
      runner::failure_result>(
      {
          .verb = verb,
          .source = binding.compiled(),
          .messages =
              {
                  .verb_mismatch =
                      "Kokkos command differs from embedded ordinary verb",
                  .missing_source_reference =
                      "Kokkos session requires its source artifact reference",
              },
          .failure_message = "prepared Kokkos operation failed",
      },
      work,
      [&](const protocol::RunnerRequest &request,
          kamerton::runner::TrainSchedule schedule) {
        cfg.emplace(runner::admit_configuration(request));
        if (request.verb() == "forward") {
          work.forward = prepare_forward(request, *cfg);
          return;
        }
        work.train = prepare_train(request, *cfg, schedule);
      },
      [&](const protocol::RunnerRequest &,
          const kamerton::artifacts::PublicationPlan &plan) {
        work.finish([&](const auto &result) {
          commit_kokkos_session_result(plan, result);
        });
      });
}

} // namespace kamerton::kokkos::runner::session_completion_support
