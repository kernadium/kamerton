#include "doctest/doctest.h"

#include "forward/forward_process_test_support.hpp"

using namespace kamerton::hip::runner::forward_process_test_support;

namespace {

TEST_CASE("Should independently retain native cache and optional loss when "
          "ordinary forward publishes its declared outputs") {
  // Given: each dtype/loss with target and cache independently requested.
  for (const bool bf16 : {true}) {
    for (const std::string_view loss :
         {"mean_squared_error", "softmax_cross_entropy"}) {
      for (const bool target : {false, true}) {
        for (const bool retain : {false, true}) {
          CAPTURE(bf16);
          CAPTURE(loss);
          CAPTURE(target);
          CAPTURE(retain);
          auto inputs = inputs_for(bf16, loss);
          if (!target) {
            inputs.pop_back();
          }
          auto request = request_json(bf16, loss, inputs);
          if (!target) {
            native::replace_once(request, "," + output_declaration("loss"), "");
          }
          if (retain) {
            native::replace_once(request, "\"expected_outputs\":[",
                                 "\"expected_outputs\":[" +
                                     output_declaration("activation_cache") +
                                     ",");
          }
          const auto directory = case_directory();
          retain_request(directory, request, inputs);
          // When: a distinct executable runs the ordinary forward route.
          REQUIRE(run_executable(directory) == 0);
          // Then: optional evidence exists exactly when requested, and retained
          // activation caches contain finite records and repeat bit-for-bit.
          CHECK(std::filesystem::exists(directory / "outputs/loss") == target);
          CHECK(std::filesystem::exists(directory /
                                        "outputs/activation_cache") == retain);
          const auto report =
              native::text(::kamerton::artifacts::read_bounded_file(
                  directory / "outputs/report.json", 262144U));
          if (!retain) {
            CHECK(report.contains("\"snapshots\":[]"));
            continue;
          }
          const auto repeat_directory = case_directory();
          retain_request(repeat_directory, request, inputs);
          REQUIRE(run_executable(repeat_directory) == 0);
          const auto cache_bytes = ::kamerton::artifacts::read_bounded_file(
              directory / "outputs/activation_cache",
              budget.maximum_file_bytes);
          CHECK(cache_bytes ==
                ::kamerton::artifacts::read_bounded_file(
                    repeat_directory / "outputs/activation_cache",
                    budget.maximum_file_bytes));
          const auto observed = output_pack(directory, "activation_cache");
          CHECK(!observed.records().empty());
          for (const auto &entry : observed.records()) {
            expect_finite_record_values(entry,
                                        "activation cache record is nonfinite");
          }
          CHECK(report.contains("\"type\":\"activation_cache_v1\""));
          CHECK(report.contains("\"target_artifact_identity\":null"));
          CHECK(report.contains("\"phase\":\"forward\""));
        }
      }
    }
  }
}
TEST_CASE("Should consume persisted native cache without input bytes when "
          "cached backward runs in a separate process") {
  // Given: caches produced independently with or without a target, under the
  // later backward configuration, and the original explicit parameter bytes.
  for (const bool bf16 : {true}) {
    for (const std::string_view loss :
         {"mean_squared_error", "softmax_cross_entropy"}) {
      for (const bool forward_target : {false, true}) {
        CAPTURE(bf16);
        CAPTURE(loss);
        CAPTURE(forward_target);
        auto source_inputs = inputs_for(bf16, loss);
        auto forward_inputs = source_inputs;
        if (!forward_target) {
          forward_inputs.pop_back();
        }
        auto forward_request = request_json(bf16, loss, forward_inputs);
        if (!forward_target) {
          native::replace_once(forward_request,
                               "," + output_declaration("loss"), "");
        }
        native::replace_once(forward_request, "\"expected_outputs\":[",
                             "\"expected_outputs\":[" +
                                 output_declaration("activation_cache") + ",");
        const auto producer_directory = case_directory("cache-producer");
        retain_request(producer_directory, forward_request, forward_inputs);
        REQUIRE(run_executable(producer_directory) == 0);
        const auto cache_bytes = ::kamerton::artifacts::read_bounded_file(
            producer_directory / "outputs/activation_cache",
            budget.maximum_file_bytes);
        const auto report_bytes = ::kamerton::artifacts::read_bounded_file(
            producer_directory / "outputs/report.json", 262144U);
        std::vector<::kamerton::artifacts::ArtifactPayload> inputs;
        inputs.push_back(source_inputs.front());
        inputs.push_back(source_inputs.back());
        inputs.push_back(tensor_input("activation_cache", cache_bytes));
        inputs.emplace_back(
            ::kamerton::contracts::protocol::OutputDeclaration(
                "activation_cache_report", "kamerton:engine_protocol:1.0",
                "application/json", "activation-cache-report.json"),
            report_bytes);
        auto request = backward_request(bf16, loss, inputs);
        native::replace_once(request, "\"verb\":\"backward\"",
                             "\"verb\":\"backward-from-cache\"");
        const auto directory = case_directory("cached-backward");
        retain_request(directory, request, inputs);
        // When: a separate ordinary consumer receives
        // cache/parameters/target, not the original input tensor or a
        // retained process-local graph.
        REQUIRE(run_executable(directory, "backward-from-cache") == 0);
        const auto direct_directory = case_directory("direct-backward");
        retain_request(direct_directory,
                       backward_request(bf16, loss, source_inputs),
                       source_inputs);
        REQUIRE(run_executable(direct_directory, "backward") == 0);
        // Then: loss, input gradient and all parameter gradients are
        // byte-exact, and the immutable forward cache is unchanged.
        for (const auto name : {"backward_output", "gradient_snapshot"}) {
          CHECK(::kamerton::artifacts::read_bounded_file(
                    directory / "outputs" / name, budget.maximum_file_bytes) ==
                ::kamerton::artifacts::read_bounded_file(
                    direct_directory / "outputs" / name,
                    budget.maximum_file_bytes));
        }
        CHECK(::kamerton::artifacts::read_bounded_file(
                  producer_directory / "outputs/activation_cache",
                  budget.maximum_file_bytes) == cache_bytes);
        const auto report =
            native::text(::kamerton::artifacts::read_bounded_file(
                directory / "outputs/report.json", 262144U));
        CHECK(report.contains(source_inputs[1U].reference().sha256()));
        CHECK(report.contains("\"producer_verb\":\"backward-from-cache\""));
        // Immutable republishing consumes neither original input nor
        // parameters.
        const std::vector<::kamerton::artifacts::ArtifactPayload> dump_inputs{
            inputs[2U], inputs[3U]};
        auto dump_request = request_json(bf16, loss, dump_inputs);
        native::replace_once(dump_request, "\"verb\":\"forward\"",
                             "\"verb\":\"dump-activations\"");
        native::replace_once(dump_request,
                             output_declaration("output") + "," +
                                 output_declaration("loss"),
                             output_declaration("activation_cache"));
        const auto dump_directory = case_directory("cache-dump");
        retain_request(dump_directory, dump_request, dump_inputs);
        REQUIRE(run_executable(dump_directory, "dump-activations") == 0);
        CHECK(::kamerton::artifacts::read_bounded_file(
                  dump_directory / "outputs/activation_cache",
                  budget.maximum_file_bytes) == cache_bytes);
        const auto dumped_report = runner::detail::parse_protocol_json(
            ::kamerton::artifacts::read_bounded_file(
                dump_directory / "outputs/report.json", 262144U));
        const auto original_report =
            runner::detail::parse_protocol_json(report_bytes);
        const auto snapshots = [](const auto &document) {
          const auto &object =
              runner::detail::require_object(document, "report");
          return runner::detail::canonicalize_protocol_json(
              runner::detail::required(
                  runner::detail::report_provenance(object), "snapshots",
                  "provenance"));
        };
        CHECK(snapshots(dumped_report) == snapshots(original_report));
        for (const std::string_view defect :
             {"foreign_build", "malformed_report", "cache_digest"}) {
          CAPTURE(defect);
          auto refused_inputs = inputs;
          if (defect != "cache_digest") {
            auto corrupted_report = native::text(report_bytes);
            if (defect == "malformed_report") {
              corrupted_report = "{}";
            } else {
              const auto position = corrupted_report.find("\"tree\":\"");
              REQUIRE(position != std::string::npos);
              corrupted_report.replace(position + 8U, 40U,
                                       std::string(40U, 'f'));
            }
            refused_inputs.back() = ::kamerton::artifacts::ArtifactPayload(
                ::kamerton::contracts::protocol::OutputDeclaration(
                    "activation_cache_report", "kamerton:engine_protocol:1.0",
                    "application/json", "activation-cache-report.json"),
                support::bytes(corrupted_report));
          }
          auto refused_request = backward_request(bf16, loss, refused_inputs);
          native::replace_once(refused_request, "\"verb\":\"backward\"",
                               "\"verb\":\"backward-from-cache\"");
          if (defect == "cache_digest") {
            native::replace_once(refused_request,
                                 refused_inputs[2U].reference().sha256(),
                                 std::string(64U, '0'));
          }
          const auto refused_directory = case_directory("cache-refusal");
          retain_request(refused_directory, refused_request, refused_inputs);
          const int expected_exit = defect == "foreign_build" ? 2 : 4;
          CHECK(run_executable(refused_directory, "backward-from-cache") ==
                expected_exit);
          const auto refusal =
              native::text(::kamerton::artifacts::read_bounded_file(
                  refused_directory / "outputs/report.json", 262144U));
          CHECK(refusal.contains("\"outputs\":[]"));
          CHECK(!std::filesystem::exists(refused_directory /
                                         "outputs/gradient_snapshot"));
          if (defect == "foreign_build") {
            CHECK(refusal.contains("invalid_training_state_identity"));
          }
        }
      }
    }
  }
}
} // namespace
