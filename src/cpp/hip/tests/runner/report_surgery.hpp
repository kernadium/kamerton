#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "../../../test/protocol_json_test_support.hpp"
#include "../../source/runner/runner_internal.hpp"
#include "kamerton/hip/runner/publication.hpp"
#include "process_test_support.hpp"

/** JSON surgery on published reports and artifacts for reader negatives: one
 * named member or array element at a time, and the same outcome with its
 * report rewritten canonically. */
namespace kamerton::hip::runner::report_surgery {

using detail::JsonObject;
using detail::JsonValue;

[[nodiscard]] inline JsonValue &member(JsonValue &value,
                                       std::string_view name) {
  return ::kamerton::test::mutable_field(value, name);
}

[[nodiscard]] inline const JsonValue &member(const JsonValue &value,
                                             std::string_view name) {
  return detail::required(detail::require_object(value, "fixture"), name,
                          "fixture");
}

[[nodiscard]] inline JsonValue &element(JsonValue &value, std::size_t index) {
  return std::get<JsonValue::Array>(value.storage).at(index);
}

[[nodiscard]] inline const JsonValue &element(const JsonValue &value,
                                              std::size_t index) {
  return std::get<JsonValue::Array>(value.storage).at(index);
}

/** The same outcome with its report JSON rewritten by `edit`. */
[[nodiscard]] inline ExecutionResult
edited(const ExecutionResult &result,
       const std::function<void(JsonValue &)> &edit) {
  auto report = detail::parse_protocol_json(result.report_bytes());
  edit(report);
  return {result.exit_code(), detail::canonicalize_protocol_json(report),
          std::vector<::kamerton::artifacts::ArtifactPayload>(
              result.outputs().begin(), result.outputs().end())};
}

[[nodiscard]] inline const std::string &text_value(const JsonValue &value) {
  return std::get<std::string>(value.storage);
}

[[nodiscard]] inline JsonValue
report_of(const std::filesystem::path &directory) {
  return detail::parse_protocol_json(
      process_test_support::published(directory, "report.json"));
}

[[nodiscard]] inline std::string
after_evidence_field(const ExecutionResult &result, std::string_view field) {
  const auto report = detail::parse_protocol_json(result.report_bytes());
  const auto &update = member(member(report, "provenance"), "update_evidence");
  return text_value(member(member(update, "after"), field));
}

inline void expect_matches_published(const ExecutionResult &result,
                                     const std::filesystem::path &directory,
                                     bool compare_report = true) {
  if (compare_report) {
    engine::test_support::expect(
        std::ranges::equal(
            result.report_bytes(),
            process_test_support::published(directory, "report.json")),
        "native and process reports differ");
  }
  for (const auto &output : result.outputs()) {
    engine::test_support::expect(
        std::ranges::equal(output.bytes(),
                           process_test_support::published(
                               directory, output.reference().name())),
        "native and process outputs differ for " + output.reference().name());
  }
}

struct PreparedProcessRequest final {
  std::vector<::kamerton::artifacts::ArtifactPayload> inputs;
  std::string request;
};

struct ProcessRefusalCase final {
  std::string_view case_id;
  std::function<PreparedProcessRequest()> prepare;
  int exit_code;
  std::string_view status;
  std::string_view reason;
};

struct RefusalEntry final {
  std::string_view case_id;
  std::function<PreparedProcessRequest()> prepare;
};

struct RefusalTarget final {
  std::string_view case_prefix;
  std::string_view verb;
  std::string_view subject;
  std::string_view artifact_description;
  bool require_empty_train_steps = false;
};

struct ExecutedRefusalCase final {
  ProcessRefusalCase row;
  std::filesystem::path directory;
  int exit_code;
};

using RefusalMutator = std::function<void(
    std::string &, std::vector<::kamerton::artifacts::ArtifactPayload> &)>;

struct CommonStateRefusalAdapter final {
  std::function<PreparedProcessRequest(const RefusalMutator &)> prepare;
  std::function<std::vector<::kamerton::artifacts::ArtifactPayload>()>
      foreign_initialization_inputs;
  std::string_view missing_message;
  std::string_view reset_history_case_id = "last_reset_event_supplied";
};

[[nodiscard]] inline ProcessRefusalCase continued_state_without_report_case(
    std::function<PreparedProcessRequest(const RefusalMutator &)> prepare,
    std::function<std::filesystem::path()> continued_state_producer,
    std::string_view missing_message) {
  return ProcessRefusalCase{
      .case_id = "continued_state_without_report",
      .prepare =
          [prepare = std::move(prepare),
           producer = std::move(continued_state_producer), missing_message]() {
            return prepare([&](auto &, auto &inputs) {
              process_test_support::apply_continued_state(
                  inputs, producer(), "kamerton:optimizer_state:1.0",
                  missing_message);
            });
          },
      .exit_code = 2,
      .status = "usage_or_configuration_error",
      .reason = "invalid_operation_shape"};
}

inline void expect_refused_report(const std::filesystem::path &directory,
                                  const ProcessRefusalCase &row, int exit_code,
                                  std::string_view subject,
                                  std::string_view artifact_description,
                                  bool require_empty_train_steps = false) {
  const std::string tag = "[" + std::string(row.case_id) + "] ";
  engine::test_support::expect(exit_code == row.exit_code,
                               tag + std::string(subject) +
                                   " refusal exit class differs");
  const auto report =
      detail::parse_protocol_json(::kamerton::artifacts::read_bounded_file(
          directory / "outputs/report.json", 1048576U));
  const auto &object = detail::require_object(report, "report");
  const auto &error = detail::require_object(
      detail::required(object, "error", "report"), "error");
  const auto &provenance = detail::require_object(
      detail::required(object, "provenance", "report"), "provenance");
  engine::test_support::expect(
      detail::require_string(detail::required(object, "status", "report"),
                             "status") == row.status &&
          detail::require_string(
              detail::required(error, "reason_code", "error"), "reason") ==
              row.reason,
      tag + std::string(subject) + " refusal classification differs");
  bool clean =
      detail::require_array(detail::required(object, "outputs", "report"),
                            "outputs")
          .empty() &&
      detail::is_null(
          detail::required(provenance, "update_evidence", "provenance")) &&
      detail::is_null(detail::required(
          provenance, "source_state_configuration_sha256", "provenance"));
  if (require_empty_train_steps) {
    clean =
        clean && detail::require_array(
                     detail::required(provenance, "train_steps", "provenance"),
                     "train_steps")
                     .empty();
  }
  engine::test_support::expect(clean, tag + "a refused " +
                                          std::string(subject) +
                                          " reported outputs or adopted state");
  const auto entries =
      std::distance(std::filesystem::directory_iterator(directory / "outputs"),
                    std::filesystem::directory_iterator());
  engine::test_support::expect(
      entries == 1, tag + "a refused " + std::string(subject) + " published " +
                        std::string(artifact_description));
}

[[nodiscard]] inline PreparedProcessRequest
with_extra_expected_output(PreparedProcessRequest result,
                           std::string_view declaration) {
  engine::test_support::replace_once(result.request, "\"expected_outputs\":[",
                                     "\"expected_outputs\":[" +
                                         std::string(declaration) + ",");
  return result;
}

inline void append_refusal_group(std::vector<ProcessRefusalCase> &cases,
                                 int exit_code, std::string_view status,
                                 std::string_view reason,
                                 std::initializer_list<RefusalEntry> entries) {
  for (const auto &entry : entries) {
    cases.push_back(ProcessRefusalCase{.case_id = entry.case_id,
                                       .prepare = entry.prepare,
                                       .exit_code = exit_code,
                                       .status = status,
                                       .reason = reason});
  }
}

inline void
append_common_state_refusal_cases(std::vector<ProcessRefusalCase> &cases,
                                  const CommonStateRefusalAdapter &adapter) {
  const auto add = [&](std::string_view case_id, RefusalMutator mutator,
                       int exit_code, std::string_view status,
                       std::string_view reason) {
    cases.push_back(
        ProcessRefusalCase{.case_id = case_id,
                           .prepare =
                               [adapter, mutator = std::move(mutator)]() {
                                 return adapter.prepare(mutator);
                               },
                           .exit_code = exit_code,
                           .status = status,
                           .reason = reason});
  };
  constexpr std::string_view usage_status = "usage_or_configuration_error";
  constexpr std::string_view shape_reason = "invalid_operation_shape";
  constexpr std::string_view io_format_status = "io_or_format_error";
  constexpr std::string_view invalid_artifact_reason =
      "invalid_optimizer_artifact";
  add(
      "incompatible_optimizer_configuration",
      [](std::string &configuration, auto &) {
        engine::test_support::replace_once(configuration, "0.8999999761581421",
                                           "0.5");
      },
      2, usage_status, "invalid_training_state_identity");
  add(
      "corrupt_state_member",
      [missing_message = adapter.missing_message](auto &, auto &inputs) {
        process_test_support::corrupt_tensor_last_byte(
            inputs, "optimizer_state_tensorpack", missing_message);
      },
      4, io_format_status, invalid_artifact_reason);
  if (adapter.foreign_initialization_inputs) {
    add(
        "foreign_initialization_record",
        [adapter](auto &, auto &inputs) {
          const auto foreign = adapter.foreign_initialization_inputs();
          process_test_support::replace_input(
              inputs,
              process_test_support::named_input(foreign,
                                                "initialization_record"),
              adapter.missing_message);
        },
        2, usage_status, shape_reason);
  }
  add(
      "producer_report_requested",
      [](auto &, auto &inputs) {
        process_test_support::optional_authority_input(
            inputs, "parameter_state_report");
      },
      4, io_format_status, invalid_artifact_reason);
  add(
      adapter.reset_history_case_id,
      [](auto &, auto &inputs) {
        process_test_support::optional_authority_input(inputs,
                                                       "last_reset_event");
      },
      2, usage_status, shape_reason);
}

[[nodiscard]] inline std::vector<ExecutedRefusalCase>
run_refusal_cases(const RefusalTarget &target,
                  std::span<const ProcessRefusalCase> rows) {
  std::vector<ExecutedRefusalCase> executed;
  executed.reserve(rows.size());
  for (const auto &row : rows) {
    const auto request = row.prepare();
    auto directory = process_test_support::case_directory(target.case_prefix);
    process_test_support::retain_request(directory, request.request,
                                         request.inputs);
    const int exit_code =
        process_test_support::run_executable(directory, target.verb);
    executed.push_back({.row = row,
                        .directory = std::move(directory),
                        .exit_code = exit_code});
  }
  return executed;
}

inline void
expect_refused_reports(const RefusalTarget &target,
                       std::span<const ExecutedRefusalCase> executed) {
  for (const auto &item : executed) {
    expect_refused_report(item.directory, item.row, item.exit_code,
                          target.subject, target.artifact_description,
                          target.require_empty_train_steps);
  }
}

} // namespace kamerton::hip::runner::report_surgery

namespace kamerton::hip::runner::process_test_aliases {

namespace runner = kamerton::hip::runner;
namespace engine = kamerton::hip::engine;
namespace json = runner::detail;
namespace native = engine::test_support;
namespace process = runner::process_test_support;
namespace surgery = runner::report_surgery;

using native::expect;
using process::maximum_artifact_bytes;
using process::published;
using surgery::member;

} // namespace kamerton::hip::runner::process_test_aliases
